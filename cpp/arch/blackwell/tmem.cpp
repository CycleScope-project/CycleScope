// TMEM: per-SM column budget (schema-31 columns_live else 512);
// alloc blocks when out of budget, dealloc frees and wakes waiters.

#include "arch/blackwell/module.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/mechanism_runtime.hpp"
#include "core/semantics_kinds.hpp"
#include "core/simulator.hpp"

namespace cyclescope {

namespace {
// CYCLESCOPE_DEBUG_TMEM=1 traces every alloc attempt / dealloc to stderr
// (diagnostic only)
bool tmem_dbg() {
  static const bool on = std::getenv("CYCLESCOPE_DEBUG_TMEM") != nullptr;
  return on;
}
}  // namespace


BlackwellModule::BarrierOverrides BlackwellModule::on_instance_barriers(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema, std::uint64_t /*finish_cycle*/) {
  const std::uint64_t smsp_key =
      (std::uint64_t(w.sm) << 8) | w.smsp;
  if (sema.kind == kSemaTmemLoad) {
    double lat = 0.0, svc = 0.0;
    kind_lat_service(s, inst, 52, lat, svc);
    if (lat <= 0.0 && svc <= 0.0) return {};
    double& free = tmem_pipe_free_[smsp_key];
    const double pstart = std::max(static_cast<double>(s.now()), free);
    free = pstart + svc;
    if (lat <= 0.0) return {};
    const std::uint64_t done = static_cast<std::uint64_t>(
        std::ceil(pstart + lat - 1e-9));
    auto& until = sttm_until_[w.warp_index];
    until = std::max(until, done);
    return {done, 0};
  }
  if (sema.kind == kSemaTmemStore) {
    double lat = 0.0, svc = 0.0;
    kind_lat_service(s, inst, 53, lat, svc);
    if (lat <= 0.0 && svc <= 0.0) return {};
    double& free = tmem_pipe_free_[smsp_key];
    const double pstart = std::max(static_cast<double>(s.now()), free);
    free = pstart + svc;
    const std::uint64_t done = static_cast<std::uint64_t>(
        std::ceil(pstart + lat - 1e-9));
    auto& until = sttm_until_[w.warp_index];
    until = std::max(until, done);
    if (sttm_rbar_lead_ > 0.0 && lat > 0.0) {
      const std::uint64_t lead =
          static_cast<std::uint64_t>(sttm_rbar_lead_);
      const std::uint64_t floor =
          static_cast<std::uint64_t>(pstart) + 1;
      const std::uint64_t rready = done > lead
          ? std::max<std::uint64_t>(floor, done - lead)
          : floor;
      return {0, rready};
    }
    return {};
  }
  if (sema.kind == kSemaTmemWaitStore) {
    const auto& t = s.job().templates[inst.template_index];
    if (empty_fence_cycles_ <= 0.0 || t.scoreboard_write >= 7)
      return {};
    std::uint64_t until = 0;
    if (const auto it = sttm_until_.find(w.warp_index);
        it != sttm_until_.end())
      until = it->second;
    return {std::max(s.now() +
                         static_cast<std::uint64_t>(empty_fence_cycles_),
                     until),
            0};
  }
  return {};
}

bool BlackwellModule::tmem_alloc_ready(
    Simulator& s, WarpState& w, const InstanceSemantics& sema) {
  const std::uint64_t cols = sema.field[0];
  if (cols == kSemaNoObject)
    throw EngineError("missing_fact:tmem_columns (warp " +
                      std::to_string(w.warp_index) + ")");
  auto& free = tmem_free_.emplace(w.sm, tmem_budget_).first->second;
  if (tmem_dbg())
    std::fprintf(stderr,
                 "TMEM alloc cyc=%llu sm=%u cta=%u warp=%u inst=%llu "
                 "cols=%llu free=%llu hold=%llu %s\n",
                 (unsigned long long)s.now(), w.sm, w.cta, w.warp_index,
                 (unsigned long long)w.next_instance,
                 (unsigned long long)cols, (unsigned long long)free,
                 (unsigned long long)tmem_hold_[w.cta],
                 free < cols ? "BLOCK" : "ok");
  if (free < cols) {
    tmem_waiters_.push_back(w.warp_index);
    w.last_wait = WaitBucket::kResource;
    w.retry_at = 0;  // woken by dealloc on this SM
    ++tele_[kTmemBlocks];
    stall_detail_ = "tmem_alloc";
    return false;
  }
  free -= cols;
  tmem_hold_[w.cta] += cols;
  ++tele_[kTmemAllocs];
  return true;
}

void BlackwellModule::tmem_dealloc(
    Simulator& s, WarpState& w, const InstanceSemantics& sema) {
  const std::uint64_t cols = sema.field[0];
  std::uint64_t freed = 0;
  if (cols == kSemaNoObject) {
    freed = tmem_hold_[w.cta];
    tmem_hold_[w.cta] = 0;
  } else {
    freed = std::min(cols, tmem_hold_[w.cta]);
    tmem_hold_[w.cta] -= freed;
  }
  // an SM whose first TMEM event is a dealloc (the non-allocating CTA
  // of a cta_group::2 pair frees 0) must start from the budget, not 0
  auto& free = tmem_free_.emplace(w.sm, tmem_budget_).first->second;
  free += freed;
  if (tmem_dbg())
    std::fprintf(stderr,
                 "TMEM dealloc cyc=%llu sm=%u cta=%u warp=%u inst=%llu "
                 "cols=%llu freed=%llu free=%llu\n",
                 (unsigned long long)s.now(), w.sm, w.cta, w.warp_index,
                 (unsigned long long)w.next_instance,
                 (unsigned long long)cols, (unsigned long long)freed,
                 (unsigned long long)free);
  // wake warps parked on an exhausted budget in this SM
  for (const auto wi : tmem_waiters_) {
    auto& w2 = s.warp(wi);
    if (!w2.done && w2.sm == w.sm) s.mark_warp_for_eval(w2);
  }
}

}  // namespace cyclescope
