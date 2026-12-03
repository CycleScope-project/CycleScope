#include "arch/hopper/module.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "core/semantics_kinds.hpp"
#include "core/simulator.hpp"
#include "core/generated/parameter_schema.hpp"

namespace TR = cyclescope::core::parameter_fields::TIMING_ROW;
namespace PF = cyclescope::core::parameter_fields::HOPPER_PROXY_FENCE;

namespace cyclescope {

void HopperModule::on_load(Simulator& s) {
  acc_.assign(s.job().warps.size(), AccWindow{});
  // wgmma ops per warp: a live warp with no wgmma left is not an
  // expected rendezvous member
  wg_total_.assign(s.job().warps.size(), 0);
  for (std::size_t wi = 0; wi < s.job().warps.size(); ++wi) {
    const auto& info = s.job().warps[wi];
    for (std::uint64_t i = info.first_instance;
         i < info.first_instance + info.instance_count; ++i) {
      const auto& inst = s.job().instances[i];
      if (inst.semantics != kNone32 &&
          s.job().semantics[inst.semantics].kind == kSemaWgmma)
        ++wg_total_[wi];
    }
  }
  pf_sm_until_.assign(s.job().launch.sm_count, 0.0);
  pf_smsp_until_.assign(s.job().launch.sm_count, {});
  pf_warp_until_.assign(s.job().warps.size(), 0.0);
  pf_membar_drained_.assign(s.job().warps.size(), false);
  steal_cycles_.assign(s.job().warps.size(), 0);
  steal_reuse_floor_.assign(s.job().warps.size(), 0);
  steal_coresident_.assign(s.job().warps.size(), false);
  steal_rs_.assign(s.job().warps.size(), false);
  sm_inflight_.assign(s.job().launch.sm_count, {});
  sm_steal_window_.assign(s.job().launch.sm_count, {});
  deferred_ops_.assign(s.job().warps.size(), 0);
  unlaunched_groups_.assign(s.job().warps.size(), 0);
  arrive_meet_.assign(s.job().warps.size(), false);
  // schema-29 proxy_fence leaf (initialization USES)
  for (std::uint64_t ui = 0; ui < s.job().uses.size(); ++ui) {
    const auto& u = s.job().uses[ui];
    if (u.schema_id != 29) continue;
    const auto& f = s.rt().resolve(ui, s.engine_facts(), nullptr);
    pf_enabled_ = f.count(PF::ENABLED) &&
        MechanismRuntime::field(f, PF::ENABLED, 0.0) != 0.0;
    pf_latency_ = MechanismRuntime::field(f, PF::LATENCY_CYCLES, 0.0);
    pf_sm_drain_ = MechanismRuntime::field(
        f, PF::SM_DRAIN_BYTES_PER_CYCLE, 0.0);
    pf_smsp_drain_ = MechanismRuntime::field(
        f, PF::SMSP_DRAIN_BYTES_PER_CYCLE, 0.0);
    pf_capacity_ = static_cast<std::uint64_t>(MechanismRuntime::field(
        f, PF::QUEUE_CAPACITY_BYTES, 0.0));
  }
  if (!pf_enabled_) ++tele_[kProxyFenceDisabled];
  // wgmma_timing v3 S1 + wgmma_dispatch_v2: the read-stage steal applies to
  // fma_smsp, fmaheavy_smsp, and alu_smsp
  tmpl_steal_unit_.assign(s.job().templates.size(), false);
  for (std::size_t ti = 0; ti < s.job().templates.size(); ++ti) {
    const auto& t = s.job().templates[ti];
    const auto& svc = s.service_fields(t);
    const std::uint32_t res = s.service_resource(t, svc, 0);
    const char* un = res == kNone32 ? nullptr : s.stall_unit_name(res);
    if (!un) continue;
    const std::string_view u = un;
    tmpl_steal_unit_[ti] =
        u == "fma_smsp" || u == "fmaheavy_smsp" || u == "alu_smsp";
  }
}

// proxy_fence inflight object = a synchronous shared store: MACC
// shared space (flags&7 == 1) + store (0x40), excluding async stores
// (STAS/TMA/bulk); bytes = sum of sector byte_mask popcounts
bool HopperModule::sync_shared_store(
    const Simulator& s, const InstructionInstance& inst,
    const InstanceSemantics& sema, std::uint64_t* bytes) const {
  return s.sync_shared_store(inst, sema, bytes);
}

bool HopperModule::instance_ready(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) {
  stall_detail_ = nullptr;
  if (sema.kind == kSemaWgmma) return wgmma_ready(s, w, inst, sema);
  if (sema.kind == kSemaWarpgroupWait)
    return warpgroup_wait_ready(s, w, sema);
  // proxy_fence queue-capacity backpressure on shared stores
  if (pf_enabled_ && pf_capacity_ && pf_sm_drain_ > 0 &&
      w.sm < pf_sm_until_.size()) {
    std::uint64_t bytes = 0;
    if (sync_shared_store(s, inst, sema, &bytes)) {
      const double pending =
          (pf_sm_until_[w.sm] - static_cast<double>(s.now())) *
          pf_sm_drain_;
      if (pending > static_cast<double>(pf_capacity_)) {
        // cycle the backlog drains back below the capacity
        const std::uint64_t retry = static_cast<std::uint64_t>(
            std::ceil(pf_sm_until_[w.sm] -
                      static_cast<double>(pf_capacity_) /
                          pf_sm_drain_));
        w.retry_at = retry;
        ++tele_[kProxyFenceBackpressure];
        stall_detail_ = "proxy_fence";
        return false;
      }
    }
  }
  return handoff_ready(s, w, inst);
}

// wgmma issue steal (wgmma_dispatch_v2 + protocol-v5 C3+C7+R): SM-wide across
// all warpgroups on the SM while any wgmma op is active [active_from, complete),
// applying to fma_smsp, fmaheavy_smsp, and alu_smsp
ArchitectureModule::IssueSteal HopperModule::issue_steal(
    const Simulator& s, const WarpState& w,
    const InstructionTemplate& t) const {
  IssueSteal out;
  if (w.sm >= sm_steal_window_.size() || sm_steal_window_[w.sm].empty())
    return out;
  const auto ti = static_cast<std::size_t>(&t - s.job().templates.data());
  if (ti >= tmpl_steal_unit_.size() || !tmpl_steal_unit_[ti])
    return out;
  const double now_d = static_cast<double>(s.now());
  for (const auto& e : sm_steal_window_[w.sm]) {
    if (e.active_from <= now_d && now_d < static_cast<double>(e.complete)) {
      out.floor = std::max(out.floor, e.floor);
      out.reuse_floor = std::max(out.reuse_floor, e.reuse_floor);
      out.rs = out.rs || e.rs;
    }
  }
  if (out.floor == 0) return out;
  ++steal_applied_;
  return out;
}

// wgmma co-resident dependent penalty (protocol-v3 C4): warps of
// OTHER warpgroups pay +half-cycle on a dependency-triggered issue
// while an op marked coresident is in flight on the SM
bool HopperModule::coresident_dependent_penalty(
    const Simulator& s, const WarpState& w) const {
  if (w.sm >= sm_inflight_.size()) return false;
  if (s.async_groups().pending_groups(AsyncGroups::kWgmma,
                                      w.warp_index, s.now()) != 0)
    return false;
  for (const auto& e : sm_inflight_[w.sm])
    if (e.coresident && e.complete > s.now()) return true;
  return false;
}

void HopperModule::on_instance_issue(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema, std::uint64_t finish_cycle) {
  switch (sema.kind) {
    case kSemaWgmma:
      wgmma_issue(s, w, inst, sema);
      return;
    case kSemaWarpgroupArrive:
      wg_open_[w.warp_index] = true;
      if (w.warp_index < arrive_meet_.size())
        arrive_meet_[w.warp_index] = true;
      return;
    case kSemaDescriptorVisibility:
      if (sema.field[0] == 5 && pf_enabled_) {
        // WP-3: MEMBAR.ALL.CTA (always emitted before FENCE.VIEW.ASYNC.S
        // by ptxas for fence.proxy.async.shared::cta) already drained
        // this warp's stores; do not double-charge proxy_fence latency
        if (w.warp_index < pf_membar_drained_.size() &&
            pf_membar_drained_[w.warp_index]) {
          pf_membar_drained_[w.warp_index] = false;
          return;
        }
        // standalone FENCE.VIEW.ASYNC.S / proxy fence: block until THIS
        // warp's queued shared stores have drained (per-warp scope)
        double drain = static_cast<double>(s.now());
        if (w.warp_index < pf_warp_until_.size()) {
          drain = std::max(drain, pf_warp_until_[w.warp_index]);
          pf_warp_until_[w.warp_index] = 0.0;
        }
        s.block_warp(w, static_cast<std::uint64_t>(
            std::ceil(drain + pf_latency_)),
                     WaitBucket::kCollective);
        // the helper does not name the block; record the semantic
        // kind so the stall ledger reports suspended:<kind>
        w.block_kind = sema.kind;
        ++tele_[kFenceBlocks];
      }
      return;
    default: {
      const std::string_view cls =
          s.job().strings.c_str() +
          s.job().templates[inst.template_index].operation_class;
      if (cls.rfind("MEMBAR.", 0) == 0 && cls.size() >= 4 &&
          cls.compare(cls.size() - 4, 4, ".CTA") == 0) {
        if (w.warp_index < pf_warp_until_.size()) {
          pf_warp_until_[w.warp_index] = 0.0;
          pf_membar_drained_[w.warp_index] = true;
        }
        return;
      }
      break;
    }
  }
  // synchronous shared stores enter the SM capacity ledger and this
  // warp's per-warp proxy_fence drain FIFO
  if (pf_enabled_ && w.sm < pf_sm_until_.size()) {
    std::uint64_t bytes = 0;
    if (sync_shared_store(s, inst, sema, &bytes) && bytes) {
      const double now = static_cast<double>(s.now());
      if (pf_sm_drain_ > 0)
        pf_sm_until_[w.sm] = std::max(now, pf_sm_until_[w.sm]) +
            static_cast<double>(bytes) / pf_sm_drain_;
      if (pf_smsp_drain_ > 0) {
        auto& q = pf_smsp_until_[w.sm][w.smsp % 4];
        q = std::max(now, q) +
            static_cast<double>(bytes) / pf_smsp_drain_;
      }
      if (w.warp_index < pf_warp_until_.size()) {
        const double rate = pf_smsp_drain_ > 0 ? pf_smsp_drain_ : pf_sm_drain_;
        if (rate > 0)
          pf_warp_until_[w.warp_index] =
              std::max(now, pf_warp_until_[w.warp_index]) +
              static_cast<double>(bytes) / rate;
        pf_membar_drained_[w.warp_index] = false;
      }
    }
  }
}

void HopperModule::on_event(Simulator&, const Event&) {}

void HopperModule::collect_tele(std::vector<TelemetryRow>& tele) {
  tele_[kStealBlocks] = steal_applied_;
  for (std::uint32_t c = 0; c < kHopperTeleCount; ++c)
    if (tele_[c]) tele.push_back({3, c, tele_[c]});
}

}  // namespace cyclescope
