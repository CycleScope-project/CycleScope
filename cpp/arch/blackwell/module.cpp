#include "arch/blackwell/module.hpp"

#include "core/mechanism_runtime.hpp"
#include "core/semantics_kinds.hpp"
#include "core/simulator.hpp"
#include "core/generated/parameter_schema.hpp"

namespace TR = cyclescope::core::parameter_fields::TIMING_ROW;
namespace BT = cyclescope::core::parameter_fields::BLACKWELL_TMEM;

namespace cyclescope {

double BlackwellModule::kind_value(
    Simulator& s, const InstructionInstance& inst,
    std::uint32_t kind) const {
  const auto* f = s.template_timing_fields(
      inst.template_index, kind, s.engine_facts());
  if (!f || MechanismRuntime::field(*f, TR::ENABLED, 1.0) == 0.0)
    return 0;
  return MechanismRuntime::field(*f, TR::CYCLES, 0.0);
}

std::uint64_t BlackwellModule::kind_cycles(
    Simulator& s, const InstructionInstance& inst,
    std::uint32_t kind) const {
  return static_cast<std::uint64_t>(kind_value(s, inst, kind));
}

void BlackwellModule::kind_lat_service(
    Simulator& s, const InstructionInstance& inst, std::uint32_t kind,
    double& lat, double& service) const {
  lat = service = 0.0;
  const auto* f = s.template_timing_fields(
      inst.template_index, kind, s.engine_facts());
  if (!f || MechanismRuntime::field(*f, TR::ENABLED, 1.0) == 0.0)
    return;
  lat = MechanismRuntime::field(*f, TR::CYCLES, 0.0);
  service = MechanismRuntime::field(*f, TR::PIPE_SERVICE_CYCLES, 0.0);
}

void BlackwellModule::on_load(Simulator& s) {
  for (std::uint64_t ui = 0; ui < s.job().uses.size(); ++ui) {
    const auto& u = s.job().uses[ui];
    if (u.schema_id != 31) continue;
    const auto& f = s.rt().resolve(ui, s.engine_facts(), nullptr);
    if (f.count(BT::COLUMNS_LIVE))
      tmem_budget_ = static_cast<std::uint64_t>(
          MechanismRuntime::field(f, BT::COLUMNS_LIVE, 512.0));
    empty_fence_cycles_ =
        MechanismRuntime::field(f, BT::EMPTY_FENCE_CYCLES, 0.0);
    sttm_rbar_lead_ = MechanismRuntime::field(
        f, BT::STTM_READ_BARRIER_LEAD_CYCLES, 0.0);
    tcgen05_l1_depth_ = static_cast<std::uint64_t>(
        MechanismRuntime::field(f, BT::TCGEN05_L1_DEPTH, 0.0));
    tcgen05_l2_depth_ = static_cast<std::uint64_t>(
        MechanismRuntime::field(f, BT::TCGEN05_L2_DEPTH, 0.0));
    tcgen05_l1_latency_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_LATENCY_CYCLES, 0.0);
    tcgen05_l1_drain_mma_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_MMA_CYCLES, 0.0);
    tcgen05_l1_drain_copy_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_COPY_CYCLES, 0.0);
    tcgen05_l1_drain_commit_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_COMMIT_CYCLES, 0.0);
    tcgen05_mma_l2_release_ratio_ = MechanismRuntime::field(
        f, BT::TCGEN05_MMA_L2_RELEASE_RATIO, 0.0);
    tcgen05_mma_l2_release_cycles_ = MechanismRuntime::field(
        f, BT::TCGEN05_MMA_L2_RELEASE_CYCLES, 0.0);
    tcgen05_l1_latency_copy_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_LATENCY_COPY_CYCLES, 0.0);
    tcgen05_l1_drain_mma_pair_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_MMA_PAIR_CYCLES, 0.0);
    tcgen05_l1_drain_block_scaled_pair_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_BLOCK_SCALED_PAIR_CYCLES, 0.0);
    tcgen05_l1_drain_commit_pair_ = MechanismRuntime::field(
        f, BT::TCGEN05_L1_DRAIN_COMMIT_PAIR_CYCLES, 0.0);
    tcgen05_pair_queue_depth_ = static_cast<std::uint64_t>(
        MechanismRuntime::field(f, BT::TCGEN05_PAIR_QUEUE_DEPTH, 0.0));
    tcgen05_pair_staging_depth_ = static_cast<std::uint64_t>(
        MechanismRuntime::field(f, BT::TCGEN05_PAIR_STAGING_DEPTH, 0.0));
    tcgen05_pair_release_mma_cycles_ = MechanismRuntime::field(
        f, BT::TCGEN05_PAIR_RELEASE_MMA_CYCLES, 0.0);
    tcgen05_pair_release_mma_operand_read_ratio_ = MechanismRuntime::field(
        f, BT::TCGEN05_PAIR_RELEASE_MMA_OPERAND_READ_RATIO, 0.0);
    tcgen05_pair_release_copy_cycles_ = MechanismRuntime::field(
        f, BT::TCGEN05_PAIR_RELEASE_COPY_CYCLES, 0.0);
  }
}

bool BlackwellModule::instance_ready(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) {
  stall_detail_ = nullptr;
  switch (sema.kind) {
    case kSemaTmemAlloc:
      return tmem_alloc_ready(s, w, sema);
    case kSemaTmemWaitStore: {
      const auto& t = s.job().templates[inst.template_index];
      if (empty_fence_cycles_ > 0.0 && t.scoreboard_write < 7)
        return true;
      const auto it = sttm_until_.find(w.warp_index);
      if (it != sttm_until_.end() && it->second > s.now()) {
        w.last_wait = WaitBucket::kCollective;
        w.retry_at = it->second;
        ++tele_[kTmemWaitStalls];
        stall_detail_ = "tmem_wait_store";
        return false;
      }
      return true;
    }
    case kSemaUmmaIssue:
    case kSemaTmemCopy:
    case kSemaUmmaCommit:
      if (tcgen05_l1_depth_ > 0)
        return tcgen_admission_ready(s, w);
      return true;
    default:
      return true;
  }
}

void BlackwellModule::on_instance_issue(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema, std::uint64_t finish_cycle) {
  switch (sema.kind) {
    case kSemaUmmaIssue:
      if (tcgen05_l1_depth_ > 0)
        tcgen_enqueue(s, w, inst, sema, kTcgenUmma);
      else
        umma_issue(s, w, inst, sema, finish_cycle);
      break;
    case kSemaUmmaCommit:
      if (tcgen05_l1_depth_ > 0)
        tcgen_enqueue(s, w, inst, sema, kTcgenCommit);
      else
        umma_commit(s, w, inst, sema);
      break;
    case kSemaTmemDealloc:
      tmem_dealloc(s, w, sema);
      break;
    case kSemaTmemRelinquish:
      break;  // alloc permission only; no time semantics yet
    case kSemaTmemCopy: {
      if (tcgen05_l1_depth_ > 0) {
        tcgen_enqueue(s, w, inst, sema, kTcgenCopy);
        break;
      }
      const std::uint64_t done = std::max(
          finish_cycle, s.tensor_operand_path_finish(
              w.sm, s.now(), kind_value(s, inst, 55)));
      umma_done_[w.warp_index].push_back(done);
      auto& u = sttm_until_[w.warp_index];
      u = std::max(u, done);
      break;
    }
    case kSemaTmemStore:
    case kSemaTmemLoad:
      // T1 accounts for the pipe and completion in
      // on_instance_barriers(); no duplicate issue-side update here.
      break;
    case kSemaClcQuery:
      clc_query(s, w, inst, sema);
      break;
    default:
      break;
  }
}

void BlackwellModule::on_event(Simulator& s, const Event& e) {
  if (e.kind != Event::kArch) return;
  const std::uint8_t op = static_cast<std::uint8_t>(e.payload >> 56);
  if (op == kTcgenDrain) {
    const std::uint32_t sm =
        static_cast<std::uint32_t>(e.payload & 0xFFFFFFFFull);
    auto& st = tcgen_sm_[sm];
    if (st.next_drain_event && s.now() >= st.next_drain_event)
      st.next_drain_event = 0;
    tcgen_drain_sm(s, sm);
    return;
  }
  const std::uint32_t object =
      static_cast<std::uint32_t>(e.payload & 0xFFFFFFFFull);
  const std::uint32_t mask =
      static_cast<std::uint32_t>((e.payload >> 32) & 0xFFFFFFull);
  const auto& w = s.warp(e.warp);
  const std::uint32_t seg = s.seg_of(w);
  const std::uint32_t issuer_rank =
      s.job().ctas[w.cta].cluster_rank;
  auto fire = [&](std::uint32_t rank) {
    const auto [sg, ob] =
        s.resolve_destination(seg, object, rank, issuer_rank);
    if (op == kArrive1) {
      s.mbarrier_arrive(sg, ob, 1, 0, e.warp);
    } else if (op == kTx16) {
      s.mbarrier_complete_tx(sg, ob, 16);
    } else {
      // STAS: payload mask field carries the rank; bytes are in
      // pending_ keyed by payload
      const auto it = pending_.find(e.payload);
      const std::uint64_t bytes =
          it == pending_.end() ? 0 : it->second.second;
      s.mbarrier_complete_tx(sg, ob, bytes);
      if (it != pending_.end()) pending_.erase(it);
    }
  };
  if (mask == 0 || op == kTxN) {
    fire(op == kTxN ? mask : issuer_rank);
    return;
  }
  for (std::uint32_t r = 0; r < 24; ++r)
    if (mask >> r & 1) fire(r);
}

void BlackwellModule::collect_tele(std::vector<TelemetryRow>& tele) {
  for (std::uint32_t c = 0; c < kBlackwellTeleCount; ++c)
    if (tele_[c]) tele.push_back({3, 16 + c, tele_[c]});
}

}  // namespace cyclescope
