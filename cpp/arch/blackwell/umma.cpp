// UMMA: shared per-SM tensor pipe (tensor.pipe kind 63 beat +
// tensor.completion kind 64), UTCBAR commit arrive
// (kind-51 + kind-59 for cta_group 2).  cta_group-2 non-leader CTAs
// are simplified to an immediate completion + telemetry (docs/en/design/engine.md).

#include "arch/blackwell/module.hpp"

#include <algorithm>
#include <cmath>

#include "core/semantics_kinds.hpp"
#include "core/simulator.hpp"
#include "core/generated/parameter_schema.hpp"

namespace TR = cyclescope::core::parameter_fields::TIMING_ROW;

namespace cyclescope {


namespace {

std::uint64_t ceil_cycle(double v) {
  return static_cast<std::uint64_t>(std::ceil(v - 1e-9));
}

}  // namespace

double BlackwellModule::tcgen_head_latency(const TcgenEntry& e) const {
  if (e.kind == kTcgenCopy && tcgen05_l1_latency_copy_ > 0.0)
    return tcgen05_l1_latency_copy_;
  return tcgen05_l1_latency_;
}

double BlackwellModule::tcgen_head_drain(const TcgenEntry& e) const {
  if (e.group == 2) {
    if (e.kind == kTcgenUmma) {
      if (e.block_scaled &&
          tcgen05_l1_drain_block_scaled_pair_ > 0.0)
        return tcgen05_l1_drain_block_scaled_pair_;
      if (tcgen05_l1_drain_mma_pair_ > 0.0)
        return tcgen05_l1_drain_mma_pair_;
      return tcgen05_l1_drain_mma_;
    }
    if (e.kind == kTcgenCommit) {
      if (tcgen05_l1_drain_commit_pair_ > 0.0)
        return tcgen05_l1_drain_commit_pair_;
      return tcgen05_l1_drain_commit_;
    }
    return tcgen05_l1_drain_copy_;
  }
  return e.kind == kTcgenUmma ? tcgen05_l1_drain_mma_
      : e.kind == kTcgenCopy ? tcgen05_l1_drain_copy_
      : tcgen05_l1_drain_commit_;
}

std::uint64_t BlackwellModule::tcgen_head_departure(
    const TcgenWarpQueue& ws) const {
  const auto& head = ws.l1.front();
  return ceil_cycle(std::max(
      static_cast<double>(head.issue_t) + tcgen_head_latency(head),
      ws.l1_prev_dep + tcgen_head_drain(head)));
}

void BlackwellModule::tcgen_pair_purge(
    TcgenSmState& smst, std::uint64_t now) {
  const auto passed = static_cast<std::uint64_t>(std::count_if(
      smst.pair_release.begin(), smst.pair_release.end(),
      [now](std::uint64_t r) { return r <= now; }));
  smst.pair_events += passed;
  smst.pair_release.erase(
      std::remove_if(smst.pair_release.begin(), smst.pair_release.end(),
                     [now](std::uint64_t r) { return r <= now; }),
      smst.pair_release.end());
}

bool BlackwellModule::tcgen_pair_full(
    TcgenSmState& smst, std::uint64_t now) {
  if (!tcgen05_pair_queue_depth_) return false;
  tcgen_pair_purge(smst, now);
  const std::uint64_t extra = std::min<std::uint64_t>(
      smst.pair_events ? smst.pair_events - 1 : 0,
      tcgen05_pair_staging_depth_);
  return smst.pair_release.size() >= tcgen05_pair_queue_depth_ + extra;
}

bool BlackwellModule::tcgen_admission_ready(Simulator& s, WarpState& w) {
  tcgen_drain_sm(s, w.sm);
  auto& ws = tcgen_warps_[w.warp_index];
  if (ws.l1.size() < tcgen05_l1_depth_) return true;

  const auto& head = ws.l1.front();
  std::uint64_t retry = tcgen_head_departure(ws);
  auto& smst = tcgen_sm_[w.sm];
  if (head.group != 2 &&
      smst.l2_release.size() >= tcgen05_l2_depth_ &&
      !smst.l2_release.empty()) {
    retry = std::max(retry,
                     *std::min_element(smst.l2_release.begin(),
                                       smst.l2_release.end()));
  }
  if (head.group == 2 && tcgen_pair_full(smst, s.now()) &&
      !smst.pair_release.empty()) {
    retry = std::max(retry,
                     *std::min_element(smst.pair_release.begin(),
                                       smst.pair_release.end()));
  }
  retry = std::max(retry, s.now() + 1);
  w.last_wait = WaitBucket::kResource;
  w.retry_at = retry;
  stall_detail_ = "tcgen05_queue";
  smst.waiters.insert(w.warp_index);
  tcgen_schedule(s, w.sm, retry);
  return false;
}

void BlackwellModule::tcgen_enqueue(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema, TcgenKind kind) {
  TcgenEntry e;
  e.kind = kind;
  e.warp = w.warp_index;
  e.issue_t = s.now();
  e.object = sema.field[0];
  e.group = sema.field[1];
  e.mask = sema.field[2];
  if (kind == kTcgenUmma || kind == kTcgenCommit) {
    e.group = sema.field[1];
  } else if (kind == kTcgenCopy) {
    auto& cg = copy_cta_group_[inst.template_index];
    if (!cg) {
      cg = 1;
      if (const auto ax = s.rt().axis_id("cta_group"))
        for (const auto& [k, v] :
             s.template_capture_facts(inst.template_index))
          if (k == *ax) { cg = v; break; }
    }
    e.group = cg;
  }
  if (kind == kTcgenUmma) {
    e.block_scaled = sema.field[0] >= 4 && sema.field[0] <= 6;
    e.pair_follower = sema.field[1] == 2 &&
        !s.job().ctas[w.cta].is_pair_leader;
    if (!e.pair_follower) {
      const auto* bf = s.template_timing_fields(
          inst.template_index, kTimingTensorPipeBeat, s.engine_facts());
      double beat = 0.0, rate = 0.0;
      if (bf && MechanismRuntime::field(*bf, TR::ENABLED, 1.0) != 0.0) {
        beat = MechanismRuntime::field(*bf, TR::CYCLES, 0.0);
        rate = MechanismRuntime::field(
            *bf, TR::OPERAND_READ_BYTES_PER_CYCLE, 0.0);
      }
      e.beat = static_cast<std::uint64_t>(beat);
      e.op_read = umma_operand_read(
          s, inst, sema, static_cast<double>(e.beat), rate);
      e.comp_lat = kind_cycles(s, inst, kTimingTensorResultLatency);
    }
  } else if (kind == kTcgenCopy) {
    e.copy_dur = kind_value(s, inst, 55);
  } else {
    e.commit_lat = kind_cycles(s, inst, 51);
    e.pair_lat = kind_cycles(s, inst, 59);
  }

  auto& ws = tcgen_warps_[w.warp_index];
  ws.l1.push_back(e);
  auto& smst = tcgen_sm_[w.sm];
  smst.warps.insert(w.warp_index);
  tcgen_drain_sm(s, w.sm);
}

void BlackwellModule::tcgen_schedule(
    Simulator& s, std::uint32_t sm, std::uint64_t cycle) {
  if (!cycle) return;
  cycle = std::max(cycle, s.now() + 1);
  auto& smst = tcgen_sm_[sm];
  if (smst.next_drain_event && smst.next_drain_event <= cycle)
    return;
  s.enqueue_arch(cycle, 0,
                 (std::uint64_t(kTcgenDrain) << 56) |
                     (sm & 0xFFFFFFFFull));
  smst.next_drain_event = cycle;
}

void BlackwellModule::tcgen_execute(
    Simulator& s, const TcgenEntry& e, std::uint64_t now) {
  const std::uint32_t sm = s.warp(e.warp).sm;
  auto& smst = tcgen_sm_[sm];
  if (e.kind == kTcgenUmma) {
    if (e.pair_follower) {
      umma_done_[e.warp].push_back(now);
      ++tele_[kUmmaPairFollower];
      return;
    }
    if (e.group == 2 && tcgen05_pair_queue_depth_) {
      tcgen_pair_purge(smst, now);
      if (smst.pair_release.empty()) smst.pair_events = 0;
    }
    const std::uint64_t start = s.tensor_mma_start(
        sm, now, e.beat, e.op_read);
    if (e.group == 2 && tcgen05_pair_queue_depth_) {
      const double op_dur = e.op_read > 0.0
          ? e.op_read : static_cast<double>(e.beat);
      smst.pair_release.push_back(ceil_cycle(
          static_cast<double>(start) + tcgen05_pair_release_mma_cycles_ +
          tcgen05_pair_release_mma_operand_read_ratio_ * op_dur));
      smst.pair_last_start = std::max(
          smst.pair_last_start, static_cast<double>(start));
    }
    const std::uint64_t done = start + e.beat + e.comp_lat;
    umma_done_[e.warp].push_back(done);
    ++tele_[kUmmaIssues];
    if (e.group != 2) {
      if (tcgen05_mma_l2_release_cycles_ > 0.0) {
        const double op_dur = e.op_read > 0.0
            ? e.op_read : static_cast<double>(e.beat);
        const double op_start = std::max(static_cast<double>(now),
                                         smst.sm_op_free);
        smst.sm_op_free = op_start + op_dur;
        const std::uint64_t release = ceil_cycle(
            op_start + std::min(tcgen05_mma_l2_release_cycles_, op_dur));
        if (release > now) smst.l2_release.push_back(release);
      } else {
        const std::uint64_t release = ceil_cycle(
            static_cast<double>(start) +
            static_cast<double>(e.beat) * tcgen05_mma_l2_release_ratio_);
        if (release > now) smst.l2_release.push_back(release);
      }
    }
    return;
  }
  if (e.kind == kTcgenCopy) {
    if (e.group == 2 && tcgen05_pair_queue_depth_) {
      tcgen_pair_purge(smst, now);
      if (smst.pair_release.empty()) smst.pair_events = 0;
    }
    const std::uint64_t done =
        s.tensor_operand_path_finish(sm, now, e.copy_dur);
    if (e.group == 2 && tcgen05_pair_queue_depth_) {
      const double start = static_cast<double>(done) - e.copy_dur;
      smst.pair_release.push_back(ceil_cycle(
          start + tcgen05_pair_release_copy_cycles_));
      smst.pair_last_start = std::max(smst.pair_last_start, start);
    }
    umma_done_[e.warp].push_back(done);
    auto& until = sttm_until_[e.warp];
    until = std::max(until, done);
    if (e.group != 2) {
      const double op_start = std::max(static_cast<double>(now),
                                       smst.sm_op_free);
      smst.sm_op_free = op_start + e.copy_dur;
      const std::uint64_t release = ceil_cycle(smst.sm_op_free);
      if (release > now) smst.l2_release.push_back(release);
    }
    return;
  }
  if (e.group == 2 && tcgen05_pair_queue_depth_) {
    tcgen_pair_purge(smst, now);
    if (smst.pair_release.empty()) smst.pair_events = 0;
    const double st = std::max(static_cast<double>(now),
                               smst.pair_last_start);
    if (st > static_cast<double>(now))
      smst.pair_release.push_back(ceil_cycle(st));
  }
  umma_commit_at(s, e, now);
}

void BlackwellModule::tcgen_drain_sm(Simulator& s, std::uint32_t sm) {
  auto& smst = tcgen_sm_[sm];
  const std::uint64_t now = s.now();
  if (smst.next_drain_event && smst.next_drain_event <= now)
    smst.next_drain_event = 0;
  smst.l2_release.erase(
      std::remove_if(smst.l2_release.begin(), smst.l2_release.end(),
                     [now](std::uint64_t r) { return r <= now; }),
      smst.l2_release.end());

  for (;;) {
    // cta_group::2 heads drain through L1 without consuming or waiting
    // on the cta_group::1 L2 occupancy cap.
    const bool l2_full =
        smst.l2_release.size() >= tcgen05_l2_depth_;
    const bool pair_full = tcgen_pair_full(smst, now);
    std::uint32_t best_warp = 0;
    std::uint64_t best_dep = 0;
    for (const auto wi : smst.warps) {
      auto it = tcgen_warps_.find(wi);
      if (it == tcgen_warps_.end() || it->second.l1.empty()) continue;
      if (l2_full && it->second.l1.front().group != 2) continue;
      if (pair_full && it->second.l1.front().group == 2) continue;
      const std::uint64_t dep = tcgen_head_departure(it->second);
      if (!best_dep || dep < best_dep ||
          (dep == best_dep && wi < best_warp)) {
        best_dep = dep;
        best_warp = wi;
      }
    }
    if (!best_dep || best_dep > now) break;

    auto& ws = tcgen_warps_[best_warp];
    TcgenEntry e = ws.l1.front();
    ws.l1.pop_front();
    tcgen_execute(s, e, now);
    ws.l1_prev_dep = static_cast<double>(now);
  }

  // A departure into L2 makes room in exactly one warp's L1; re-judge
  // admission waiters whose own FIFO is no longer full.
  for (auto it = smst.waiters.begin(); it != smst.waiters.end();) {
    const auto wi = *it;
    auto q = tcgen_warps_.find(wi);
    if (q != tcgen_warps_.end() &&
        q->second.l1.size() < tcgen05_l1_depth_) {
      auto& wr = s.warp(wi);
      if (!wr.done) s.mark_warp_for_eval(wr);
      it = smst.waiters.erase(it);
    } else {
      ++it;
    }
  }

  std::uint64_t next = 0;
  const bool l2_full =
      smst.l2_release.size() >= tcgen05_l2_depth_;
  const bool have_l2_release = !smst.l2_release.empty();
  const std::uint64_t min_l2_release = have_l2_release
      ? *std::min_element(smst.l2_release.begin(), smst.l2_release.end())
      : 0;
  const bool pair_full = tcgen_pair_full(smst, now);
  const bool have_pair_release = !smst.pair_release.empty();
  const std::uint64_t min_pair_release = have_pair_release
      ? *std::min_element(smst.pair_release.begin(), smst.pair_release.end())
      : 0;
  for (const auto wi : smst.warps) {
    auto it = tcgen_warps_.find(wi);
    if (it == tcgen_warps_.end() || it->second.l1.empty()) continue;
    std::uint64_t cand = tcgen_head_departure(it->second);
    if (it->second.l1.front().group != 2 && l2_full && have_l2_release)
      cand = std::max(cand, min_l2_release);
    if (it->second.l1.front().group == 2 && pair_full && have_pair_release)
      cand = std::max(cand, min_pair_release);
    if (!next || cand < next) next = cand;
  }
  if (next) {
    tcgen_schedule(s, sm, next);
  } else if (smst.next_drain_event && smst.next_drain_event <= now) {
    smst.next_drain_event = 0;
  }
}

void BlackwellModule::umma_issue(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema, std::uint64_t finish) {
  const bool pair_follower = sema.field[1] == 2 &&
      !s.job().ctas[w.cta].is_pair_leader;
  if (pair_follower) {
    // batch-2 simplification: leader issues on behalf; the follower
    // op completes immediately and only counts telemetry
    umma_done_[w.warp_index].push_back(s.now());
    ++tele_[kUmmaPairFollower];
    return;
  }
  // beat and operand-read rate come off the same resolve (the Fields
  // pointer dies with the next one): read both before touching it
  const auto* bf = s.template_timing_fields(
      inst.template_index, kTimingTensorPipeBeat, s.engine_facts());
  double beat = 0.0, rate = 0.0;
  if (bf && MechanismRuntime::field(*bf, TR::ENABLED, 1.0) != 0.0) {
    beat = MechanismRuntime::field(*bf, TR::CYCLES, 0.0);
    rate = MechanismRuntime::field(
        *bf, TR::OPERAND_READ_BYTES_PER_CYCLE, 0.0);
  }
  const std::uint64_t beat_cycles = static_cast<std::uint64_t>(beat);
  const std::uint64_t start = s.tensor_mma_start(
      w.sm, s.now(), beat_cycles,
      umma_operand_read(s, inst, sema,
                        static_cast<double>(beat_cycles), rate));
  umma_done_[w.warp_index].push_back(
      start + beat_cycles + kind_cycles(s, inst, kTimingTensorResultLatency));
  ++tele_[kUmmaIssues];
}

// cycles the MMA holds the operand path shared with tcgen05.cp:
// its shared-memory operand bytes at the leaf's read rate, capped by
// the beat.  rate <= 0 (field absent) -> the whole beat (old rule).
double BlackwellModule::umma_operand_read(
    Simulator& s, const InstructionInstance& inst,
    const InstanceSemantics& sema, double beat, double rate) {
  if (rate <= 0.0) return beat;
  static const double kBits[] = {0.0, 16.0, 32.0, 8.0, 8.0, 4.0, 4.0};
  const std::uint64_t kind = sema.field[0];
  if (kind == 0 || kind >= sizeof(kBits) / sizeof(kBits[0]) ||
      kBits[kind] == 0.0)
    throw EngineError("unsupported:umma_kind (umma_issue kind " +
                      std::to_string(kind) + ")");
  auto& tk = umma_tensor_k_[inst.template_index];
  if (!tk) {
    tk = kNone64;
    if (const auto ax = s.rt().axis_id("tensor_k"))
      for (const auto& [k, v] :
           s.template_capture_facts(inst.template_index))
        if (k == *ax) { tk = v; break; }
  }
  if (tk == kNone64)
    throw EngineError("missing_fact:axis:tensor_k (umma operand read, "
                      "template " +
                      std::to_string(inst.template_index) + ")");
  const double cg = sema.field[1] == 2 ? 2.0 : 1.0;
  const double m = static_cast<double>(sema.field[3] >> 32);
  const double n =
      static_cast<double>(sema.field[3] & 0xFFFFFFFFull);
  // a_source 1 = shared memory, 2 = tensor memory (convert_rules
  // umma_a_src); only the smem A operand crosses this path, B always
  // does
  const double a = sema.field[2] == 1 ? m : 0.0;
  const double bytes = (a + n) / cg * static_cast<double>(tk) *
                       kBits[kind] / 8.0;
  return std::min(beat, bytes / rate);
}

void BlackwellModule::umma_commit_at(
    Simulator& s, const TcgenEntry& e, std::uint64_t now) {
  // t = max(this warp's in-flight UMMA completions) + kind-51
  // (+ kind-59 pair skew when cta_group 2)
  std::uint64_t base = s.tensor_pipe_start(s.warp(e.warp).sm, now, 0);
  for (const auto c : umma_done_[e.warp])
    base = std::max(base, c);
  std::uint64_t t = base + e.commit_lat;
  if (e.group == 2) t += e.pair_lat;
  s.enqueue_arch(t, e.warp,
                 (std::uint64_t(kArrive1) << 56) |
                     ((e.mask & 0xFFFFFFull) << 32) |
                     (e.object & 0xFFFFFFFFull));
  ++tele_[kUtcbarArrives];
}

void BlackwellModule::umma_commit(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) {
  TcgenEntry e;
  e.kind = kTcgenCommit;
  e.warp = w.warp_index;
  e.object = sema.field[0];
  e.group = sema.field[1];
  e.mask = sema.field[2];
  e.commit_lat = kind_cycles(s, inst, 51);
  e.pair_lat = kind_cycles(s, inst, 59);
  umma_commit_at(s, e, s.now());
}

}  // namespace cyclescope
