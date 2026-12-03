// wgmma: collective launch rendezvous, shared per-SM tensor pipe
// (tensor.pipe / tensor.completion), group FIFO (AsyncGroups kWgmma
// lane), register-file issue steal, accumulator handoff consumer.

#include "arch/hopper/module.hpp"

#include "core/semantics_kinds.hpp"
#include "core/simulator.hpp"
#include "core/generated/parameter_schema.hpp"

namespace TR = cyclescope::core::parameter_fields::TIMING_ROW;
namespace IT =
    cyclescope::core::parameter_fields::INSTRUCTION_TEMPLATE;

namespace cyclescope {

namespace {
constexpr std::uint32_t kKindSteal = 44;
constexpr std::uint32_t kKindHandoffConsumer = 13;
}

std::uint32_t HopperModule::warpgroup_id(const Simulator& s,
                                         const WarpState& w) const {
  return s.job().warps[w.warp_index].warp_in_cta / 4;
}

// the warpgroup's first warp: the warp with warp_in_cta % 4 == 0
// while it is a live member with wgmma ops left; otherwise the
// lowest live warp index of the warpgroup (degenerate launches,
// fixtures with fewer than four warps) — never absent while any
// member can still issue an op
std::uint32_t HopperModule::first_warp_of(const Simulator& s,
                                          std::uint32_t cta,
                                          std::uint32_t wg) const {
  // the role is stable per warpgroup: the warp_in_cta % 4 == 0 warp
  // while it is alive and carries wgmma ops at all, independent of
  // how many it has already issued — otherwise the launchership
  // would shift to the next warp the moment the first warp issued
  // its last op and every member would relaunch every op.  Only a
  // done or absent first warp (degenerate launches, fixtures with
  // fewer than four warps) falls back to the lowest live warp index
  std::uint32_t fallback = ~0u;
  for (const auto wi : s.warps_of_cta(cta)) {
    const auto& m = s.warp(wi);
    if (s.job().warps[wi].warp_in_cta / 4 != wg || m.done) continue;
    if (wi < wg_total_.size() && wg_total_[wi] == 0) continue;
    if (s.job().warps[wi].warp_in_cta % 4 == 0) return wi;
    if (fallback == ~0u || wi < fallback) fallback = wi;
  }
  return fallback;
}

// per-warp op bookkeeping shared by the direct issue path (op
// already launched) and the deferred replay at the launch of an op
// the warp issued early: async-groups issue/commit on the warp's
// lane plus the accumulator window for the handoff consumer
void HopperModule::wgmma_bookkeep(
    Simulator& s, std::uint32_t warp_index, std::uint64_t complete,
    std::uint32_t flags, std::uint64_t acc_f1, std::uint64_t acc_f2,
    std::uint32_t template_index, const InstructionInstance& inst) {
  if ((flags & kSemaFlagGroupOpener) && wg_open_[warp_index]) {
    s.async_groups().commit(AsyncGroups::kWgmma, warp_index, s.now());
    wg_open_[warp_index] = false;
  }
  wg_open_[warp_index] = true;
  s.async_groups().issue(AsyncGroups::kWgmma, warp_index, complete, 0);
  if (flags & kSemaFlagGroupCommit) {
    s.async_groups().commit(AsyncGroups::kWgmma, warp_index, s.now());
    wg_open_[warp_index] = false;
  }
  const auto& t = s.job().templates[template_index];
  auto& a = acc_[warp_index];
  a.begin = acc_f1 >> 32;
  a.count = acc_f1 & 0xFFFFFFFFull;
  a.packed = acc_f2;
  a.complete = complete;
  a.valid = a.count != 0;
  a.producer_facts = s.template_timing_capture_facts(
      template_index, kTimingTensorPipeBeat);
  a.producer_is_qgmma =
      std::strncmp(s.job().strings.c_str() + t.operation_class,
                   "QGMMA", 5) == 0;
  (void)inst;
}

// the collective launch of one wgmma op (wgmma_timing v4): the op
// takes the SM's shared tensor pipe in launch order, its MIO queue
// entry releases at max(pipe start + first release, previous release
// + minimum interval), the warpgroup's group bookkeeping folds once
// per op, and every warp that already issued the op gets its
// deferred bookkeeping replayed.  Every launch wakes all warps of
// the warpgroup parked on a meeting point, a deferred DEPBAR or the
// commit-group limit.
void HopperModule::wgmma_launch(
    Simulator& s, const InstructionInstance& inst, std::uint32_t sm,
    std::uint64_t key, std::uint64_t wg_key, std::uint64_t mio_depth,
    double mio_first_ss, double mio_first_rs,
    double mio_min_interval, bool mq_block) {
  auto& r = rendezvous_[key];
  const auto& sema = s.job().semantics[inst.semantics];
  const std::uint32_t cta = static_cast<std::uint32_t>(wg_key >> 4);
  const std::uint32_t wg = wg_key & 0xF;
  r.launched = true;
  r.launch = s.now();
  r.op_start = s.now();
  std::uint64_t beat = 0;
  if (const auto* f = s.template_timing_fields(
          inst.template_index, kTimingTensorPipeBeat,
          s.engine_facts())) {
    if (MechanismRuntime::field(*f, TR::ENABLED, 1.0) != 0.0)
      beat = static_cast<std::uint64_t>(
          MechanismRuntime::field(*f, TR::CYCLES, 0.0));
  }
  if (beat != 0) {
    r.beat = beat;
    r.op_start = s.tensor_pipe_start(sm, r.launch,
                                     r.beat);
    tele_[kOccupancyStalls] += r.op_start - r.launch;
  }
  r.latency = r.beat;
  if (const auto* f = s.template_timing_fields(
          inst.template_index, kTimingTensorResultLatency,
          s.engine_facts())) {
    if (MechanismRuntime::field(*f, TR::ENABLED, 1.0) != 0.0)
      r.latency += static_cast<std::uint64_t>(
          MechanismRuntime::field(*f, TR::CYCLES, 0.0));
  }
  if (r.latency == 0)
    r.latency = static_cast<std::uint64_t>(MechanismRuntime::field(
        s.template_service_fields(
            s.job().templates[inst.template_index]),
        IT::COMPLETION_LATENCY_CYCLES, 4.0));
  // expected members at launch: live warps of the warpgroup that
  // will ever issue this op — every warp with more wgmma ops than
  // this op's sequence, done or not done.  Counting only warps with
  // ops still ahead would miss the members that issued this very op
  // as their last one and erase the entry before the first warp's
  // own issue
  const std::uint32_t this_seq = static_cast<std::uint32_t>(key);
  std::uint32_t expected = 0;
  for (const auto wi : s.warps_of_cta(cta)) {
    const auto& m = s.warp(wi);
    if (!m.done && s.job().warps[wi].warp_in_cta / 4 == wg &&
        wi < wg_total_.size() && wg_total_[wi] > this_seq)
      ++expected;
  }
  r.expected = expected;
  // commit-group bookkeeping once per collective op (the same
  // boundaries the per-warp replay commits: GROUP_OPENER closes the
  // still-open group, GROUP_COMMIT closes this one)
  auto& q = wgq_[wg_key];
  const std::uint32_t seq = static_cast<std::uint32_t>(key);
  const std::uint64_t end = r.op_start + r.beat;
  const std::uint64_t comp_end = r.op_start + r.latency;
  if ((r.flags & kSemaFlagGroupOpener) && q.group_open) {
    q.group_end.push_back({q.open_group_end, seq});
    q.group_open = false;
    q.open_group_end = 0;
  }
  q.group_open = true;
  q.open_group_end = std::max(q.open_group_end, comp_end);
  q.op_end.push_back(end);
  if (r.flags & kSemaFlagGroupCommit) {
    q.group_end.push_back({q.open_group_end, seq});
    q.group_open = false;
    q.open_group_end = 0;
  }
  if (mq_block && !q.registered) {
    q.registered = true;
    for (std::uint32_t i = 0; i < r.count; ++i) {
      const auto& mw = s.warp(r.members[i]);
      auto& keys = mq_keys_[(std::uint64_t(mw.sm) << 3) | mw.smsp];
      if (std::find(keys.begin(), keys.end(), wg_key) == keys.end())
        keys.push_back(wg_key);
    }
  }
  // MIO queue entry (R1)
  double active_from = static_cast<double>(r.op_start);
  if (mio_depth > 0) {
    const bool rs = sema.field[5] == 2;
    const double first_rel = rs ? mio_first_rs : mio_first_ss;
    double& last = sm_mio_last_rel_[sm];
    const double rel =
        std::max(static_cast<double>(r.op_start) + first_rel,
                 last + mio_min_interval);
    last = rel;
    active_from = rel;
    sm_mio_q_[sm].push_back(rel);
    // pop the first warp of this warpgroup from the turn list
    auto& waiters = sm_mio_waiters_[sm];
    for (auto it = waiters.begin(); it != waiters.end(); ++it)
      if (it->wg_key == wg_key) {
        waiters.erase(it);
        break;
      }
  }
  // S2: the op counts as in flight for the issue floors from the
  // release of its queue entry until its completion (SM-wide for
  // sm_steal_window_ and per-WG for wgq_.steal_window)
  {
    auto& sw = wgq_[wg_key].steal_window;
    const double now_d2 = static_cast<double>(s.now());
    while (!sw.empty() &&
           static_cast<double>(sw.front().second) <= now_d2)
      sw.pop_front();
    sw.push_back({active_from, r.op_start + r.latency});
  }
  std::uint64_t s_floor = 0, s_reuse_floor = 0;
  bool s_rs = false, s_coresident = false;
  if (const auto* f = s.template_timing_fields(
          inst.template_index, kKindSteal, s.engine_facts())) {
    if (MechanismRuntime::field(*f, TR::ENABLED, 0.0) != 0.0) {
      s_floor = static_cast<std::uint64_t>(
          MechanismRuntime::field(*f, TR::CYCLES, 0.0));
      s_reuse_floor = static_cast<std::uint64_t>(
          MechanismRuntime::field(*f, TR::REUSE_FLAG_FLOOR_CYCLES, 0.0));
      s_coresident =
          MechanismRuntime::field(*f, TR::CORESIDENT_DEPENDENT_HALF_CYCLES,
                                  0.0) != 0.0;
      if (MechanismRuntime::field(*f, TR::RS_EXTRA_HALF_CYCLES, 0.0) != 0.0) {
        if (const auto sid = s.rt().axis_id("source_mode")) {
          const EngineFacts cf = s.template_timing_capture_facts(
              inst.template_index, kKindSteal);
          for (const auto& kv : cf)
            if (kv.first == *sid &&
                std::strcmp(s.job().strings.c_str() + kv.second, "rs") == 0)
              s_rs = true;
        }
      }
    }
  }
  if (s_floor > 0 && sm < sm_steal_window_.size()) {
    auto& smw = sm_steal_window_[sm];
    const double now_d2 = static_cast<double>(s.now());
    while (!smw.empty() && static_cast<double>(smw.front().complete) <= now_d2)
      smw.pop_front();
    smw.push_back(SmStealWindow{
        active_from, r.op_start + r.latency, s_floor, s_reuse_floor, s_rs});
  }
  // in-flight table once per op (co-resident dependent penalty)
  if (sm < sm_inflight_.size()) {
    const std::uint64_t complete = r.op_start + r.latency;
    auto& v = sm_inflight_[sm];
    v.erase(std::remove_if(v.begin(), v.end(),
                           [&](const Inflight& e) {
                             return e.complete <= s.now();
                           }),
            v.end());
    bool coresident = s_coresident;
    for (std::uint32_t i = 0; i < r.count; ++i) {
      const auto wi = r.members[i];
      if (wi < steal_coresident_.size() && steal_coresident_[wi])
        coresident = true;
    }
    v.push_back(Inflight{r.launch, complete, coresident});
  }
  // deferred bookkeeping of the warps that already issued this op,
  // in member order (op order is the launch order)
  const std::uint64_t complete = r.op_start + r.latency;
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    if (!r.pre_issued[slot]) continue;
    r.pre_issued[slot] = false;
    for (std::uint32_t i = 0; i < r.count; ++i) {
      const auto wi = r.members[i];
      if (s.job().warps[wi].warp_in_cta % 4 != slot) continue;
      wgmma_bookkeep(s, wi, complete, r.pre_flags[slot],
                     r.pre_acc1[slot], r.pre_acc2[slot],
                     r.pre_template[slot], inst);
      if (wi < deferred_ops_.size() && deferred_ops_[wi] > 0)
        --deferred_ops_[wi];
      if (wi < unlaunched_groups_.size())
        unlaunched_groups_[wi] -=
            std::min(unlaunched_groups_[wi], r.pre_closes[slot]);
      ++r.issued;
    }
  }
  // drop the rendezvous once every expected member's bookkeeping is
  // done (members still behind count at their own issue)
  if (r.issued >= r.expected) {
    rendezvous_.erase(key);
  }
  q.held_launch = false;
  ++tele_[kWgmmaLaunches];
  // wake every warp of the warpgroup: parked on the meeting point,
  // on a deferred DEPBAR or on the commit-group limit
  for (const auto wi : s.warps_of_cta(cta)) {
    if (s.job().warps[wi].warp_in_cta / 4 != wg) continue;
    s.mark_warp_same_cycle_eval(s.warp(wi));
  }
  // never let a blocked MIO waiter sleep past its turn
  if (mio_depth > 0) {
    auto& mq = sm_mio_q_[sm];
    auto& waiters = sm_mio_waiters_[sm];
    const double now_d = static_cast<double>(s.now());
    while (!mq.empty() && mq.front() <= now_d) mq.pop_front();
    while (!waiters.empty()) {
      const auto it = rendezvous_.find(waiters.front().rkey);
      if (it == rendezvous_.end() || it->second.launched)
        waiters.pop_front();
      else
        break;
    }
    if (!waiters.empty() && mq.size() < mio_depth) {
      if (auto it = rendezvous_.find(waiters.front().rkey);
          it != rendezvous_.end() && !it->second.launched) {
        const auto& fr = it->second;
        for (std::uint32_t i = 0; i < fr.count; ++i)
          s.mark_warp_same_cycle_eval(s.warp(fr.members[i]));
      }
    }
  }
}

bool HopperModule::wgmma_ready(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) {
  const std::uint32_t wg = warpgroup_id(s, w);
  const std::uint64_t key =
      ((static_cast<std::uint64_t>(w.cta) << 4 | wg) << 32) |
      wg_seq_[w.warp_index];
  auto& r = rendezvous_[key];
  const std::uint64_t wg_key = (std::uint64_t(w.cta) << 4) | wg;
  // cache the per-op semantics for deferred bookkeeping (identical
  // template across the members)
  if (r.count == 0 && !r.launched) {
    r.flags = sema.flags;
    r.template_index = inst.template_index;
    r.acc_f1 = sema.field[1];
    r.acc_f2 = sema.field[2];
  }
  // register this warp's arrival once
  bool seen = false;
  for (std::uint32_t i = 0; i < r.count; ++i)
    if (r.members[i] == w.warp_index) seen = true;
  if (!seen && r.count < 4) r.members[r.count++] = w.warp_index;
  // meeting point (R3): the warp's first op, the first op after the
  // warp's WARPGROUP.ARRIVE — a bare group opener is not one
  const bool my_meeting =
      wg_seq_[w.warp_index] == 0 ||
      (w.warp_index < arrive_meet_.size() &&
       arrive_meet_[w.warp_index]);
  if (my_meeting) r.meeting = true;
  const bool meeting = r.meeting;
  // an arrival at a meeting point can release a parked member in
  // both directions: the first warp waiting for all arrivals and
  // warps 2-4 waiting for the first warp's arrival
  if (meeting && !seen)
    for (const auto wi : s.warps_of_cta(w.cta))
      if (s.job().warps[wi].warp_in_cta / 4 == wg && wi != w.warp_index)
        s.mark_warp_same_cycle_eval(s.warp(wi));
  const std::uint32_t fw = first_warp_of(s, w.cta, wg);
  const bool is_first = (fw == w.warp_index);
  // kind-44 admission fields (wgmma_overlap.h100.v6 / wgmma_timing
  // v4): absent or 0 keeps the queue/limit inactive
  std::uint64_t group_limit = 0;
  std::uint64_t mq_hold_above = 0;
  bool mq_block = false;
  std::uint64_t mio_depth = 0;
  double mio_first_ss = 0.0, mio_first_rs = 0.0, mio_min_interval = 0.0;
  if (const auto* f44 = s.template_timing_fields(
          inst.template_index, kKindSteal, s.engine_facts())) {
    group_limit = static_cast<std::uint64_t>(MechanismRuntime::field(
        *f44, TR::PENDING_COMMIT_GROUPS_LIMIT, 0.0));
    mq_block = MechanismRuntime::field(
        *f44, TR::LAUNCH_HOLD_BLOCKS_MEMORY_QUEUE, 0.0) != 0.0;
    mq_hold_above = static_cast<std::uint64_t>(MechanismRuntime::field(
        *f44, TR::MEMORY_QUEUE_HOLD_ABOVE_PENDING_OPS, 0.0));
    mio_depth = static_cast<std::uint64_t>(MechanismRuntime::field(
        *f44, TR::MIO_QUEUE_DEPTH, 0.0));
    mio_first_ss = MechanismRuntime::field(
        *f44, TR::MIO_QUEUE_FIRST_RELEASE_SS_CYCLES, 0.0);
    mio_first_rs = MechanismRuntime::field(
        *f44, TR::MIO_QUEUE_FIRST_RELEASE_RS_CYCLES, 0.0);
    mio_min_interval = MechanismRuntime::field(
        *f44, TR::MIO_QUEUE_MIN_RELEASE_INTERVAL_CYCLES, 0.0);
  }
  auto& q = wgq_[wg_key];
  if (mq_block && mq_hold_above > q.mq_hold_above)
    q.mq_hold_above = mq_hold_above;
  while (!q.group_end.empty() && q.group_end.front().first <= s.now())
    q.group_end.pop_front();

  if (!is_first) {
    // warps 2-4 (R2/R3): at a meeting point wait until the first
    // warp has ARRIVED at the op; elsewhere no queue wait and no wait
    // for the launch — only the commit-group limit holds them (R4):
    // launched closed groups plus the closed groups this warp has
    // issued that the first warp has not launched yet
    if (meeting && fw != ~0u && fw != w.warp_index) {
      bool fw_arrived = r.launched;
      for (std::uint32_t i = 0; i < r.count; ++i)
        if (r.members[i] == fw) fw_arrived = true;
      if (!fw_arrived) {
        // parked until the first warp's arrival at this op; the
        // arrival itself wakes the members (no same-cycle re-mark
        // here: a parked warp that re-marks on every evaluation
        // re-steps its SMSP mates, which re-mark in turn and freeze
        // the cycle)
        w.last_wait = WaitBucket::kCollective;
        w.retry_at = 0;  // woken when the first warp arrives
        stall_detail_ = "wgmma_rendezvous";
        return false;
      }
    }
    if (group_limit) {
      const std::uint64_t unl = w.warp_index < unlaunched_groups_.size()
                                    ? unlaunched_groups_[w.warp_index]
                                    : 0;
      const std::uint32_t my_seq = wg_seq_[w.warp_index];
      std::uint64_t pend = 0;
      std::uint64_t front = 0;
      for (const auto& ge : q.group_end)
        if (ge.second < my_seq) {
          ++pend;
          if (!front) front = ge.first;
        }
      if (pend + unl >= group_limit) {
        w.last_wait = WaitBucket::kResource;
        if (front)
          w.retry_at = front;
        else
          w.retry_at = 0;  // parked until the warpgroup's next launch
        ++tele_[kWgmmaPendingHolds];
        stall_detail_ = "wgmma_launch_admission";
        return false;
      }
    }
    return true;
  }

  // first warp (R2): (a) meeting point, (b) queue entry, (c) the
  // commit-group limit, then the launch.  An already-launched op is
  // done — the fallback first-warp of a degenerate warpgroup must
  // not relaunch it
  if (r.launched) return true;
  if (meeting) {
    std::uint32_t expected = 0;
    for (const auto wi : s.warps_of_cta(w.cta)) {
      const auto& m = s.warp(wi);
      if (!m.done && s.job().warps[wi].warp_in_cta / 4 == wg &&
          (wi >= wg_total_.size() || wg_seq_[wi] < wg_total_[wi]))
        ++expected;
    }
    if (r.count < expected) {
      w.last_wait = WaitBucket::kCollective;
      w.retry_at = 0;  // woken when another member arrives
      stall_detail_ = "wgmma_rendezvous";
      return false;
    }
  }
  // (b) per-SM MIO command queue (R1): occupancy = entries with
  // release still ahead; the first warp is admitted when occupancy
  // is below depth, in FIFO turn order among the waiting first
  // warps of the SM's warpgroups
  if (mio_depth > 0) {
    const double now_d = static_cast<double>(s.now());
    auto& mq = sm_mio_q_[w.sm];
    auto& waiters = sm_mio_waiters_[w.sm];
    while (!mq.empty() && mq.front() <= now_d) mq.pop_front();
    while (!waiters.empty()) {
      const auto it = rendezvous_.find(waiters.front().rkey);
      if (it == rendezvous_.end() || it->second.launched)
        waiters.pop_front();
      else
        break;
    }
    bool enqueued = false;
    for (const auto& mw : waiters)
      if (mw.wg_key == wg_key) enqueued = true;
    const bool full = mq.size() >= mio_depth;
    const bool my_turn =
        waiters.empty() || waiters.front().wg_key == wg_key;
    if (full || !my_turn) {
      if (!enqueued) waiters.push_back({wg_key, key});
      std::uint64_t retry;
      if (full)
        retry = static_cast<std::uint64_t>(std::ceil(mq.front()));
      else
        retry = s.now() + 1;
      if (retry <= s.now()) retry = s.now() + 1;
      // the front waiter re-evaluates at now + 1 on its own retry;
      // it must not be same-cycle re-marked from here — the mark
      // re-steps its SMSP on every evaluation of this warp and the
      // cascading re-marks never let the cycle end
      w.last_wait = WaitBucket::kResource;
      w.retry_at = retry;
      ++tele_[kWgmmaMioHolds];
      stall_detail_ = "wgmma_mio_queue";
      return false;
    }
    // admitted past the queue: leave the turn list — a later hold by
    // the commit-group limit must not keep the front place
    if (!waiters.empty() && waiters.front().wg_key == wg_key)
      waiters.pop_front();
  }
  // (c) commit-group admission (Q'): the launch waits while
  // group_limit CLOSED commit groups of this warpgroup are pending
  if (group_limit && q.group_end.size() >= group_limit) {
    w.last_wait = WaitBucket::kResource;
    w.retry_at = q.group_end.front().first;
    q.held_launch = true;
    ++tele_[kWgmmaPendingHolds];
    stall_detail_ = "wgmma_launch_admission";
    return false;
  }
  wgmma_launch(s, inst, w.sm, key, wg_key, mio_depth, mio_first_ss,
               mio_first_rs, mio_min_interval, mq_block);
  return true;
}

// register_file_issue_steal leaf configuration is warp-local and
// independent of the launch bookkeeping
void HopperModule::configure_steal(Simulator& s, WarpState& w,
                                   const InstructionInstance& inst) {
  const auto* f = s.template_timing_fields(inst.template_index,
                                           kKindSteal, s.engine_facts());
  if (!f) return;
  if (MechanismRuntime::field(*f, TR::ENABLED, 0.0) == 0.0 ||
      w.warp_index >= steal_cycles_.size())
    return;
  steal_cycles_[w.warp_index] = static_cast<std::uint64_t>(
      MechanismRuntime::field(*f, TR::CYCLES, 0.0));
  steal_reuse_floor_[w.warp_index] = static_cast<std::uint64_t>(
      MechanismRuntime::field(*f, TR::REUSE_FLAG_FLOOR_CYCLES, 0.0));
  steal_coresident_[w.warp_index] =
      MechanismRuntime::field(*f, TR::CORESIDENT_DEPENDENT_HALF_CYCLES,
                              0.0) != 0.0;
  bool rs = false;
  if (MechanismRuntime::field(*f, TR::RS_EXTRA_HALF_CYCLES, 0.0) != 0.0) {
    if (const auto sid = s.rt().axis_id("source_mode")) {
      const EngineFacts cf = s.template_timing_capture_facts(
          inst.template_index, kKindSteal);
      for (const auto& kv : cf)
        if (kv.first == *sid &&
            std::strcmp(s.job().strings.c_str() + kv.second, "rs") == 0)
          rs = true;
    }
  }
  steal_rs_[w.warp_index] = rs;
}

void HopperModule::wgmma_issue(
    Simulator& s, WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) {
  const std::uint64_t key =
      ((static_cast<std::uint64_t>(w.cta) << 4 | warpgroup_id(s, w))
       << 32) | wg_seq_[w.warp_index];
  // the warp's meeting-point flag clears at its wgmma issue (R3)
  if (w.warp_index < arrive_meet_.size()) arrive_meet_[w.warp_index] = false;
  auto it = rendezvous_.find(key);
  const bool launched = it != rendezvous_.end() && it->second.launched;
  if (!launched) {
    // a warp ahead of the launch (R4): the per-op bookkeeping is
    // deferred to the launch — count the groups this issue logically
    // closes for the commit-group limit and park the completion
    std::uint32_t closes = 0;
    if ((sema.flags & kSemaFlagGroupOpener) && wg_open_[w.warp_index]) {
      ++closes;
      wg_open_[w.warp_index] = false;
    }
    wg_open_[w.warp_index] = true;
    if (sema.flags & kSemaFlagGroupCommit) {
      ++closes;
      wg_open_[w.warp_index] = false;
    }
    if (it != rendezvous_.end()) {
      auto& r = it->second;
      const std::uint32_t slot =
          s.job().warps[w.warp_index].warp_in_cta % 4;
      r.pre_issued[slot] = true;
      r.pre_closes[slot] = closes;
      r.pre_flags[slot] = sema.flags;
      r.pre_template[slot] = inst.template_index;
      r.pre_acc1[slot] = sema.field[1];
      r.pre_acc2[slot] = sema.field[2];
    }
    if (w.warp_index < deferred_ops_.size())
      ++deferred_ops_[w.warp_index];
    if (w.warp_index < unlaunched_groups_.size())
      unlaunched_groups_[w.warp_index] += closes;
    ++wg_seq_[w.warp_index];
    // register_file_issue_steal leaf configuration is warp-local and
    // independent of the launch bookkeeping
    configure_steal(s, w, inst);
    return;
  }
  auto& r = it->second;
  // op completion = pipe start + the op latency computed once at
  // launch (beat + tensor.completion)
  std::uint64_t latency = r.latency;
  if (latency == 0) {
    latency = r.beat;
    if (const auto* f = s.template_timing_fields(
            inst.template_index, kTimingTensorResultLatency,
            s.engine_facts())) {
      if (MechanismRuntime::field(*f, TR::ENABLED, 1.0) != 0.0)
        latency += static_cast<std::uint64_t>(
            MechanismRuntime::field(*f, TR::CYCLES, 0.0));
    }
    if (latency == 0)
      latency = static_cast<std::uint64_t>(MechanismRuntime::field(
          s.template_service_fields(
              s.job().templates[inst.template_index]),
          IT::COMPLETION_LATENCY_CYCLES, 4.0));
  }
  const std::uint64_t complete = r.op_start + latency;
  configure_steal(s, w, inst);
  wgmma_bookkeep(s, w.warp_index, complete, sema.flags, sema.field[1],
                 sema.field[2], inst.template_index, inst);
  ++wg_seq_[w.warp_index];
  ++r.issued;
  if (r.launched && r.expected && r.issued >= r.expected) {
    rendezvous_.erase(key);
  }
}

bool HopperModule::warpgroup_wait_ready(
    Simulator& s, WarpState& w, const InstanceSemantics& sema) {
  // R4: the wait does not return while an op this warp has issued is
  // not yet launched; parked until the warpgroup's next launch wakes
  // it, then judged on the launched completions as today
  if (w.warp_index < deferred_ops_.size() &&
      deferred_ops_[w.warp_index] > 0) {
    w.last_wait = WaitBucket::kCollective;
    w.retry_at = 0;
    tele_[kWarpgroupWaitCycles] += 1;
    stall_detail_ = "warpgroup_wait";
    return false;
  }
  std::uint64_t earliest = 0;
  if (s.async_groups().wait_ready(AsyncGroups::kWgmma, w.warp_index,
                                  sema.field[1], s.now(), &earliest))
    return true;
  w.last_wait = WaitBucket::kCollective;
  if (earliest > s.now()) w.retry_at = earliest;
  tele_[kWarpgroupWaitCycles] += 1;
  stall_detail_ = "warpgroup_wait";
  return false;
}

bool HopperModule::handoff_ready(
    Simulator& s, WarpState& w, const InstructionInstance& inst) {
  // accumulator_handoff.consumer (kind 13): an inst reading the last
  // wgmma's accumulator window waits until complete + leaf cycles
  if (w.warp_index >= acc_.size() || !acc_[w.warp_index].valid)
    return true;
  const auto& a = acc_[w.warp_index];
  const auto& t = s.job().templates[inst.template_index];
  bool touches = false;
  for (std::uint32_t i = 0; i < t.source_count; ++i) {
    const std::uint64_t reg =
        s.job().register_refs[t.source_begin + i].reg
            & 0x00FFFFFFu;
    if (reg >= a.begin && reg < a.begin + a.count) {
      touches = true;
      break;
    }
  }
  if (!touches) return true;
  // consumer facts: engine axes (group_depth = this warp's wgmma groups
  // still in flight), the producer shape, then the producer's other
  // capture facts; all precede the FFMA's own FACT values
  EngineFacts ef;
  const auto ax = [&](const char* n, std::uint64_t v) {
    if (auto id = s.rt().axis_id(n)) ef.emplace_back(*id, v);
  };
  ax("group_depth", s.async_groups().pending_groups(
                        AsyncGroups::kWgmma, w.warp_index, s.now()));
  ax("tensor_m", a.packed >> 32);
  ax("tensor_n", (a.packed >> 16) & 0xFFFF);
  ax("tensor_k", a.packed & 0xFFFF);
  for (const auto& kv : a.producer_facts) {
    bool have = false;
    for (const auto& e : ef) if (e.first == kv.first) { have = true; break; }
    if (!have) ef.push_back(kv);
  }
  // P5 fp8_fmnmx_handoff.consumer (kind 29, issue event): bound to
  // QGMMA producer x FMNMX consumer in the predecessor engine (the
  // leaf's origin data is QGMMA n136) — HGMMA producers and
  // non-FMNMX consumers do not pay it.  Before 2026-11-05 it was added
  // unguarded to every first consumer that carried a kind-13 row
  // (i.e. every FFMA reading any wgmma accumulator).
  const bool consumer_fmnmx =
      std::strncmp(s.job().strings.c_str() + t.operation_class,
                   "FMNMX", 5) == 0;
  const std::uint64_t fp8_extra =
      (a.producer_is_qgmma && consumer_fmnmx)
          ? static_cast<std::uint64_t>(s.program_cycles_by_name(
                "hopper.wgmma.fp8_fmnmx_handoff.consumer", ef))
          : 0;
  // kind-13 accumulator_handoff.consumer row (FFMA consumers)
  const auto* f = s.template_timing_fields(
      inst.template_index, kKindHandoffConsumer, ef);
  if (!f && fp8_extra == 0) return true;
  std::uint64_t ready = a.complete + fp8_extra;
  if (f)
    ready += static_cast<std::uint64_t>(
        MechanismRuntime::field(*f, TR::CYCLES, 0.0));
  if (s.now() < ready) {
    w.last_wait = WaitBucket::kSemantic;
    w.retry_at = ready;
    ++tele_[kHandoffWaits];
    stall_detail_ = "accumulator_handoff";
    return false;
  }
  acc_[w.warp_index].valid = false;  // consumed once per wgmma
  return true;
}

bool HopperModule::arch_semantic_blocked(
    Simulator& s, const WarpState& w, const InstructionInstance& inst,
    const InstanceSemantics& sema) const {
  if (sema.kind == kSemaWarpgroupWait) {
    if (w.warp_index < deferred_ops_.size() &&
        deferred_ops_[w.warp_index] > 0)
      return true;
    return s.async_groups().earliest_ready(
               AsyncGroups::kWgmma, w.warp_index, sema.field[1]) > s.now();
  }
  if (sema.kind == kSemaWgmma) {
    const std::uint32_t wg = warpgroup_id(s, w);
    const auto seq_it = wg_seq_.find(w.warp_index);
    const std::uint32_t seq = seq_it != wg_seq_.end() ? seq_it->second : 0u;
    const std::uint64_t wg_key = (std::uint64_t(w.cta) << 4) | wg;
    const std::uint64_t key = (wg_key << 32) | seq;
    const auto rit = rendezvous_.find(key);
    if (rit != rendezvous_.end() && rit->second.launched) return false;
    const std::uint32_t fw = first_warp_of(s, w.cta, wg);
    const bool is_first = (fw == w.warp_index);
    const bool my_meeting =
        seq == 0 ||
        (w.warp_index < arrive_meet_.size() && arrive_meet_[w.warp_index]);
    const bool meeting =
        my_meeting || (rit != rendezvous_.end() && rit->second.meeting);
    std::uint64_t group_limit = 0, mio_depth = 0;
    if (const auto* f44 = s.template_timing_fields(
            inst.template_index, kKindSteal, s.engine_facts())) {
      group_limit = static_cast<std::uint64_t>(MechanismRuntime::field(
          *f44, TR::PENDING_COMMIT_GROUPS_LIMIT, 0.0));
      mio_depth = static_cast<std::uint64_t>(MechanismRuntime::field(
          *f44, TR::MIO_QUEUE_DEPTH, 0.0));
    }
    const auto qit = wgq_.find(wg_key);
    if (!is_first) {
      if (meeting && fw != ~0u && fw != w.warp_index) {
        bool fw_arrived = false;
        if (rit != rendezvous_.end()) {
          for (std::uint32_t i = 0; i < rit->second.count; ++i)
            if (rit->second.members[i] == fw) fw_arrived = true;
        }
        if (!fw_arrived) return true;
      }
      if (group_limit) {
        const std::uint64_t unl =
            w.warp_index < unlaunched_groups_.size()
                ? unlaunched_groups_[w.warp_index]
                : 0u;
        std::uint64_t pend = 0;
        if (qit != wgq_.end()) {
          for (const auto& ge : qit->second.group_end)
            if (ge.first > s.now() && ge.second < seq) ++pend;
        }
        if (pend + unl >= group_limit) return true;
      }
      return false;
    }
    if (meeting) {
      std::uint32_t expected = 0;
      for (const auto wi : s.warps_of_cta(w.cta)) {
        const auto& m = s.warp(wi);
        const auto wit = wg_seq_.find(wi);
        const std::uint32_t wseq = wit != wg_seq_.end() ? wit->second : 0u;
        if (!m.done && s.job().warps[wi].warp_in_cta / 4 == wg &&
            (wi >= wg_total_.size() || wseq < wg_total_[wi]))
          ++expected;
      }
      bool seen = false;
      std::uint32_t cur_count = 0;
      if (rit != rendezvous_.end()) {
        cur_count = rit->second.count;
        for (std::uint32_t i = 0; i < rit->second.count; ++i)
          if (rit->second.members[i] == w.warp_index) seen = true;
      }
      const std::uint32_t arrived = cur_count + (seen ? 0u : 1u);
      if (arrived < expected) return true;
    }
    if (mio_depth > 0) {
      const double now_d = static_cast<double>(s.now());
      std::uint64_t active_mq = 0;
      if (const auto mit = sm_mio_q_.find(w.sm); mit != sm_mio_q_.end()) {
        for (const double rel : mit->second)
          if (rel > now_d) ++active_mq;
      }
      if (active_mq >= mio_depth) return true;
      if (const auto wit = sm_mio_waiters_.find(w.sm);
          wit != sm_mio_waiters_.end()) {
        for (const auto& mw : wit->second) {
          const auto it2 = rendezvous_.find(mw.rkey);
          if (it2 == rendezvous_.end() || it2->second.launched) continue;
          if (mw.wg_key != wg_key) return true;
          break;
        }
      }
    }
    if (group_limit && qit != wgq_.end()) {
      std::uint64_t active_g = 0;
      for (const auto& ge : qit->second.group_end)
        if (ge.first > s.now()) ++active_g;
      if (active_g >= group_limit) return true;
    }
    return false;
  }
  if (w.warp_index < acc_.size() && acc_[w.warp_index].valid) {
    const auto& a = acc_[w.warp_index];
    const auto& t = s.job().templates[inst.template_index];
    bool touches = false;
    for (std::uint32_t i = 0; i < t.source_count; ++i) {
      const std::uint64_t reg =
          s.job().register_refs[t.source_begin + i].reg & 0x00FFFFFFu;
      if (reg >= a.begin && reg < a.begin + a.count) {
        touches = true;
        break;
      }
    }
    if (!touches) return false;
    EngineFacts ef;
    const auto ax = [&](const char* n, std::uint64_t v) {
      if (auto id = s.rt().axis_id(n)) ef.emplace_back(*id, v);
    };
    ax("group_depth", s.async_groups().pending_groups(
                          AsyncGroups::kWgmma, w.warp_index, s.now()));
    ax("tensor_m", a.packed >> 32);
    ax("tensor_n", (a.packed >> 16) & 0xFFFF);
    ax("tensor_k", a.packed & 0xFFFF);
    for (const auto& kv : a.producer_facts) {
      bool have = false;
      for (const auto& e : ef) if (e.first == kv.first) { have = true; break; }
      if (!have) ef.push_back(kv);
    }
    const bool consumer_fmnmx =
        std::strncmp(s.job().strings.c_str() + t.operation_class,
                     "FMNMX", 5) == 0;
    const std::uint64_t fp8_extra =
        (a.producer_is_qgmma && consumer_fmnmx)
            ? static_cast<std::uint64_t>(s.program_cycles_by_name(
                  "hopper.wgmma.fp8_fmnmx_handoff.consumer", ef))
            : 0;
    const auto* f = s.template_timing_fields(
        inst.template_index, kKindHandoffConsumer, ef);
    if (!f && fp8_extra == 0) return false;
    std::uint64_t ready = a.complete + fp8_extra;
    if (f)
      ready += static_cast<std::uint64_t>(
          MechanismRuntime::field(*f, TR::CYCLES, 0.0));
    return s.now() < ready;
  }
  return false;
}

std::uint64_t HopperModule::memory_queue_retry(
    std::uint32_t sm, std::uint32_t smsp, std::uint64_t now) const {
  // memory-queue hold (H'): for each warpgroup registered on this
  // SMSP, count its outstanding ops (pipe ends > now); above
  // memory_queue_hold_above_pending_ops the queue waits until the
  // outstanding count reaches the threshold (the end of the
  // (count - threshold)-th earliest outstanding op).  A warpgroup
  // with a launch held by Q' parks the queue until the launch marks
  // the SMSP.
  const auto it = mq_keys_.find((std::uint64_t(sm) << 3) | smsp);
  if (it == mq_keys_.end()) return 0;
  std::uint64_t retry = 0;
  bool parked = false;
  for (const std::uint64_t key : it->second) {
    auto q = wgq_.find(key);
    if (q == wgq_.end()) continue;
    auto& ends = q->second.op_end;
    while (!ends.empty() && ends.front() <= now) ends.pop_front();
    const std::size_t out = ends.size();
    const std::uint64_t above = q->second.mq_hold_above;
    if (above && out > above) {
      const std::uint64_t r = ends[out - above - 1];
      if (!retry || r < retry) retry = r;
    } else if (q->second.held_launch) {
      parked = true;
    }
  }
  return retry ? retry : (parked ? ~0ull : 0ull);
}

}  // namespace cyclescope
