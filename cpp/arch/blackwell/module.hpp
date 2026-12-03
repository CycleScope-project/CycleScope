#pragma once
// BlackwellModule — sm_103a arch semantics (docs/en/design/engine.md):
// UMMA tensor pipe + UTCBAR, TMEM column budget, CLC, STAS.

#include <deque>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arch/architecture_module.hpp"
#include "core/job_format.hpp"

namespace cyclescope {

enum BlackwellTele : std::uint32_t {
  kUmmaIssues = 0, kUmmaPairFollower, kUtcbarArrives, kTmemAllocs,
  kTmemBlocks, kTmemWaitStalls, kClcQueries, kStasStores,
  kBlackwellTeleCount
};

class BlackwellModule : public ArchitectureModule {
 public:
  void on_load(Simulator&) override;
  bool instance_ready(Simulator&, WarpState&,
                      const InstructionInstance&,
                      const InstanceSemantics&) override;
  const char* stall_detail() const override { return stall_detail_; }
  BarrierOverrides on_instance_barriers(
      Simulator&, WarpState&, const InstructionInstance&,
      const InstanceSemantics&, std::uint64_t finish_cycle) override;
  void on_instance_issue(Simulator&, WarpState&,
                         const InstructionInstance&,
                         const InstanceSemantics&,
                         std::uint64_t finish_cycle) override;
  void on_event(Simulator&, const Event&) override;
  void collect_tele(std::vector<TelemetryRow>&) override;

 private:
  // stall ledger: which rule produced the last blocking
  // instance_ready verdict (statistics-only, never read for timing)
  const char* stall_detail_ = nullptr;
  // per-SM UMMA pipe next-free cycle
  // per-warp recorded UMMA op completions (UTCbar baseline)
  std::unordered_map<std::uint32_t, std::vector<std::uint64_t>>
      umma_done_;
  // TMEM: remaining columns per SM + per-CTA holdings + waiters
  std::unordered_map<std::uint32_t, std::uint64_t> tmem_free_;
  std::unordered_map<std::uint32_t, std::uint64_t> tmem_hold_;
  std::vector<std::uint32_t> tmem_waiters_;
  std::uint64_t tmem_budget_ = 512;
  // per-warp in-flight STTM (tmem_store/copy) completions
  std::unordered_map<std::uint32_t, std::uint64_t> sttm_until_;
  // T1: one serial TMEM datapath frontier per SMSP
  std::unordered_map<std::uint64_t, double> tmem_pipe_free_;
  double empty_fence_cycles_ = 0.0;
  double sttm_rbar_lead_ = 0.0;
  // T2: bounded two-level tcgen05 command queue.  The queue is active
  // only when tcgen05_l1_depth_ is nonzero; legacy trees without the
  // schema-31 fields keep the immediate Blackwell path byte-identical.
  enum TcgenKind : std::uint8_t {
    kTcgenUmma = 0, kTcgenCopy = 1, kTcgenCommit = 2
  };
  struct TcgenEntry {
    TcgenKind kind = kTcgenUmma;
    std::uint32_t warp = 0;
    std::uint64_t issue_t = 0;
    std::uint64_t beat = 0;
    double op_read = 0.0;
    std::uint64_t comp_lat = 0;
    double copy_dur = 0.0;
    std::uint64_t commit_lat = 0;
    std::uint64_t pair_lat = 0;
    std::uint64_t object = 0;
    std::uint64_t mask = 0;
    std::uint64_t group = 0;
    bool pair_follower = false;
    bool block_scaled = false;
  };
  struct TcgenWarpQueue {
    std::deque<TcgenEntry> l1;
    double l1_prev_dep = -1.0e18;
  };
  struct TcgenSmState {
    std::vector<std::uint64_t> l2_release;
    std::vector<std::uint64_t> pair_release;
    std::uint64_t pair_events = 0;
    double pair_last_start = 0.0;
    double sm_op_free = 0.0;
    std::set<std::uint32_t> warps;
    std::unordered_set<std::uint32_t> waiters;
    std::uint64_t next_drain_event = 0;
  };
  std::unordered_map<std::uint32_t, TcgenWarpQueue> tcgen_warps_;
  std::unordered_map<std::uint32_t, TcgenSmState> tcgen_sm_;
  std::uint64_t tcgen05_l1_depth_ = 0;
  std::uint64_t tcgen05_l2_depth_ = 0;
  double tcgen05_l1_latency_ = 0.0;
  double tcgen05_l1_drain_mma_ = 0.0;
  double tcgen05_l1_drain_copy_ = 0.0;
  double tcgen05_l1_drain_commit_ = 0.0;
  double tcgen05_mma_l2_release_ratio_ = 0.0;
  double tcgen05_mma_l2_release_cycles_ = 0.0;
  double tcgen05_l1_latency_copy_ = 0.0;
  double tcgen05_l1_drain_mma_pair_ = 0.0;
  double tcgen05_l1_drain_block_scaled_pair_ = 0.0;
  double tcgen05_l1_drain_commit_pair_ = 0.0;
  std::uint64_t tcgen05_pair_queue_depth_ = 0;
  std::uint64_t tcgen05_pair_staging_depth_ = 0;
  double tcgen05_pair_release_mma_cycles_ = 0.0;
  double tcgen05_pair_release_mma_operand_read_ratio_ = 0.0;
  double tcgen05_pair_release_copy_cycles_ = 0.0;
  // template_index -> tensor_k capture fact (kNone64 = known absent;
  // template_capture_facts allocates, so look it up once)
  std::unordered_map<std::uint32_t, std::uint64_t> umma_tensor_k_;
  // template_index -> UTCCP cta_group capture fact, defaulting to 1
  std::unordered_map<std::uint32_t, std::uint64_t> copy_cta_group_;
  // deferred arch events: payload packs object | mask<<32 | op<<56
  enum ArchOp : std::uint8_t {
    kArrive1 = 0, kTx16 = 1, kTxN = 2, kTcgenDrain = 3
  };
  std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint64_t>>
      pending_;  // seq -> (issuer warp, extra bytes/rank)
  std::uint64_t seq_ = 0;
  std::uint64_t tele_[kBlackwellTeleCount] = {};

  void umma_issue(Simulator&, WarpState&, const InstructionInstance&,
                  const InstanceSemantics&, std::uint64_t finish);
  double umma_operand_read(Simulator&, const InstructionInstance&,
                           const InstanceSemantics&, double beat,
                           double rate);
  void umma_commit(Simulator&, WarpState&,
                   const InstructionInstance&,
                   const InstanceSemantics&);
  void umma_commit_at(Simulator&, const TcgenEntry&, std::uint64_t now);
  double tcgen_head_latency(const TcgenEntry&) const;
  double tcgen_head_drain(const TcgenEntry&) const;
  std::uint64_t tcgen_head_departure(const TcgenWarpQueue&) const;
  void tcgen_pair_purge(TcgenSmState&, std::uint64_t now);
  bool tcgen_pair_full(TcgenSmState&, std::uint64_t now);
  bool tcgen_admission_ready(Simulator&, WarpState&);
  void tcgen_enqueue(Simulator&, WarpState&, const InstructionInstance&,
                     const InstanceSemantics&, TcgenKind);
  void tcgen_drain_sm(Simulator&, std::uint32_t sm);
  void tcgen_execute(Simulator&, const TcgenEntry&, std::uint64_t now);
  void tcgen_schedule(Simulator&, std::uint32_t sm, std::uint64_t cycle);
  bool tmem_alloc_ready(Simulator&, WarpState&,
                        const InstanceSemantics&);
  void tmem_dealloc(Simulator&, WarpState&,
                    const InstanceSemantics&);
  void clc_query(Simulator&, WarpState&, const InstructionInstance&,
                 const InstanceSemantics&);
  void stas(Simulator&, WarpState&, const InstructionInstance&,
            const InstanceSemantics&, std::uint64_t finish);
  uint64_t kind_cycles(Simulator&, const InstructionInstance&,
                       uint32_t kind) const;
  double kind_value(Simulator&, const InstructionInstance&,
                    std::uint32_t kind) const;
  void kind_lat_service(Simulator&, const InstructionInstance&,
                        std::uint32_t kind, double& lat,
                        double& service) const;
};

}  // namespace cyclescope
