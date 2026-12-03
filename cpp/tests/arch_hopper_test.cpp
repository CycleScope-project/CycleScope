// arch_hopper_test — HopperModule fixture assertions (docs/en/design/engine.md).

#include <cassert>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>

#include "core/job_reader.hpp"
#include "core/mechanism_runtime.hpp"
#include "core/simulator.hpp"

using namespace cyclescope;

namespace {

struct Run {
  Job job;
  ResultStats stats;
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t>
      issue;
};

Run run(const std::string& path) {
  Run r;
  r.job = cyclescope::read_container_file(path);
  MechanismRuntime::Options ro;
  ro.reference_sm_clock_khz =
      r.job.launch.reference_sm_clock_khz;
  MechanismRuntime rt(r.job, r.job.launch.device, ro);
  Simulator::Options so;
  so.journal = true;
  Simulator sim(r.job, rt, so);
  r.stats = sim.run();
  for (const auto& j : r.stats.journal)
    r.issue[{j.warp, j.instance}] = j.issue_cycle;
  return r;
}

// warp-local instance offset -> issue cycle
std::uint64_t at(const Run& r, std::uint32_t w,
                 std::uint64_t inst_offset) {
  const std::uint64_t gi =
      r.job.warps[w].first_instance + inst_offset;
  auto it = r.issue.find({w, gi});
  if (it == r.issue.end()) {
    std::fprintf(stderr, "missing issue for warp %u inst %llu\n", w,
                 (unsigned long long)gi);
    std::exit(1);
  }
  return it->second;
}

int fail = 0;

#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (!(cond)) {                                        \
      std::fprintf(stderr, "FAIL %s: ", #cond);           \
      std::fprintf(stderr, __VA_ARGS__);                  \
      std::fprintf(stderr, "\n");                         \
      ++fail;                                             \
    }                                                     \
  } while (0)

void expect_engine_error(const std::string& path,
                         const char* prefix) {
  try {
    (void)run(path);
  } catch (const cyclescope::EngineError& e) {
    CHECK(std::string(e.what()).rfind(prefix, 0) == 0,
          "expected EngineError %s, got %s", prefix, e.what());
    return;
  }
  CHECK(false, "expected EngineError %s, run finished", prefix);
}

// run with a stall ledger; cycles summed per reason over all pcs
std::map<std::string, std::uint64_t> ledger_reasons(
    const std::string& job_path, const std::string& tsv) {
  Job job = cyclescope::read_container_file(job_path);
  MechanismRuntime::Options ro;
  ro.reference_sm_clock_khz = job.launch.reference_sm_clock_khz;
  MechanismRuntime rt(job, job.launch.device, ro);
  Simulator::Options so;
  so.stall_ledger = tsv;
  Simulator sim(job, rt, so);
  sim.run();
  std::map<std::string, std::uint64_t> out;
  std::ifstream in(tsv);
  std::string line, kind, op, reason;
  std::uint64_t pc, cycles, events;
  while (std::getline(in, line)) {
    if (line.rfind("residency", 0) != 0) continue;
    std::istringstream ss(line);
    ss >> kind >> std::hex >> pc >> std::dec >> op >> reason >>
        cycles >> events;
    out[reason] += cycles;
  }
  return out;
}

// post-wait fill cycle of each warpgroup (h3 shape: 8 warps,
// wgmma + wait + fill)
std::pair<std::uint64_t, std::uint64_t> wg_fill(const Run& r) {
  std::uint64_t g0w = ~0ull, g1w = ~0ull;
  for (std::uint32_t w = 0; w < 8; ++w) {
    const std::uint64_t c = at(r, w, 2);
    if (w < 4) g0w = std::min(g0w, c); else g1w = std::min(g1w, c);
  }
  return {g0w, g1w};
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argv[1];

  {  // H1: four-warp collective launch + wait N=0
    auto r = run(dir + "/h1_collective.job");
    std::uint64_t launch = 0, lo = ~0ull;
    for (std::uint32_t w = 0; w < 4; ++w) {
      const std::uint64_t c = at(r, w, 0 + 3);  // wgmma
      launch = std::max(launch, c);
      lo = std::min(lo, c);
      CHECK(c >= 3, "wgmma w%u issued too early %llu", w,
            (unsigned long long)c);
    }
    CHECK(launch - lo <= 1, "wgmma issues spread %llu",
          (unsigned long long)(launch - lo));
    for (std::uint32_t w = 0; w < 4; ++w)
      CHECK(at(r, w, 5) == lo + 51,
            "post-wait fill w%u at %llu want %llu", w,
            (unsigned long long)at(r, w, 5),
            (unsigned long long)(lo + 51));
  }

  {  // H2: wait N=1 tolerates one pending group
    auto r = run(dir + "/h2_wait_n1.job");
    // both groups committed back-to-back; N=1 releases the older
    // once group0 completes at launch+50
    for (std::uint32_t w = 0; w < 4; ++w)
      CHECK(at(r, w, 3) >= at(r, w, 0) + 50 ||
                at(r, w, 3) >= at(r, w, 1) + 1,
            "h2 fill w%u at %llu", w,
            (unsigned long long)at(r, w, 3));
  }

  {  // H3: occupancy queue serializes the two warpgroups
    auto r = run(dir + "/h3_occupancy.job");
    std::uint64_t g0w = ~0ull, g1w = ~0ull;
    for (std::uint32_t w = 0; w < 8; ++w) {
      const std::uint64_t c = at(r, w, 2);  // post-wait fill
      if (w < 4) g0w = std::min(g0w, c); else g1w = std::min(g1w, c);
    }
    CHECK(g1w >= g0w + 10, "wg1 release %llu want >= %llu",
          (unsigned long long)g1w,
          (unsigned long long)(g0w + 10));
  }

  {  // H4: register-file steal does NOT delay the other warpgroup's
     // independent ALU stream (co-resident scope is issue-floor +
     // dependent penalty only)
    auto r = run(dir + "/h4_steal.job");
    // warp 4's 60 fills issue at ~1/cycle regardless of the op
    const std::uint64_t c0 = at(r, 4, 0), c59 = at(r, 4, 59);
    const double cad = double(c59 - c0) / 59.0;
    CHECK(cad <= 1.05, "co-resident stream cadence %f want ~1",
          cad);
  }

  {  // H11 (a): issuing warpgroup 1-read stream -> floor 2/inst
    auto r = run(dir + "/h11_steal_1read.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 1.9 && cad < 2.1, "h11 w%u cadence %f want ~2", w,
            cad);
    }
  }

  {  // H12 (b): 3-read FFMA stream -> 3/inst
    auto r = run(dir + "/h12_steal_3read.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 2.9 && cad < 3.1, "h12 w%u cadence %f want ~3", w,
            cad);
    }
  }

  {  // H13 (c): reuse flags do not serve under steal -> still 3
    auto r = run(dir + "/h13_steal_reuse.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 2.9 && cad < 3.1, "h13 w%u cadence %f want ~3", w,
            cad);
    }
  }

  {  // H14 (d): issue_rules v1 R1 — the chain no longer waits the
    // 4-cycle register latency; it pays the 3-read steal floor
    auto r = run(dir + "/h14_steal_chain.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 2.8 && cad < 3.0, "h14 w%u cadence %f want ~2.9",
            w, cad);
    }
  }

  {  // H15 (e): after the op completes the 1-read stream is 1
    auto r = run(dir + "/h15_steal_done1.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 24)) / 8.0;
      CHECK(cad <= 1.05, "h15 w%u tail cadence %f want ~1", w, cad);
    }
  }

  {  // H16 (e2): after the op completes the 3-read stream is 1.5
    auto r = run(dir + "/h16_steal_done3.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 24)) / 8.0;
      CHECK(cad > 1.4 && cad < 1.6, "h16 w%u tail cadence %f want ~1.5",
            w, cad);
    }
  }

  {  // H17 (f): co-resident warpgroup's un-delayed s=1 stream finishes
     // on SMSP 0 before w0's meeting point launches WGMMA -> 1
     // (active-WGMMA cross-WG steal is tested by wd_c5_s1_other)
    auto r = run(dir + "/h17_coresident_stream.job");
    for (std::uint32_t w = 4; w < 8; ++w) {
      const double cad = double(at(r, w, 31) - at(r, w, 0)) / 31.0;
      CHECK(cad <= 1.05, "h17 w%u cadence %f want ~1", w, cad);
    }
  }

  {  // H18 (g): co-resident chain pays +0.5 over ~1/inst (R1
    // dropped the register floor; the penalty still applies when the
    // source reg's recorded ready is the issue cycle)
    auto r = run(dir + "/h18_coresident_chain.job");
    for (std::uint32_t w = 4; w < 8; ++w) {
      const std::uint64_t span = at(r, w, 31) - at(r, w, 0);
      const double cad = double(span) / 31.0;
      CHECK(cad > 1.4 && cad < 1.6, "h18 w%u cadence %f want ~1.5",
            w, cad);
    }
  }

  {  // H19 (v5): reuse-flagged stream pays the reuse floor -> ~4
    auto r = run(dir + "/h19_reuse_floor.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 3.9 && cad < 4.1, "h19 w%u cadence %f want ~4", w,
            cad);
    }
  }

  {  // H20 (v5): unflagged stream pays the base floor -> ~2
    auto r = run(dir + "/h20_noflag_floor.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 1)) / 31.0;
      CHECK(cad > 1.9 && cad < 2.1, "h20 w%u cadence %f want ~2", w,
            cad);
    }
  }

  {  // H21 (v5): rs op + unflagged stream -> alternating +1 -> ~2.5
    auto r = run(dir + "/h21_rs_floor.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const std::uint64_t span = at(r, w, 32) - at(r, w, 1);
      const double cad = double(span) / 31.0;
      CHECK(cad > 2.4 && cad < 2.6, "h21 w%u cadence %f want ~2.5",
            w, cad);
    }
  }

  {  // W1: pending_commit_groups_limit 6, beat 50, 10 back-to-back
    // ops, one op per commit group.  Ops 0-5 launch ~1/cycle.  Pipe
    // starts serialize: start_k = L0 + 50k, end_k = L0 + 50(k+1).
    // Each launch closes its own group, so at op 6's evaluation six
    // closed groups are pending -> held until the earliest group end,
    // i.e. launch_k = end_{k-6} = L0 + 50(k-5): launches land at
    // L0+50, L0+100, L0+150, L0+200.
    auto r = run(dir + "/w1_pending_ops.job");
    const std::uint64_t l0 = at(r, 0, 0);
    for (std::uint32_t k = 1; k <= 5; ++k)
      CHECK(at(r, 0, k) <= l0 + 10,
            "w1 op%u unheld at %llu want <= %llu", k,
            (unsigned long long)at(r, 0, k),
            (unsigned long long)(l0 + 10));
    CHECK(at(r, 0, 6) >= l0 + 50, "w1 op6 held at %llu want >= %llu",
          (unsigned long long)at(r, 0, 6),
          (unsigned long long)(l0 + 50));
    for (std::uint32_t k = 7; k <= 9; ++k) {
      const std::uint64_t gap = at(r, 0, k) - at(r, 0, k - 1);
      CHECK(gap >= 45 && gap <= 55,
            "w1 op%u gap %llu want ~50", k, (unsigned long long)gap);
    }
  }

  {  // W1 control: fields 11-13 absent -> launches stay back-to-back
    auto r = run(dir + "/w1b_pending_off.job");
    CHECK(at(r, 0, 9) - at(r, 0, 0) <= 20,
          "w1b op9 at +%llu want <= 20",
          (unsigned long long)(at(r, 0, 9) - at(r, 0, 0)));
  }

  {  // W1c: 12 ops in commit groups of 3 (commit on ops 2/5/8/11):
    // four closed groups total < limit 6 -> no launch is held,
    // launches stay ~1/cycle like the unheld control
    auto r = run(dir + "/w1c_groups3.job");
    CHECK(at(r, 0, 11) - at(r, 0, 0) <= 20,
          "w1c op11 at +%llu want <= 20",
          (unsigned long long)(at(r, 0, 11) - at(r, 0, 0)));
  }

  {  // W2: outstanding-op threshold.  Owner warps 0-3 launch 12 ops
    // of ONE still-open group (~1/cycle, no launch held); ends
    // serialize at end_k = L0 + 50(k+1).  Warp 4 (second warpgroup,
    // SMSP 0) reaches its first MUFU ~cycle 40 with all 12 ends
    // outstanding: 12 > 6 -> waits until the outstanding count
    // reaches 6, i.e. the end of the (12 - 6) = 6th earliest op
    // (index 5, L0 + 300); it must issue before op 6's end (L0+350)
    // plus a small scheduling bound
    auto r = run(dir + "/w2_mufu_hold.job");
    const std::uint64_t l0 = at(r, 0, 0);
    CHECK(at(r, 4, 2) >= l0 + 295,
          "w2 first MUFU at +%llu want >= +295 (end of op 5)",
          (unsigned long long)(at(r, 4, 2) - l0));
    CHECK(at(r, 4, 2) < l0 + 360,
          "w2 first MUFU at +%llu want < +360 (end of op 6 + 10)",
          (unsigned long long)(at(r, 4, 2) - l0));
  }

  {  // W2 twin: FFMA is not a memory-queue class -> issues right
    // after its ~38-cycle producer, long before the threshold retry
    auto r = run(dir + "/w2_ffma_twin.job");
    const std::uint64_t l0 = at(r, 0, 0);
    CHECK(at(r, 4, 2) < l0 + 100,
          "w2f first FFMA at +%llu want < +100",
          (unsigned long long)(at(r, 4, 2) - l0));
  }

  {  // W2 hold off: launch_hold_blocks_memory_queue = 0 keeps the
    // commit-group admission but not the memory-queue hold
    auto r = run(dir + "/w2_mufu_nohold.job");
    const std::uint64_t l0 = at(r, 0, 0);
    CHECK(at(r, 4, 2) < l0 + 100,
          "w2o first MUFU at +%llu want < +100",
          (unsigned long long)(at(r, 4, 2) - l0));
  }

  {  // W3: the owner's own MUFU.  Warp 0 issues the same 12 one-group
    // ops, then 8 MUFU; its first MUFU evaluation (~cycle 15) is
    // blocked by the same threshold until the outstanding count
    // reaches 6 (end of op index 5, L0 + 300)
    auto r = run(dir + "/w3_owner_mufu.job");
    const std::uint64_t l0 = at(r, 0, 0);
    CHECK(at(r, 0, 12) >= l0 + 295,
          "w3 owner first MUFU at +%llu want >= +295 (end of op 5)",
          (unsigned long long)(at(r, 0, 12) - l0));
    CHECK(at(r, 0, 12) < l0 + 360,
          "w3 owner first MUFU at +%llu want < +360",
          (unsigned long long)(at(r, 0, 12) - l0));
  }

  {  // H5: consumer FFMA waits for accumulator completion + leaf
    auto r = run(dir + "/h5_handoff.job");
    std::uint64_t lo = ~0ull;
    for (std::uint32_t w = 0; w < 4; ++w)
      lo = std::min(lo, at(r, w, 0));
    for (std::uint32_t w = 0; w < 4; ++w) {
      const std::uint64_t want = lo + 20 + 7 + 9;
      CHECK(at(r, w, 2) >= want, "ffma w%u at %llu want >= %llu",
            w, (unsigned long long)at(r, w, 2),
            (unsigned long long)want);
    }
  }

  {  // H10: fp8_fmnmx handoff guard: only QGMMA->FMNMX pays 112
    auto r = run(dir + "/h10_handoff_guard.job");
    const std::uint64_t base = at(r, 0, 0);   // wgmma issue
    const std::uint64_t want0 = base + 20 + 7 + 112;      // qgmma->fmnmx
    const std::uint64_t want12 = base + 20 + 7;           // acc completion
    CHECK(at(r, 0, 2) >= want0, "qgmma->fmnmx at %llu want >= %llu",
          (unsigned long long)at(r, 0, 2), (unsigned long long)want0);
    CHECK(at(r, 1, 2) >= want12 && at(r, 1, 2) < want0,
          "qgmma->fadd at %llu want [%llu,%llu)",
          (unsigned long long)at(r, 1, 2),
          (unsigned long long)want12, (unsigned long long)want0);
    CHECK(at(r, 2, 2) >= want12 && at(r, 2, 2) < want0,
          "hgmma->fmnmx at %llu want [%llu,%llu)",
          (unsigned long long)at(r, 2, 2),
          (unsigned long long)want12, (unsigned long long)want0);
  }

  {  // H6: ldgsts completion = issue + kind-39 (40)
    auto r = run(dir + "/h6_ldgsts.job");
    CHECK(at(r, 0, 3) >= 41, "post-wait fill at %llu want >= 41",
          (unsigned long long)at(r, 0, 3));
  }

  {  // H7: proxy_fence drain: 4 STS x 1024 B / 128 Bpc + latency 10
    auto r = run(dir + "/h7_proxy_fence.job");
    const std::uint64_t fence = at(r, 0, 4);
    CHECK(at(r, 0, 5) >= fence + 10 + 32,
          "post-fence fill at %llu want >= %llu",
          (unsigned long long)at(r, 0, 5),
          (unsigned long long)(fence + 42));
  }

  {  // H7 ledger (placement v1 rule F): the proxy-fence suspension is
     // keyed at the instance behind the FENCE (0x1050: no waiter of
     // the fence's write barrier, so the next instance to issue), not
     // at the FENCE's own address (0x1040)
    const std::string tsv = dir + "/h7_proxy_fence.stall.tsv";
    Job job = cyclescope::read_container_file(dir + "/h7_proxy_fence.job");
    MechanismRuntime::Options ro;
    ro.reference_sm_clock_khz = job.launch.reference_sm_clock_khz;
    MechanismRuntime rt(job, job.launch.device, ro);
    Simulator::Options so;
    so.stall_ledger = tsv;
    Simulator sim(job, rt, so);
    sim.run();
    std::map<std::pair<std::uint64_t, std::string>, std::uint64_t> res;
    int issued_bad = 0;
    std::ifstream in(tsv);
    std::string line, kind, op, reason;
    std::uint64_t pc, cycles, events;
    while (std::getline(in, line)) {
      if (line.rfind("residency", 0) != 0) continue;
      std::istringstream ss(line);
      ss >> kind >> std::hex >> pc >> std::dec >> op >> reason >>
          cycles >> events;
      res[{pc, reason}] += cycles;
      if (reason == "issued" && cycles != events) ++issued_bad;
    }
    const auto own = std::make_pair(
        static_cast<std::uint64_t>(0x1040),
        std::string("suspended:descriptor_visibility"));
    const auto nxt = std::make_pair(
        static_cast<std::uint64_t>(0x1050),
        std::string("suspended:descriptor_visibility"));
    const auto oi = res.find(nxt);
    CHECK(oi != res.end() && oi->second > 0,
          "h7 desc_vis at next pc");
    CHECK(res.count(own) == 0, "h7 desc_vis not at own pc");
    CHECK(issued_bad == 0, "h7 issued==events");
  }

  {  // H8: UTMALDG is not a drain object: fence blocks latency only
    auto r = run(dir + "/h8_fence_tma.job");
    const std::uint64_t fence = at(r, 0, 2);
    CHECK(at(r, 0, 3) >= fence + 10 &&
              at(r, 0, 3) <= fence + 14,
          "tma fence fill at %llu want ~%llu",
          (unsigned long long)at(r, 0, 3),
          (unsigned long long)(fence + 10));
  }

  {  // WP-3 H7b: asymmetric warps on one SM — clean warp 0 only pays
     // latency_cycles (10), not warp 1's STS drain
    auto r = run(dir + "/h7b_proxy_fence_asym.job");
    const std::uint64_t fence = at(r, 0, 1);
    CHECK(at(r, 0, 2) >= fence + 10 && at(r, 0, 2) <= fence + 14,
          "asym proxy fence fill at %llu want ~%llu",
          (unsigned long long)at(r, 0, 2),
          (unsigned long long)(fence + 10));
  }

  {  // WP-3 H7c: MEMBAR.ALL.CTA followed by FENCE.VIEW.ASYNC.S does
     // not emit suspended:descriptor_visibility
    const auto lr = ledger_reasons(
        dir + "/h7c_membar_fence.job",
        dir + "/h7c_membar_fence.stall.tsv");
    std::uint64_t desc_vis = 0;
    for (const auto& [k, v] : lr)
      if (k == "suspended:descriptor_visibility") desc_vis += v;
    CHECK(desc_vis == 0,
          "membar+fence no desc_vis got %llu",
          (unsigned long long)desc_vis);
  }

  {  // H9: queue capacity 1500 B backpressures the 3rd STS
    auto r = run(dir + "/h9_backpressure.job");
    CHECK(at(r, 0, 2) >= at(r, 0, 0) + 4,
          "3rd STS at %llu want >= %llu",
          (unsigned long long)at(r, 0, 2),
          (unsigned long long)(at(r, 0, 0) + 4));
  }

  {  // wgmma_timing v4 R1/R2: per-SM 6-entry MIO command queue,
     // waited for by the warpgroup's FIRST warp alone.  8 ops in one
     // commit group (beat 64, completion 42, stall 4, first release
     // 27, minimum release interval 24): the first warp launches ops
     // 1-6 in cadence, waits at op 7 for op 1's entry release
     // (pipe start 0 + 27) and at op 8 for op 2's release (pipe
     // start 64 + 27 = 91); warps 2-4 issue all eight ops in their
     // own cadence without any queue wait, and the whole queue cost
     // lands on the first warp's ledger row
    auto r = run(dir + "/wgmma_mio_queue_8.job");
    const auto lr = ledger_reasons(
        dir + "/wgmma_mio_queue_8.job",
        dir + "/wgmma_mio_queue_8.stall.tsv");
    auto amount = [&](const char* reason) {
      const auto it = lr.find(reason);
      return it == lr.end() ? 0 : it->second;
    };
    CHECK(amount("arch:wgmma_mio_queue") == 63,
          "mio queue total %llu want 63 (first warp alone: op 7 "
          "waits 3 + op 8 waits 60)",
          (unsigned long long)amount("arch:wgmma_mio_queue"));
    CHECK(amount("arch:wgmma_launch_admission") == 0,
          "mio fixture has no admission waits",
          (unsigned long long)amount("arch:wgmma_launch_admission"));
    // first warp: cadence 4 through op 6, op 7 at 27, op 8 at 91
    for (std::uint64_t k = 1; k <= 5; ++k) {
      const std::uint64_t gap = at(r, 0, k) - at(r, 0, k - 1);
      CHECK(gap == 4, "mio w0 op%llu cadence gap %llu want 4",
            (unsigned long long)(k + 1), (unsigned long long)gap);
    }
    CHECK(at(r, 0, 6) == 27,
          "mio w0 op7 at %llu want exactly 27 (pipe start 0 + first "
          "release)", (unsigned long long)at(r, 0, 6));
    CHECK(at(r, 0, 7) == 91,
          "mio w0 op8 at %llu want exactly 91 (pipe start 64 + "
          "release)", (unsigned long long)at(r, 0, 7));
    // warps 2-4: no queue wait at all — every op in cadence 4
    for (std::uint32_t w = 1; w < 4; ++w)
      for (std::uint64_t k = 1; k < 8; ++k) {
        const std::uint64_t gap = at(r, w, k) - at(r, w, k - 1);
        CHECK(gap == 4, "mio w%u op%llu cadence gap %llu want 4 "
              "(warps 2-4 never wait for the queue)", w,
              (unsigned long long)(k + 1), (unsigned long long)gap);
      }
  }

  {  // wgmma_timing v4 R2/R4: per-op commit groups, limit 7.
     // The first warp is held by the queue first (op 8's entry: the
     // six entries of ops 2-7 fill the queue until op 2's release at
     // 91) and by the commit-group limit after (seven closed groups
     // pending until op 1 completes at pipe start 0 + beat 64 +
     // completion 42 = 106); warps 2-4 run ahead through ops 2-7 in
     // cadence but are held at op 8 by the same limit — the group
     // op 8 itself closes belongs to their own issue, not to the
     // admission count — so all four issue op 8 at op 1's completion
    auto r = run(dir + "/wgmma_perop_limit7.job");
    const auto lr = ledger_reasons(
        dir + "/wgmma_perop_limit7.job",
        dir + "/wgmma_perop_limit7.stall.tsv");
    auto amount = [&](const char* reason) {
      const auto it = lr.find(reason);
      return it == lr.end() ? 0 : it->second;
    };
    CHECK(amount("arch:wgmma_launch_admission") == 249,
          "perop admission total %llu want 249 (first warp 91->106 "
          "= 15, warps 2-4 28->106 = 78 each)",
          (unsigned long long)amount("arch:wgmma_launch_admission"));
    CHECK(amount("arch:wgmma_mio_queue") == 63,
          "perop mio total %llu want 63 (first warp alone)",
          (unsigned long long)amount("arch:wgmma_mio_queue"));
    for (std::uint32_t w = 0; w < 4; ++w) {
      for (std::uint64_t k = 1; k <= 5; ++k) {
        const std::uint64_t gap = at(r, w, k) - at(r, w, k - 1);
        CHECK(gap == 4, "perop w%u op%llu cadence gap %llu want 4",
              w, (unsigned long long)(k + 1), (unsigned long long)gap);
      }
      CHECK(at(r, w, 7) == 106,
            "perop w%u op8 at %llu want exactly 106 (op 1 "
            "completion)", w, (unsigned long long)at(r, w, 7));
    }
  }

  {  // wgmma_timing v4 R1/R2: 2 warpgroups in phase on one SM,
     // both bursting 8 HGMMA into the depth-6 SM MIO queue: the two
     // FIRST warps alternate their launches from the 7th command on
     // (neither warpgroup issues two more ops while the other
     // waits), and no warp 2-4 ever waits for the queue
    auto r = run(dir + "/wgmma_mio_fair_2wg.job");
    // warps 2-4 of both warpgroups: all eight ops in cadence 4
    for (std::uint32_t w = 0; w < 8; ++w) {
      if (w % 4 == 0) continue;
      for (std::uint64_t k = 1; k < 8; ++k) {
        const std::uint64_t gap = at(r, w, k) - at(r, w, k - 1);
        CHECK(gap == 4, "fair w%u op%llu cadence gap %llu want 4 "
              "(warps 2-4 never wait for the queue)", w,
              (unsigned long long)(k + 1), (unsigned long long)gap);
      }
    }
    // the two first warps strictly alternate: wg0's op k lands
    // between wg1's op k-1 and op k+1 and conversely
    for (std::uint64_t k = 4; k < 7; ++k) {
      const std::uint64_t a = at(r, 0, k), b = at(r, 4, k);
      const std::uint64_t a1 = at(r, 0, k + 1), b1 = at(r, 4, k + 1);
      CHECK((a < b && b < a1) || (b < a && a < b1),
            "fair alternation broken at op %llu: wg0 %llu/%llu wg1 "
            "%llu/%llu", (unsigned long long)(k + 1),
            (unsigned long long)a, (unsigned long long)a1,
            (unsigned long long)b, (unsigned long long)b1);
    }
    // neither first warp starves: both finish their burst
    CHECK(at(r, 0, 7) < 700 && at(r, 4, 7) < 700,
          "fair first warps op8 at %llu/%llu want both bounded",
          (unsigned long long)at(r, 0, 7),
          (unsigned long long)at(r, 4, 7));
  }

  {  // wgmma_timing v4 R3: meeting point behind WARPGROUP.ARRIVE.
     // Two iterations of ARRIVE + 4 plain ops; warps 2-4 run ahead
     // through the non-meeting ops 2-4 and wait at the second
     // iteration's first op (the meeting point behind the second
     // ARRIVE) until the first warp arrives there — rendezvous ledger
     // on exactly three warps, never on the first warp
    auto r = run(dir + "/wgmma_meet_after_arrive.job");
    const auto lr = ledger_reasons(
        dir + "/wgmma_meet_after_arrive.job",
        dir + "/wgmma_meet_after_arrive.stall.tsv");
    auto amount = [&](const char* reason) {
      const auto it = lr.find(reason);
      return it == lr.end() ? 0 : it->second;
    };
    CHECK(amount("arch:wgmma_rendezvous") > 0,
          "meet rendezvous total %llu want > 0 on warps 2-4",
          (unsigned long long)amount("arch:wgmma_rendezvous"));
    // warps 2-4 reach the meeting op (warp-local instance 6) long
    // before the first warp launches it and issue it in the cycle
    // the first warp ARRIVES there (c2: they wait for the first
    // warp's arrival, not its launch); the first warp issues at its
    // own launch, later
    CHECK(at(r, 1, 6) == at(r, 2, 6) && at(r, 2, 6) == at(r, 3, 6) &&
          at(r, 1, 6) < at(r, 0, 6),
          "meet op5 issues: first warp %llu, warps 2-4 %llu/%llu/%llu "
          "(warps 2-4 in the first warp's arrival cycle, ahead of "
          "the launch)",
          (unsigned long long)at(r, 0, 6), (unsigned long long)at(r, 1, 6),
          (unsigned long long)at(r, 2, 6), (unsigned long long)at(r, 3, 6));
    // warps 2-4 are far ahead: they pass op 4 of iteration 1
    // (warp-local instance 4) while the first warp is still queued
    CHECK(at(r, 1, 4) + 50 < at(r, 0, 6),
          "meet warp1 op4 at %llu, meeting launch at %llu — warps "
          "2-4 must arrive early",
          (unsigned long long)at(r, 1, 4), (unsigned long long)at(r, 0, 6));
  }


  {  // regression for the 8d63723b full-GPU freeze: two warpgroups
     // whose first warps share SMSP 0 spin in the SM MIO queue while
     // their members park at the next meeting op; before the fix the
     // repeated same-cycle re-marks of the meeting wait and the queue
     // spin re-stepped the shared SMSP endlessly and the cycle never
     // completed.  The assertion is completion itself — with the
     // re-marks the engine never finishes
    auto r = run(dir + "/wgmma_meet_mio_freeze.job");
    const auto lr = ledger_reasons(
        dir + "/wgmma_meet_mio_freeze.job",
        dir + "/wgmma_meet_mio_freeze.stall.tsv");
    auto amount = [&](const char* reason) {
      const auto it = lr.find(reason);
      return it == lr.end() ? 0 : it->second;
    };
    CHECK(amount("arch:wgmma_mio_queue") > 0,
          "freeze fixture mio total %llu want > 0",
          (unsigned long long)amount("arch:wgmma_mio_queue"));

  }

    {  // wgmma_timing v3 S1 + wgmma_dispatch_v2: the read-stage steal
     // applies to alu_smsp and fma_smsp — warps 0-3 stream integer
     // IMAD (alu_smsp) and warps 4-7 stream FFMA (fma_smsp); both pay
     // floor 2 behind their in-flight wgmma
    auto r = run(dir + "/wgmma_steal_s1_fp_only.job");
    for (std::uint32_t w = 0; w < 8; ++w) {
      double cad = 0;
      std::uint64_t n = 0;
      for (std::uint64_t k = 2; k < 33; ++k) {
        cad += static_cast<double>(at(r, w, k) - at(r, w, k - 1));
        ++n;
      }
      cad /= n;
      if (w < 4)
        CHECK(cad > 1.9 && cad < 2.1, "s1 int w%u cadence %.2f want "
              "~2 (floor on alu_smsp)", w, cad);
      else
        CHECK(cad > 1.9 && cad < 2.1, "s1 fp w%u cadence %.2f want "
              "~2 (floor on the FP unit)", w, cad);
    }
  }

  {  // wgmma_timing v3 S2: the op counts as in flight from the
     // release of its queue entry (pipe start + first release 27):
     // the FFMA stream pays no floor before the release and floor 2
     // after it
    auto r = run(dir + "/wgmma_steal_s2_release.job");
    for (std::uint32_t w = 0; w < 4; ++w) {
      // stream instances start at warp-local index 1 (op is 0);
      // early issues before the release: gaps of 1
      for (std::uint64_t k = 2; k <= 5; ++k) {
        const std::uint64_t gap = at(r, w, k) - at(r, w, k - 1);
        CHECK(gap == 1, "s2 w%u early op%llu gap %llu want 1 (op not "
              "yet in flight)", w, (unsigned long long)k,
              (unsigned long long)gap);
      }
      // well past the release (pipe start ~0 + 27): floor 2
      for (std::uint64_t k = 40; k <= 46; ++k) {
        const std::uint64_t gap = at(r, w, k) - at(r, w, k - 1);
        CHECK(gap == 2, "s2 w%u late op%llu gap %llu want 2 (floor "
              "after the entry's release)", w, (unsigned long long)k,
              (unsigned long long)gap);
      }
    }
  }

  {  // wgmma_dispatch_v2 C5-1: self-WG FADD (s=1, fma_smsp) on collector 5
     // pays cadence ~2 and books operand_collector (dispatch_stall)
    const std::string job_p = dir + "/wgmma_dispatch_c5_s1_self.job";
    auto r = run(job_p);
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_s1_self.stall.tsv");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 10)) / 22.0;
      CHECK(cad > 1.8 && cad < 2.2, "wd_c5_s1_self w%u cad %.2f want ~2",
            w, cad);
    }
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    const auto cf = rs.count("control_floor") ? rs.at("control_floor") : 0;
    CHECK(oc >= 20, "wd_c5_s1_self operand_collector=%llu want >=20",
          (unsigned long long)oc);
    CHECK(cf == 0, "wd_c5_s1_self control_floor=%llu want 0",
          (unsigned long long)cf);
  }

  {  // wgmma_dispatch_v2 C5-2: other-WG FADD (s=1, fma_smsp) on collector 5
     // sees SM-wide steal -> cadence ~2 and operand_collector > 0
    const std::string job_p = dir + "/wgmma_dispatch_c5_s1_other.job";
    auto r = run(job_p);
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_s1_other.stall.tsv");
    for (std::uint32_t w = 4; w < 8; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 11)) / 21.0;
      CHECK(cad > 1.8 && cad < 2.2, "wd_c5_s1_other w%u cad %.2f want ~2",
            w, cad);
    }
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    CHECK(oc >= 20, "wd_c5_s1_other operand_collector=%llu want >=20",
          (unsigned long long)oc);
  }

  {  // wgmma_dispatch_v2 C5-3: alu_smsp IADD3 (s=2, ii=2) on collector 5
     // stretches to cadence ~4 via frozen_end under control_floor (wait), oc=0
    const std::string job_p = dir + "/wgmma_dispatch_c5_alu_s2.job";
    auto r = run(job_p);
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_alu_s2.stall.tsv");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 10)) / 22.0;
      CHECK(cad > 3.5 && cad < 4.5, "wd_c5_alu_s2 w%u cad %.2f want ~4",
            w, cad);
    }
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    const auto cf = rs.count("control_floor") ? rs.at("control_floor") : 0;
    CHECK(cf >= 100, "wd_c5_alu_s2 control_floor=%llu want >=100",
          (unsigned long long)cf);
    CHECK(oc == 0, "wd_c5_alu_s2 operand_collector=%llu want 0",
          (unsigned long long)oc);
  }

  {  // wgmma_dispatch_v2 C5-4: 2 non-WGMMA warps per SMSP running s=4 alu_smsp
     // FMNMX during WGMMA -> shared port_free stretches cadence > 6, oc=0
    const std::string job_p = dir + "/wgmma_dispatch_c5_alu_2w_s4.job";
    auto r = run(job_p);
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_alu_2w_s4.stall.tsv");
    for (std::uint32_t w = 4; w < 12; ++w) {
      const double cad = double(at(r, w, 31) - at(r, w, 10)) / 21.0;
      CHECK(cad > 6.0 && cad < 9.0, "wd_c5_alu_2w_s4 w%u cad %.2f want 6..9",
            w, cad);
    }
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    const auto cf = rs.count("control_floor") ? rs.at("control_floor") : 0;
    CHECK(oc > 0,
          "wd_c5_alu_2w_s4 operand_collector=%llu want >0 (outbid s=4 warp hits stalled read stage)",
          (unsigned long long)oc);
    CHECK(cf > 0, "wd_c5_alu_2w_s4 control_floor=%llu want >0",
          (unsigned long long)cf);
  }

  {  // wgmma_dispatch_v2 C5-5: uniform_smsp UIADD3 (s=2, ii=2, 0 GPRs) on
     // collector 5 is unaffected -> cadence ~2, oc=0
    const std::string job_p = dir + "/wgmma_dispatch_c5_uni.job";
    auto r = run(job_p);
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_uni.stall.tsv");
    for (std::uint32_t w = 0; w < 4; ++w) {
      const double cad = double(at(r, w, 32) - at(r, w, 10)) / 22.0;
      CHECK(cad > 1.9 && cad < 2.1, "wd_c5_uni w%u cad %.2f want ~2",
            w, cad);
    }
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    CHECK(oc == 0, "wd_c5_uni operand_collector=%llu want 0",
          (unsigned long long)oc);
  }

  {  // wgmma_dispatch_v2 C5-6: WG0 parked on WARPGROUP.DEPBAR 0 while WG1
     // streams s=2 alu_smsp IADD3 keeps arch:warpgroup_wait (never hijacked
     // into operand_collector by WG1's stalled SMSP read stage)
    const std::string job_p = dir + "/wgmma_dispatch_c5_depbar_not_hijacked.job";
    const auto rs = ledger_reasons(job_p, dir + "/wd_c5_depbar.stall.tsv");
    const auto ww = rs.count("arch:warpgroup_wait") ? rs.at("arch:warpgroup_wait") : 0;
    const auto oc = rs.count("operand_collector") ? rs.at("operand_collector") : 0;
    CHECK(ww > 300, "wd_c5_depbar arch:warpgroup_wait=%llu want >300",
          (unsigned long long)ww);
    CHECK(oc == 0, "wd_c5_depbar operand_collector=%llu want 0",
          (unsigned long long)oc);
  }

  std::fprintf(stderr, "arch_hopper: %d failures\n", fail);
  return fail ? 1 : 0;
}
