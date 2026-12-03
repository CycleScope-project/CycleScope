// instruction fetch model — docs/en/design/engine.md (one field set for both
// devices: per-level stream cadences, launch prefetch chain, staged
// sequential prefetch).
#include <cassert>
#include <cstdio>
#include "core/instruction_fetch.hpp"

using cyclescope::FetchConfig;
using cyclescope::InstructionFetch;

// drive one warp at 1 IPC over `nlines` lines starting at `base`
// (8 instructions x 16 B per line); when ready() returns a future
// cycle the warp waits for it, else it issues next cycle
static std::uint64_t run_lines(InstructionFetch& f, std::uint64_t base,
                               std::uint64_t nlines, std::uint64_t now,
                               std::uint32_t warp = 0) {
  for (std::uint64_t i = 0; i < nlines; ++i)
    for (int j = 0; j < 8; ++j) {
      const std::uint64_t r =
          f.ready(0, 0, 0, base + (i * 8 + j) * 16, now, warp);
      if (r > now) now = r;
      ++now;
    }
  return now;
}

int main() {
  // (a) launch prefetch chain: line j arrives at (j+1)*stream_l1 as
  // prefetch_only. A demand at now=0 pays one L1 slot (16) and beats
  // the chain, so the demand claims the chain arrival (<= one slot);
  // the sequential prefetch in turn claims the remaining chain lines
  // as staged at their chain arrivals 32/48/64, so demands on them
  // still return 32/48/64.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.launch_prefetch = 512;
    c.stream_l1 = 16; c.stream_cold = 100; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 4096, 0);
    for (std::uint64_t j = 0; j < 4; ++j)
      assert(f.ready(0, 0, 0, 4096 + j * 128, 0, 0) == (j + 1) * 16);
    // line 32's sequential prefetch claimed line 36 (outside the
    // launch window) at 64 + stream_cold = 164 on the cold channel, so
    // a far cold demand at now=20 lands at 164 + 100 = 264
    assert(f.ready(0, 0, 0, 100 * 128, 20, 0) == 264);
  }
  // (b) a demand on a launch-prefetch line counts it as L1-resident:
  // it pays one L1 slot (20 + 100 = 120), beating the chain arrival
  // 8*100 = 800, so the line becomes a demand fetch at 120
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.launch_prefetch = 8 * 128;
    c.stream_l1 = 100; c.stream_cold = 30; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 7 * 128, 20, 0) == 120);
  }
  // (c) sequential cold stream of 8 lines on one channel with
  // prefetch depth 4 = 8 x stream_cold (every line pays its slot):
  // demands on inflight prefetch lines claim their slot, line 4->5
  // misses again at last + 60
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.stream_cold = 60;
    c.stream_l1 = 10; c.stream_l2 = 20; c.prefetch_depth = 4;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t t = 0;
    for (std::uint64_t i = 0; i < 8; ++i)
      t = f.ready(0, 0, 0, i * 128, 0, 0);
    assert(t == 8 * 60);
  }
  // (d) L1 plateau overlaps execution: 384 L1-resident lines (L0 224
  // lines < body, L1 896 lines > body) at stream_l1 = 20 with
  // sequential prefetch enabled cost ~20 cycles/line on the second
  // pass, not 20 + 8 serial. Replica (fetch_replica_v3) gives 8192;
  // the old skip rule gave ~384*28 = 10752.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 224 * 128; c.capacity_l1 = 896 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    const std::uint64_t pass1 = run_lines(f, 0, 384, 0);
    const std::uint64_t pass2 = run_lines(f, 0, 384, pass1) - pass1;
    assert(pass2 >= 384 * 20 && pass2 <= (std::uint64_t)(384 * 20 * 1.1));
  }
  // (e) a loop body exactly filling the L0 (224 lines) does not
  // thrash: prefetched lines 224..228 park in staged instead of
  // evicting body lines, so the second pass is all L0 hits
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 224 * 128; c.capacity_l1 = 896 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t now = run_lines(f, 0, 224, 0);
    for (std::uint64_t i = 0; i < 224; ++i)
      for (int j = 0; j < 8; ++j) {
        assert(f.ready(0, 0, 0, (i * 8 + j) * 16, now, 0) == now);
        ++now;
      }
  }
  // (f) a warp starting 48 lines into the launch-prefetch window gets
  // its first line at one L1 slot (20), not the chain arrival 49*20 =
  // 980; 16 lines stream at the L1 cadence. Replica gives 344 total;
  // the old rule waited >= 980 before starting.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 224 * 128; c.capacity_l1 = 896 * 128;
    c.launch_prefetch = 64 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 48 * 128, 0, 0) <= 20);
    assert(run_lines(f, 48 * 128, 16, 0) <= 16 * 20 + 40);
  }
  // (g) prefetched-but-undemanded lines do not enter the L0: after the
  // prefetch slots for X+1..X+5 arrive they sit in `staged`; demanding
  // X+1 takes the staged path (free, counts neither l0_hits nor
  // l1_lines) and only then lands in the L0
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.stream_cold = 60;
    c.stream_l1 = 10; c.stream_l2 = 20; c.prefetch_depth = 5;
    InstructionFetch f;
    f.configure(c);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 60);  // X = line 0, cold
    // X+1..X+5 arrive at 120..360 and park in staged
    assert(f.ready(0, 0, 0, 128, 400, 0) == 400);
    assert(f.staged_hits == 1 && f.l0_hits == 0 && f.l1_lines == 0);
    // now L0-resident: a second demand is a plain L0 hit
    assert(f.ready(0, 0, 0, 128, 401, 0) == 401);
    assert(f.l0_hits == 1);
  }
  // (i) l0_ways = 4, capacity 32768 B -> 64 sets of 4 ways (ifetch v3):
  // a cyclic walk over 256 + 8 contiguous lines puts 5 lines into sets
  // 0..7 and 4 into sets 8..63. Sets 0..7 evict one member per insert,
  // so on the second pass every one of the 5 lines per thrashing set is
  // re-fetched: 5 x 8 = 40 non-hit first accesses (a miss, an inflight
  // claim, or a free staged re-entry -- all three bypass l0_hits), the
  // other 224 lines hit. 264 lines x 8 instructions: l0_hits delta =
  // 2112 - 40 = 2072, and (r > now calls) + (staged_hits delta) = 40.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 32768; c.capacity_l1 = 896 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1; c.l0_ways = 4;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t now = run_lines(f, 0, 264, 0);
    const std::uint64_t h0 = f.l0_hits, s0 = f.staged_hits;
    std::uint64_t misses = 0;
    for (std::uint64_t i = 0; i < 264; ++i)
      for (int j = 0; j < 8; ++j) {
        const std::uint64_t r =
            f.ready(0, 0, 0, (i * 8 + j) * 16, now, 0);
        if (r > now) { now = r; ++misses; }
        ++now;
      }
    assert(misses + (f.staged_hits - s0) == 40);
    assert(f.l0_hits - h0 == 264 * 8 - 40);
  }
  // (j) same cache, walk exactly fills all 64 sets x 4 ways = 256
  // lines: nothing is evicted, the second pass is all L0 hits
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 32768; c.capacity_l1 = 896 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1; c.l0_ways = 4;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t now = run_lines(f, 0, 256, 0);
    for (std::uint64_t i = 0; i < 256; ++i)
      for (int j = 0; j < 8; ++j) {
        assert(f.ready(0, 0, 0, (i * 8 + j) * 16, now, 0) == now);
        ++now;
      }
  }
  // (k) l0_ways absent (0): the old single 256-line LRU thrashes on the
  // same 264-line cyclic walk -- every line misses on every pass
  // (2112 - 264 = 1848 l0_hits on the second pass)
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128;
    c.capacity_l0 = 32768; c.capacity_l1 = 896 * 128;
    c.stream_l1 = 20; c.stream_l2 = 40; c.stream_cold = 120;
    c.prefetch_depth = 5; c.parallelism = 1;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t now = run_lines(f, 0, 264, 0);
    const std::uint64_t h0 = f.l0_hits, s0 = f.staged_hits;
    std::uint64_t misses = 0;
    for (std::uint64_t i = 0; i < 264; ++i)
      for (int j = 0; j < 8; ++j) {
        const std::uint64_t r =
            f.ready(0, 0, 0, (i * 8 + j) * 16, now, 0);
        if (r > now) { now = r; ++misses; }
        ++now;
      }
    assert(misses + (f.staged_hits - s0) == 264);
    assert(f.l0_hits - h0 == 264 * 8 - 264);
  }
  // (h) disabled config: configure leaves sms_ empty, engine never
  // calls ready()
  {
    FetchConfig c;
    c.enabled = false;
    InstructionFetch f;
    f.configure(c);
    (void)f;
  }
  // (l) 6A-B stream-channel inheritance & distinct-body parallelism:
  // (1) 8 warps on the same jump chain (lines 2, 18, 34, 50) inherit
  // the stream's channel and pay >= 100 cycles per jump block instead of
  // hopping onto idle channels for a 20-cycle dip;
  // (2) 4 warps on 4 distinct straight-line bodies still use 4 separate
  // channels and all finish their cold first line at t = 120.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 5;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 20; c.stream_l2 = 50; c.stream_cold = 120;
    c.launch_prefetch = 512 * 128; c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    std::uint64_t t[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int blk = 0; blk < 4; ++blk) {
      const std::uint64_t addr = (2 + blk * 16) * 128;
      for (int w = 0; w < 8; ++w) {
        const std::uint64_t r = f.ready(0, 0, std::uint32_t(w), addr, t[w], w);
        if (blk >= 2) assert(r >= t[w] + 100);
        t[w] = r + 12;
      }
    }
  }
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 5;
    c.stream_l1 = 20; c.stream_l2 = 50; c.stream_cold = 120;
    c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    for (int w = 0; w < 4; ++w) {
      const std::uint64_t addr = std::uint64_t(1000 * (w + 1)) * 128;
      assert(f.ready(0, std::uint32_t(w), std::uint32_t(w), addr, 0, w) == 120);
    }
  }
  // (m) 6A-B unarrived launch-window jump floor: a non-sequential jump to
  // a launch-prefetch line not yet in L1 pays at least stream_l2 (50)
  // rather than stream_l1 (20), while sequential line 1 keeps <= 20.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 5;
    c.stream_l1 = 20; c.stream_l2 = 50; c.stream_cold = 120;
    c.launch_prefetch = 64 * 128; c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 20);
    assert(f.ready(0, 0, 0, 1 * 128, 20, 0) <= 40);
    assert(f.ready(0, 0, 0, 32 * 128, 40, 0) >= 40 + 50);
  }
  // (n) Shared entry line 0 does not permanently collapse warp channels
  // once channel 0 is idle: distinct cold jumps still use parallel channels.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 5;
    c.stream_l1 = 20; c.stream_l2 = 50; c.stream_cold = 120;
    c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    for (std::uint32_t w = 0; w < 4; ++w)
      f.ready(0, 0, w, 0, 0, w);
    for (std::uint32_t w = 0; w < 4; ++w) {
      const std::uint64_t addr = std::uint64_t(1000 * (w + 1)) * 128;
      assert(f.ready(0, 0, w, addr, 1000, w) == 1000 + 120);
    }
  }
  // (o) ifetch_gpc v1 launch_stream MSHR wait: head line 0 lands at
  // launch_first_line (546), while an early jump into 32 KiB (line 256)
  // at now=650 waits for the launch_stream GCC arrival (546 + 960 = 1506)
  // before L0 delivery, whereas sequential line 1 arrives cleanly.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 18; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 546;
    c.launch_stream = 3.75; c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 546);
    assert(f.ready(0, 0, 0, 128, 560, 0) <= 560 + 20);
    const std::uint64_t r_jump = f.ready(0, 0, 0, 256 * 128, 650, 0);
    assert(r_jump >= 546 + 960 + 18);
  }
  // (p) ifetch_gpc v1 per-GPC GCC port contention: 20 SMs sharing one
  // GPC fetching 128 L1-resident lines each serialize on gcc_cycles_per_line=1.0
  // (shared_max >= 1000 + 20 * 128), whereas 1 SM on a lone GPC finishes
  // without cross-SM GCC serialization (solo_t < 2450).
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 4096; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 10; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 0;
    c.launch_stream = 1.0; c.gcc_cycles_per_line = 1.0; c.parallelism = 8;
    for (std::uint32_t sm = 0; sm < 20; ++sm) c.sm_gpc[sm] = 1;
    c.sm_gpc[20] = 2;
    InstructionFetch f;
    f.configure(c);
    for (std::uint32_t sm = 0; sm <= 20; ++sm)
      f.launch_prefetch(sm, 0, 0, 0, 0);
    std::vector<std::uint64_t> shared_t(20, 1000);
    for (std::uint64_t l = 0; l < 128; ++l) {
      for (std::uint32_t sm = 0; sm < 20; ++sm) {
        const std::uint64_t r = f.ready(sm, 0, 0, l * 128, shared_t[sm], sm);
        shared_t[sm] = r + 1;
      }
    }
    std::uint64_t shared_max = 0;
    for (std::uint32_t sm = 0; sm < 20; ++sm)
      if (shared_t[sm] > shared_max) shared_max = shared_t[sm];
    std::uint64_t solo_t = 1000;
    for (std::uint64_t l = 0; l < 128; ++l) {
      const std::uint64_t r = f.ready(20, 0, 0, l * 128, solo_t, 20);
      solo_t = r + 1;
    }
    assert(shared_max >= 1000 + 20 * 128);
    assert(solo_t < 2450 && shared_max > solo_t + 1000);
  }
  // (q) Out-of-order future launch_stream request on same GPC does not
  // poison the GPC port for another warp requesting an already-ready line
  // at now (warp 1 arrives <= 710 + stream_l1 instead of waiting past 1858).
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 18; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 546;
    c.launch_stream = 3.75; c.gcc_cycles_per_line = 1.0; c.parallelism = 8;
    c.sm_gpc[0] = 1;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 546);
    const std::uint64_t far_r = f.ready(0, 0, 0, 350 * 128, 700, 0);
    assert(far_r >= 546 + 1312);
    const std::uint64_t near_r = f.ready(0, 0, 1, 10 * 128, 710, 1);
    assert(near_r <= 710 + 18);
  }
  // (r) No s.last_arrival channel poisoning: warp 8 (ch=0) jumping to
  // line 350 (launch_stream arrival 1858) at now=700 does NOT block
  // warp 0 (also ch=0) demanding settled launch_only line 34 at now=710
  // (arrives at 710 + stream_l2 = 759 instead of > 1858).
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 18; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 546;
    c.launch_stream = 3.75; c.gcc_cycles_per_line = 1.0; c.parallelism = 8;
    c.sm_gpc[0] = 1;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 546);
    const std::uint64_t far_r = f.ready(0, 0, 0, 350 * 128, 700, 8);
    assert(far_r >= 546 + 1312);
    const std::uint64_t near_r = f.ready(0, 0, 0, 34 * 128, 710, 0);
    assert(near_r == 710 + 49);
  }
  // (s) launch_only keeps fetch_jump v1 active on settled GCC-prefetched
  // lines for far jumps (> 2 lines / adjacent 256 B block), while +2-line
  // adjacent jumps and sequential streaming pay stream_l1.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 18; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 546;
    c.launch_stream = 3.75; c.parallelism = 8;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 546);
    // Line 4 was prefetched by line 0's sequential burst and is staged at 700;
    // stepping from line 4 (+2 -> line 6, adjacent 256 B block) hits launch_only
    // and pays stream_l1 (18), whereas jumping +6 -> line 12 pays stream_l2 (49).
    assert(f.ready(0, 0, 0, 4 * 128, 700, 0) == 700);
    const std::uint64_t adj_r = f.ready(0, 0, 0, 6 * 128, 700, 0);
    assert(adj_r == 700 + 18);
    const std::uint64_t jump6_r = f.ready(0, 0, 0, 12 * 128, 800, 0);
    assert(jump6_r == 800 + 49);
    const std::uint64_t jump_r = f.ready(0, 0, 0, 18 * 128, 950, 0);
    assert(jump_r >= 950 + 49);
    for (std::uint64_t l = 19; l <= 22; ++l)
      assert(f.ready(0, 0, 0, l * 128, 1100, 0) == 1100);
    const std::uint64_t seq_r = f.ready(0, 0, 0, 23 * 128, 1100, 0);
    assert(seq_r == 1100 + 18);
  }
  // (t) Multi-SM GCC port reservation: SM 0's future sequential prefetches
  // reserve at pl_avail rather than now, so SM 1's simultaneous demand at now
  // arrives <= now + stream_l1 + 2 instead of queuing behind SM 0's burst.
  {
    FetchConfig c;
    c.enabled = true; c.line_bytes = 128; c.prefetch_depth = 4;
    c.capacity_l0 = 32768; c.capacity_l1 = 114688; c.l0_ways = 4;
    c.stream_l1 = 18; c.stream_l2 = 49; c.stream_cold = 143;
    c.launch_prefetch = 65536; c.launch_first_line = 546;
    c.launch_stream = 3.75; c.gcc_cycles_per_line = 1.0; c.parallelism = 8;
    c.sm_gpc[0] = 0; c.sm_gpc[1] = 0;
    InstructionFetch f;
    f.configure(c);
    f.launch_prefetch(0, 0, 0, 0, 0);
    f.launch_prefetch(1, 0, 0, 0, 0);
    assert(f.ready(0, 0, 0, 0, 0, 0) == 546);
    assert(f.ready(1, 0, 0, 0, 0, 1) == 546);
    assert(f.ready(0, 0, 0, 20 * 128, 700, 0) == 700 + 49);
    const std::uint64_t sm1_r = f.ready(1, 0, 0, 1 * 128, 700, 1);
    assert(sm1_r <= 700 + 18 + 2);
  }
  std::puts("instruction_fetch_test ok");
  return 0;
}
