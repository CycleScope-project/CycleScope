#include "instruction_fetch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cyclescope {

void InstructionFetch::Lru::touch(std::uint64_t l) {
  auto it = pos.find(l);
  if (it == pos.end()) return;
  order.splice(order.end(), order, it->second);
}
void InstructionFetch::Lru::insert(std::uint64_t l) {
  if (pos.count(l)) { touch(l); return; }
  order.push_back(l);
  pos.emplace(l, std::prev(order.end()));
  while (cap && order.size() > cap) {
    pos.erase(order.front());
    order.pop_front();
  }
}

void InstructionFetch::configure(FetchConfig c) {
  cfg_ = c;
  // one field set for both devices (ifetch protocol): per-level
  // stream cadences, no separate demand head latency
  if (!cfg_.prefetch_depth) cfg_.prefetch_depth = 4;
  if (!cfg_.parallelism) cfg_.parallelism = 1;
  streams_[0] = cfg_.stream_l1;
  streams_[1] = cfg_.stream_l2;
  streams_[2] = cfg_.stream_cold;
  sms_.clear();
  warps_.clear();
  gpc_port_busy_.clear();
  l0_hits = l1_lines = l2_lines = cold_lines = staged_hits = 0;
}

std::uint64_t InstructionFetch::reserve_gcc(std::uint32_t sm,
                                            std::uint64_t req_t,
                                            std::uint64_t now) {
  const double dur = cfg_.gcc_cycles_per_line;
  if (dur <= 0.0) return 0;
  auto& busy = gpc_port_busy_[gpc_of(sm)];
  const double now_d = static_cast<double>(now);
  std::size_t prune = 0;
  while (prune < busy.size() && busy[prune].second <= now_d + 1e-9) ++prune;
  if (prune > 0)
    busy.erase(busy.begin(), busy.begin() + static_cast<std::ptrdiff_t>(prune));

  double start = static_cast<double>(req_t);
  std::size_t idx = 0;
  while (idx < busy.size() && busy[idx].second <= start + 1e-9) ++idx;
  while (idx < busy.size() && busy[idx].first < start + dur - 1e-9) {
    start = busy[idx].second;
    ++idx;
  }
  const double end = start + dur;
  const bool merge_prev = idx > 0 && busy[idx - 1].second >= start - 1e-9;
  const bool merge_next = idx < busy.size() && busy[idx].first <= end + 1e-9;
  if (merge_prev && merge_next) {
    busy[idx - 1].second =
        std::max(busy[idx - 1].second, std::max(end, busy[idx].second));
    busy.erase(busy.begin() + static_cast<std::ptrdiff_t>(idx));
  } else if (merge_prev) {
    busy[idx - 1].second = std::max(busy[idx - 1].second, end);
  } else if (merge_next) {
    busy[idx].first = std::min(busy[idx].first, start);
    busy[idx].second = std::max(busy[idx].second, end);
  } else {
    busy.insert(busy.begin() + static_cast<std::ptrdiff_t>(idx), {start, end});
  }
  return static_cast<std::uint64_t>(std::ceil(start - 1e-9)) + stream(0);
}

void InstructionFetch::ensure_sm(std::uint32_t sm) {
  if (!cfg_.enabled) return;
  if (sms_.size() <= sm) {
    sms_.resize(sm + 1);
    for (auto& s : sms_)
      if (s.l0.empty()) {
        s.l0.resize(cfg_.sharing ? 4 : 1);
        const std::uint64_t cap_lines = cfg_.capacity_l0 / cfg_.line_bytes;
        const std::uint64_t sets =
            cfg_.l0_ways && cap_lines ? cap_lines / cfg_.l0_ways : 1;
        for (auto& o : s.l0) {
          o.resize(sets ? sets : 1);
          for (auto& l : o)
            l.cap = cfg_.l0_ways && cap_lines ? cfg_.l0_ways : cap_lines;
        }
        s.l1.cap = cfg_.capacity_l1 / cfg_.line_bytes;
        s.last_arrival.assign(
            3, std::vector<std::uint64_t>(cfg_.parallelism, 0));
      }
  }
}

void InstructionFetch::settle(Sm& s, std::uint64_t now) {
  for (auto it = s.inflight.begin(); it != s.inflight.end();) {
    if (it->second.arrival > now) { ++it; continue; }
    const std::uint64_t line = it->first;
    if (it->second.sequential) {
      // sequential prefetch arrival: parks in the staging set
      // (L1-resident); enters the L0 only when demanded
      s.staged.insert(line);
      s.launch_only.erase(line);
    } else if (!it->second.prefetch_only) {
      // demand fetch (or a sequential line claimed by a demand):
      // lands in its L0
      l0(s, it->second.smsp, line).insert(line);
      s.launch_only.erase(line);
    } else if (cfg_.launch_stream > 0.0 && !s.l1.has(line)) {
      s.launch_only.insert(line);
    }
    // launch prefetch stays L1 + l2code; every filled line is also
    // L1/l2code-resident
    s.l1.insert(line);
    s.l2code.insert(line);
    it = s.inflight.erase(it);
  }
}

void InstructionFetch::launch_prefetch(std::uint32_t sm,
                                       std::uint32_t smsp,
                                       std::uint32_t channel,
                                       std::uint64_t code_addr,
                                       std::uint64_t now) {
  if (!cfg_.enabled) return;
  ensure_sm(sm);
  auto& s = sms_[sm];
  (void)channel;
  const std::uint64_t first = code_addr / cfg_.line_bytes;
  // launch prefetch: line j arrives at entry + (j+1)*stream_l1 as
  // prefetch_only and does NOT advance any channel's last_arrival;
  // with launch_first_line (kernel_boundary K3) the first line pays
  // the measured cold latency and the chain streams from that arrival
  const std::uint64_t n = cfg_.launch_prefetch / cfg_.line_bytes;
  for (std::uint64_t j = 0; j < n; ++j) {
    const std::uint64_t line = first + j;
    if (s.inflight.count(line) || s.l2code.count(line)) continue;
    const std::uint64_t step =
        cfg_.launch_stream > 0.0
            ? static_cast<std::uint64_t>(
                  std::llround((cfg_.launch_first_line ? j : (j + 1)) *
                               cfg_.launch_stream))
            : (cfg_.launch_first_line ? j : (j + 1)) * cfg_.stream_l1;
    const std::uint64_t arrival =
        cfg_.launch_first_line ? now + cfg_.launch_first_line + step
                               : now + step;
    s.inflight.emplace(line, Inflight{arrival, true, false, smsp});
    if (j == 0) {
      s.launch_head_arrival = arrival;
      s.launch_head_line = line;
      s.has_launch_head = true;
    }
  }
}

std::uint64_t InstructionFetch::ready(std::uint32_t sm,
                                      std::uint32_t smsp,
                                      std::uint32_t channel,
                                      std::uint64_t code_addr,
                                      std::uint64_t now,
                                      std::uint32_t warp) {
  ensure_sm(sm);
  auto& s = sms_[sm];
  settle(s, now);
  const std::uint64_t line = code_addr / cfg_.line_bytes;
  const std::uint32_t ch = channel % cfg_.parallelism;
  if (warps_.size() <= warp) warps_.resize(std::size_t(warp) + 1);
  auto& wf = warps_[warp];
  const std::int64_t prev_front = wf.front;
  const bool is_jump =
      prev_front >= 0 && line != static_cast<std::uint64_t>(prev_front) &&
      line != static_cast<std::uint64_t>(prev_front) + 1;
  wf.front = static_cast<std::int64_t>(line);
  if (l0(s, smsp, line).has(line)) {
    l0(s, smsp, line).touch(line);
    ++l0_hits;
    return now;
  }
  // an arrived sequential-prefetch line is free: it moves into the L0
  if (s.staged.erase(line)) {
    l0(s, smsp, line).insert(line);
    ++staged_hits;
    return now;
  }
  // a demand on an inflight non-prefetch line claims it for the L0
  auto it = s.inflight.find(line);
  if (it != s.inflight.end() && !it->second.prefetch_only) {
    it->second.sequential = false;
    it->second.smsp = smsp;
    return it->second.arrival;
  }
  // level of a line: an inflight launch-prefetch line counts as
  // L1-resident (the launch window streams at the L1 cadence)
  auto level_of = [&](std::uint64_t l, const Inflight* v) {
    if (v != nullptr) return 0;
    if (s.l1.has(l)) return 0;
    return s.l2code.count(l) ? 1 : 2;
  };
  const Inflight* pv0 =
      it != s.inflight.end() ? &it->second : nullptr;
  const int level = level_of(line, pv0);
  if (level == 0) ++l1_lines;
  else if (level == 1) ++l2_lines;
  else ++cold_lines;
  std::uint32_t eff_ch = ch;
  if (is_jump && prev_front >= 0) {
    auto cit = s.line_ch.find(static_cast<std::uint64_t>(prev_front));
    if (cit != s.line_ch.end() && cit->second.busy_until > now &&
        s.last_arrival[level][cit->second.ch] > now)
      eff_ch = cit->second.ch;
  }
  const bool use_gcc_fetch =
      cfg_.launch_stream > 0.0 || cfg_.gcc_cycles_per_line > 0.0;
  const bool is_launch_head =
      use_gcc_fetch && s.has_launch_head && line == s.launch_head_line &&
      pv0 != nullptr && pv0->prefetch_only &&
      pv0->arrival == s.launch_head_arrival;
  std::uint64_t arrival = 0;
  bool wait_launch = false;
  if (is_launch_head) {
    arrival = std::max(now, s.launch_head_arrival);
    it->second = Inflight{arrival, false, false, smsp};
    s.launch_only.erase(line);
  } else {
    // demand miss: wait at least for GCC launch-stream arrival when
    // hitting an inflight launch_prefetch line (if launch_stream > 0),
    // then pay stream latency and per-GPC GCC port time without
    // poisoning SM-shared channel state on future launch-stream waits.
    wait_launch = cfg_.launch_stream > 0.0 && pv0 != nullptr &&
                  pv0->prefetch_only && pv0->arrival > now;
    std::uint64_t req_t = wait_launch ? pv0->arrival : now;
    if (cfg_.launch_first_line && req_t < s.launch_head_arrival)
      req_t = s.launch_head_arrival;
    arrival = (wait_launch ? req_t
                           : std::max(req_t, s.last_arrival[level][eff_ch])) +
              stream(level);
    // fetch_jump v1 (6A-B): a non-sequential jump into a launch-window
    // line settled only via GCC (or still inflight) pays at least the L2
    // cadence (not an L1 slot) unless the launch chain already arrives sooner.
    const bool is_far_jump =
        prev_front >= 0 &&
        (line < static_cast<std::uint64_t>(prev_front) ||
         line > static_cast<std::uint64_t>(prev_front) + 2);
    const bool launch_unclaimed =
        (pv0 != nullptr && !s.l1.has(line)) ||
        (cfg_.launch_stream > 0.0 && s.launch_only.count(line) > 0);
    const bool jump_triggers_l2 =
        cfg_.launch_stream > 0.0 ? is_far_jump : is_jump;
    if (jump_triggers_l2 && launch_unclaimed && stream(1) > 0)
      arrival = std::max(arrival, now + stream(1));
    // K3: until the launch chain's head line lands, no demand on this
    // SM can arrive earlier; the chain's later lines keep the original
    // "chain first wins" comparison when launch_stream == 0.
    if (cfg_.launch_first_line && arrival < s.launch_head_arrival)
      arrival = s.launch_head_arrival;
    if (cfg_.gcc_cycles_per_line > 0.0)
      arrival = std::max(arrival, reserve_gcc(sm, req_t, now));
    if (cfg_.launch_stream == 0.0 && pv0 != nullptr &&
        pv0->arrival <= arrival) {
      // the launch-prefetch chain gets there first: take its arrival
      // and land the line in the L0 without spending a channel slot
      arrival = pv0->arrival;
      it->second = Inflight{arrival, false, false, smsp};
    } else {
      if (!wait_launch) {
        s.last_arrival[level][eff_ch] =
            std::max(s.last_arrival[level][eff_ch], arrival);
      }
      s.inflight[line] = Inflight{arrival, false, false, smsp};
      s.launch_only.erase(line);
    }
  }
  std::vector<std::uint64_t> burst_lines{line};
  // sequential prefetch: subsequent lines at their own stream level,
  // skipping lines already in L0/staged or claimed by a demand;
  // arrivals park in `staged`, not the L0
  std::uint64_t prev = arrival;
  for (std::uint64_t i = 1; i <= cfg_.prefetch_depth; ++i) {
    const std::uint64_t pl = line + i;
    if (l0(s, smsp, pl).has(pl) || s.staged.count(pl)) continue;
    auto pit = s.inflight.find(pl);
    if (pit != s.inflight.end() && !pit->second.prefetch_only) continue;
    const Inflight* pv =
        pit != s.inflight.end() ? &pit->second : nullptr;
    const int lv = level_of(pl, pv);
    const bool pl_future_launch = cfg_.launch_stream > 0.0 && pv != nullptr &&
                                  pv->prefetch_only && pv->arrival > now;
    std::uint64_t pl_req_t = pl_future_launch ? pv->arrival : now;
    if (cfg_.launch_first_line && pl_req_t < s.launch_head_arrival)
      pl_req_t = s.launch_head_arrival;
    const bool pl_wait_launch = wait_launch || pl_future_launch;
    const std::uint64_t pl_avail = std::max(pl_req_t, prev);
    std::uint64_t a = pl_avail + stream(lv);
    if (cfg_.gcc_cycles_per_line > 0.0)
      a = std::max(a, reserve_gcc(sm, pl_avail, now));
    if (cfg_.launch_stream == 0.0 && pv != nullptr && pv->arrival <= a) {
      // the launch chain beats the slot: mark it sequential so its
      // arrival parks in staged instead of the L0
      pit->second = Inflight{pv->arrival, false, true, smsp};
      burst_lines.push_back(pl);
      prev = pv->arrival;
      continue;
    }
    s.inflight[pl] = Inflight{a, false, true, smsp};
    s.launch_only.erase(pl);
    if (!pl_wait_launch) {
      s.last_arrival[lv][eff_ch] = std::max(s.last_arrival[lv][eff_ch], a);
    }
    burst_lines.push_back(pl);
    prev = a;
  }
  for (const std::uint64_t bl : burst_lines)
    s.line_ch[bl] = Sm::LineStream{eff_ch, prev};
  return arrival;
}

}  // namespace cyclescope
