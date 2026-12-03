// Per-warp asynchronous operation groups (docs/en/design/engine.md).

#include "async_groups.hpp"

#include <algorithm>

namespace cyclescope {

AsyncGroups::LaneState& AsyncGroups::lane_of(int lane,
                                             std::uint32_t warp) {
  auto& v = lanes_[lane];
  if (warp >= v.size()) v.resize(warp + 1);
  return v[warp];
}

const AsyncGroups::LaneState* AsyncGroups::find(
    int lane, std::uint32_t warp) const {
  const auto& v = lanes_[lane];
  return warp < v.size() ? &v[warp] : nullptr;
}

void AsyncGroups::issue(int lane, std::uint32_t warp,
                        std::uint64_t completion, std::uint64_t bytes) {
  auto& l = lane_of(lane, warp);
  l.open_ops.push_back(completion);
  if (lane == kCpAsync) l.copies.push_back({completion, bytes});
}

std::uint64_t AsyncGroups::commit(int lane, std::uint32_t warp,
                                  std::uint64_t cycle) {
  auto& l = lane_of(lane, warp);
  std::uint64_t completion = cycle;
  for (std::uint64_t c : l.open_ops) completion = std::max(completion, c);
  l.committed.push_back(completion);
  l.open_ops.clear();
  l.first_issue = ~0ull;
  return completion;
}

std::uint64_t AsyncGroups::earliest_ready(
    int lane, std::uint32_t warp, std::uint64_t pending_allowed) const {
  const auto* l = find(lane, warp);
  std::uint64_t earliest = 0;
  if (l && l->committed.size() > pending_allowed) {
    const std::size_t must_done = l->committed.size() - pending_allowed;
    for (std::size_t i = 0; i < must_done; ++i)
      earliest = std::max(earliest, l->committed[i]);
  }
  return earliest;
}

bool AsyncGroups::wait_ready(int lane, std::uint32_t warp,
                             std::uint64_t pending_allowed,
                             std::uint64_t cycle,
                             std::uint64_t* earliest_ready) {
  const std::uint64_t earliest =
      this->earliest_ready(lane, warp, pending_allowed);
  if (earliest_ready) *earliest_ready = earliest;
  if (earliest > cycle) return false;
  auto& m = lane_of(lane, warp);
  while (m.committed.size() > pending_allowed) m.committed.pop_front();
  return true;
}

const std::vector<std::pair<std::uint64_t, std::uint64_t>>&
    AsyncGroups::copies_since_arrives(std::uint32_t warp) const {
  static const std::vector<std::pair<std::uint64_t, std::uint64_t>>
      empty;
  const auto* l = find(kCpAsync, warp);
  return l ? l->copies : empty;
}

void AsyncGroups::clear_copies(std::uint32_t warp) {
  lane_of(kCpAsync, warp).copies.clear();
}

std::uint64_t AsyncGroups::pending_groups(int lane, std::uint32_t warp,
                                          std::uint64_t cycle) const {
  const auto* l = find(lane, warp);
  if (!l) return 0;
  std::uint64_t n = 0;
  for (std::uint64_t c : l->committed)
    if (c > cycle) ++n;
  for (std::uint64_t c : l->open_ops)
    if (c > cycle) { ++n; break; }
  return n;
}

void AsyncGroups::bulk_issue(std::uint32_t warp, std::uint64_t completion,
                             std::uint64_t /*bytes*/) {
  if (warp >= bulk_open_.size()) bulk_open_.resize(warp + 1);
  bulk_open_[warp].push_back(completion);
}

std::uint64_t AsyncGroups::bulk_commit(std::uint32_t warp, std::uint32_t wg_id,
                                       std::uint64_t cycle) {
  if (warp >= bulk_open_.size() || bulk_open_[warp].empty()) return cycle;
  std::uint64_t completion = cycle;
  for (std::uint64_t c : bulk_open_[warp])
    completion = std::max(completion, c);
  bulk_open_[warp].clear();
  if (wg_id >= bulk_wg_committed_.size())
    bulk_wg_committed_.resize(wg_id + 1);
  bulk_wg_committed_[wg_id].push_back(BulkCommitted{completion, warp});
  return completion;
}

std::uint64_t AsyncGroups::bulk_earliest_ready(
    std::uint32_t wg_id, std::uint64_t pending_allowed,
    std::uint64_t cycle) const {
  if (wg_id >= bulk_wg_committed_.size()) return 0;
  const auto& q = bulk_wg_committed_[wg_id];
  std::size_t p = 0;
  while (p < q.size() && q[p].completion <= cycle) ++p;
  const std::size_t rem = q.size() - p;
  if (rem <= pending_allowed) return 0;
  const std::size_t must_done = rem - pending_allowed;
  std::uint64_t earliest = 0;
  for (std::size_t i = 0; i < must_done; ++i)
    earliest = std::max(earliest, q[p + i].completion);
  return earliest;
}

bool AsyncGroups::bulk_wait_ready(std::uint32_t wg_id,
                                  std::uint64_t pending_allowed,
                                  std::uint64_t cycle,
                                  std::uint64_t* earliest_ready) {
  if (wg_id < bulk_wg_committed_.size()) {
    auto& q = bulk_wg_committed_[wg_id];
    while (!q.empty() && q.front().completion <= cycle) q.pop_front();
  }
  const std::uint64_t earliest =
      bulk_earliest_ready(wg_id, pending_allowed, cycle);
  if (earliest_ready) *earliest_ready = earliest;
  return earliest <= cycle;
}

std::uint64_t AsyncGroups::drain_until(std::uint32_t warp) const {
  std::uint64_t until = 0;
  for (int lane = kBulk; lane <= kCpAsync; ++lane) {
    const auto* l = find(lane, warp);
    if (!l) continue;
    for (std::uint64_t c : l->open_ops) until = std::max(until, c);
    for (std::uint64_t c : l->committed) until = std::max(until, c);
  }
  if (warp < bulk_open_.size())
    for (std::uint64_t c : bulk_open_[warp]) until = std::max(until, c);
  return until;
}

std::uint64_t AsyncGroups::drain_until(std::uint32_t warp,
                                       std::uint32_t wg_id) const {
  std::uint64_t until = drain_until(warp);
  if (wg_id < bulk_wg_committed_.size())
    for (const auto& e : bulk_wg_committed_[wg_id])
      if (e.issuer_warp == warp)
        until = std::max(until, e.completion);
  return until;
}

std::uint64_t AsyncGroups::open_first_issue(int lane,
                                            std::uint32_t warp) const {
  const LaneState* l = find(lane, warp);
  return l ? l->first_issue : ~0ull;
}

void AsyncGroups::set_open_first_issue(int lane, std::uint32_t warp,
                                       std::uint64_t cycle) {
  lane_of(lane, warp).first_issue = cycle;
}

}  // namespace cyclescope
