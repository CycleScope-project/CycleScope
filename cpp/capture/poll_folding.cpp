#include "capture/poll_folding.hpp"
#include "capture/operand_facts.hpp"

#include <algorithm>
#include <optional>
#include <string>

namespace cyclescope_convert::capture {
namespace {

const std::set<std::string> kNoSideEffect = {
    "BRA", "BRX", "BSSY", "BSYNC", "NANOSLEEP", "VOTEU", "VOTE",
    "ISETP", "FSETP", "DSETP", "PLOP3", "LOP3", "SEL", "FSEL", "MOV",
    "UMOV", "IMAD", "IADD3", "VIADD", "PRMT", "FLO", "BREV", "POPC",
    "UPOPC", "S2R", "S2UR", "CS2R", "LEA", "ULEA", "UMUF", "SHF", "USHF",
    "I2I", "F2F", "R2UR", "NOP", "USCHED", "WARPSYNC", "YIELD",
    "UIADD3", "UISETP", "ULOP3", "USEL", "UPRMT", "UIMAD", "UFLO",
};
const std::set<std::string> kGsyncGapExtra = {"LDC", "ULDC", "LDCU"};

std::optional<bool> poll_ready(const DynRecord &rec) {
  if (!rec.has_after_ready) return std::nullopt;
  return (rec.after_ready & rec.exec_mask) == rec.exec_mask;
}

std::int64_t r_value(const DynRecord &rec, const std::string &op) {
  const auto it = rec.ops.find(op);
  if (it == rec.ops.end() || it->second.empty()) return 0;
  return it->second[0];
}

std::pair<std::uint64_t, int> poll_key(const DynRecord &rec,
                                       const StaticRow &row) {
  const std::uint64_t addr =
      (!rec.mrefs.empty() && !rec.mrefs[0].empty()) ? rec.mrefs[0][0] : 0;
  int parity = 0;
  for (auto it = row.ops_layout.rbegin();
       it != row.ops_layout.rend(); ++it) {
    const std::string &op = *it;
    if (op.size() && op[0] == 'R' && op.rfind("UR", 0) != 0 &&
        op.rfind("RANK", 0) != 0) {
      parity = int((static_cast<std::uint64_t>(r_value(rec, op)) >> 31) & 1);
      break;
    }
  }
  return {addr, parity};
}

bool gap_free(const std::string &opcode, const std::string &root,
              bool gsync) {
  if (kNoSideEffect.count(root)) return true;
  if (gsync) {
    if (kGsyncGapExtra.count(root)) return true;
    if (root == "CCTL") {
      const std::string up = opcode;
      std::size_t dot = up.find('.');
      if (dot != std::string::npos &&
          up.find("IVALL", dot) != std::string::npos)
        return true;
    }
  }
  return false;
}

std::string root_of(const std::string &opcode) {
  std::string t = opcode;
  const auto dot = t.find('.');
  if (dot != std::string::npos) t = t.substr(0, dot);
  for (auto &c : t) c = static_cast<char>(std::toupper(c));
  return t;
}
std::string upper(std::string s) {
  for (auto &c : s) c = static_cast<char>(std::toupper(c));
  return s;
}

bool is_syncs_nanosleep(const StaticRow &row) {
  if (root_of(row.inst.opcode) != "NANOSLEEP") return false;
  return upper(row.opcode_text).find("SYNCS") != std::string::npos ||
         upper(row.inst.opcode).find("SYNCS") != std::string::npos;
}

bool is_trywait_poll(const StaticRow &row) {
  return upper(row.inst.opcode).find("TRYWAIT") != std::string::npos ||
         upper(row.opcode_text).find("TRYWAIT") != std::string::npos;
}

bool is_diverged_syncs_sleep(const DynRecord &rec, const StaticRow &row,
                             std::uint32_t live_mask) {
  if (!is_syncs_nanosleep(row)) return false;
  const std::uint32_t mask = rec.active_mask ? rec.active_mask : rec.exec_mask;
  return mask != 0 && (live_mask & ~mask) != 0;
}

}  // namespace

// placement v5 rule P'' (converter fact): for every kept ready poll S
// the chain = the maximal run of failed polls directly in front of it
// in poll order addressing the same barrier word with the same parity;
// P1 = its first poll; W = the first record behind P1 (at most 64
// ahead, not behind S) whose wait mask holds P1's write barrier b, the
// search ending at a record that writes b; S -> W's absolute code
// address
constexpr int kOriginReach = 64;

std::map<int, std::uint64_t> wait_origins(
    const std::vector<DynRecord> &records, const StaticOf &static_of,
    const std::vector<int> &polls, const std::set<int> &folded,
    const std::map<int, std::uint32_t> &promoted_ready) {
  std::map<int, std::uint64_t> out;
  std::vector<std::pair<std::optional<std::int64_t>, int>> keys;
  keys.reserve(polls.size());
  for (const int i : polls) {
    const StaticRow &row = *static_of(records[i]);
    keys.emplace_back(poll_barrier_word(records[i], row),
                      poll_key(records[i], row).second);
  }
  for (std::size_t n = 0; n < polls.size(); ++n) {
    const int i = polls[n];
    const bool ready = poll_ready(records[i]) == true ||
                       promoted_ready.count(i) != 0;
    if (!ready || folded.count(i)) continue;
    std::size_t m = n;
    while (m > 0 && poll_ready(records[polls[m - 1]]) == false &&
           keys[m - 1] == keys[n])
      --m;
    if (m == n) continue;
    const int p1 = polls[m];
    bool has_kept_nanosleep = false;
    for (int k = p1 + 1; k < i; ++k) {
      if (!folded.count(k) &&
          root_of(static_of(records[k])->inst.opcode) == "NANOSLEEP") {
        has_kept_nanosleep = true;
        break;
      }
    }
    if (has_kept_nanosleep) continue;
    const StaticRow &first = *static_of(records[p1]);
    const StaticRow &own = *static_of(records[i]);
    const int wbar = (first.inst.packed_ctrl >> 9) & 0xF;
    if (first.inst.pc == own.inst.pc || wbar >= 7) continue;
    for (int k = p1 + 1; k <= std::min(p1 + kOriginReach, i); ++k) {
      const StaticRow &row = *static_of(records[k]);
      if ((row.inst.wait_mask >> wbar) & 1) {
        if (row.inst.code_address)
          out[i] = row.inst.code_address;
        break;
      }
      if (((row.inst.packed_ctrl >> 9) & 0xF) == wbar) break;
    }
  }
  return out;
}

FoldResult fold_warp(const std::vector<DynRecord> &records,
                     const StaticOf &static_of) {
  FoldResult out;
  std::vector<std::uint32_t> live_masks(records.size());
  std::uint32_t cur_live = 0xFFFFFFFFu;
  for (std::size_t idx = 0; idx < records.size(); ++idx) {
    live_masks[idx] = cur_live;
    if (root_of(static_of(records[idx])->inst.opcode) == "EXIT")
      cur_live &= ~records[idx].exec_mask;
  }
  std::set<int> &folded = out.folded;
  std::vector<int> polls;
  for (int i = 0; i < int(records.size()); ++i)
    if (upper(static_of(records[i])->inst.opcode).find("PHASECHK") !=
        std::string::npos)
      polls.push_back(i);
  int &dropped = out.dropped;
  std::size_t pos = 0;
  while (pos < polls.size()) {
    const int i0 = polls[pos];
    const auto key = poll_key(records[i0], *static_of(records[i0]));
    if (poll_ready(records[i0]) != false) { ++pos; continue; }
    std::vector<int> run{i0};
    std::size_t j = pos + 1;
    while (j < polls.size() &&
           poll_key(records[polls[j]], *static_of(records[polls[j]])) ==
               key &&
           poll_ready(records[polls[j]]) == false) {
      run.push_back(polls[j]);
      ++j;
    }
    const auto ready_next =
        j < polls.size() &&
        poll_key(records[polls[j]], *static_of(records[polls[j]])) == key &&
        poll_ready(records[polls[j]]) == true;
    if (!ready_next) { pos = j; continue; }
    const int end_pos = polls[j];
    // maximal clean suffix: scan gaps backwards from the ready poll
    std::vector<int> seq = run;
    seq.push_back(polls[j]);
    int start = -1;
    for (int q = int(seq.size()) - 1; q > 0; --q) {
      bool clean = true;
      for (int k = seq[q - 1] + 1; k < seq[q]; ++k) {
        const auto *sr = static_of(records[k]);
        if (!gap_free(sr->opcode_text, root_of(sr->inst.opcode), false)) {
          clean = false;
          break;
        }
      }
      if (!clean) break;
      start = q - 1;
    }
    const bool fold_ok = start >= 0;
    if (fold_ok) {
      for (std::size_t u = start; u < run.size(); ++u) {
        folded.insert(run[u]);
        ++dropped;
      }
      for (int k = run[start] + 1; k < end_pos; ++k) folded.insert(k);
      bool kept_diverged_sleep = false;
      for (int k = end_pos - 1; k > run[start]; --k) {
        if (is_diverged_syncs_sleep(records[k], *static_of(records[k]),
                                    live_masks[k])) {
          folded.erase(k);
          kept_diverged_sleep = true;
          break;
        }
      }
      // WP-1: canonicalize 4-inst loop (TRYWAIT -> NANOSLEEP.SYNCS
      // -> non-TRYWAIT PHASECHK -> BRA) when phase completes during
      // sleep: keep TRYWAIT (promoted ready) + NANOSLEEP (pred-off
      // waiter) and fold the non-TRYWAIT PHASECHK so retry waits
      // book on NANOSLEEP.SYNCS instead of BRA (~99.5% on H100).
      if (!kept_diverged_sleep && run.size() > std::size_t(start)) {
        const StaticRow &end_row = *static_of(records[end_pos]);
        const int p_try = run.back();
        const StaticRow &try_row = *static_of(records[p_try]);
        const int wbar_try = (try_row.inst.packed_ctrl >> 9) & 0xF;
        const int wbar_end = (end_row.inst.packed_ctrl >> 9) & 0xF;
        if (!is_trywait_poll(end_row) && is_trywait_poll(try_row) &&
            wbar_try < 7 && wbar_try == wbar_end) {
          for (int k = p_try + 1; k < end_pos; ++k) {
            const StaticRow &kr = *static_of(records[k]);
            if (is_syncs_nanosleep(kr) &&
                ((kr.inst.wait_mask >> wbar_try) & 1) != 0) {
              folded.erase(p_try);
              folded.erase(k);
              folded.insert(end_pos);
              out.promoted_ready[p_try] = records[p_try].exec_mask;
              out.pred_off_sleeps.insert(k);
              break;
            }
          }
        }
      }
    }
    pos = fold_ok ? j + 1 : j;
  }
  out.wait_origin =
      wait_origins(records, static_of, polls, folded, out.promoted_ready);
  return out;
}

}  // namespace cyclescope_convert::capture
