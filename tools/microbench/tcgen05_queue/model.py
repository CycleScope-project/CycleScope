#!/usr/bin/env python3
"""Reference model of the tcgen05 command queue for one issuing warp.

Frozen with protocol-timing-v1.json; the engine implementation must give the
same per-command issue stalls.  Sequence letters:
M = MMA, O = block-scaled MMA, C = copy, B = commit.

    model.py <sequence> --cg 1|2 --beat <cycles> --op <operand-read cycles>
"""
from __future__ import annotations

import argparse
import math

PARAMS = dict(
    l1_depth=4,
    latency=dict(M=13.0, O=13.0, C=11.0, B=13.0),
    drain_single=dict(M=6.0, O=6.0, C=4.0, B=6.0),      # cta_group::1
    drain_pair=dict(M=7.0, O=8.0, C=4.0, B=5.0),        # cta_group::2
    l2_depth=2, l2_release=36.0,                        # cta_group::1
    pair_depth=15, pair_staging=2,                      # cta_group::2
    pair_release_mma=86.0, pair_release_mma_operand_ratio=0.75,
    pair_release_copy=40.0,
)


def ceil_cycle(v: float) -> int:
    return math.ceil(v - 1e-9)


def run(seq, cg, beat, op, copy_cycles=8.26, gaps=None, p=PARAMS):
    """Return [(arrive, issue, stall)] for each command of `seq`."""
    drain = p["drain_pair"] if cg == 2 else p["drain_single"]
    l1 = []                     # (kind, issue cycle)
    last_dep = -1e18
    l2 = []                     # cta_group::1 slot release cycles
    op_free = pipe = path = 0.0
    pair = []                   # cta_group::2 slot release cycles
    events = 0                  # releases seen in the current busy period
    last_start = 0.0

    def depart_cycle():
        """Cycle at which the L1 head leaves: its own timer, then a free
        slot of the queue behind the L1."""
        kind, issued = l1[0]
        t = ceil_cycle(max(issued + p["latency"][kind],
                           last_dep + drain[kind]))
        while True:
            if cg == 1:
                held = [r for r in l2 if r > t]
                if len(held) < p["l2_depth"]:
                    return t
            else:
                seen = events + sum(1 for r in pair if r <= t)
                held = [r for r in pair if r > t]
                cap = p["pair_depth"] + min(max(seen - 1, 0),
                                            p["pair_staging"])
                if len(held) < cap:
                    return t
            t = min(held)

    def drain_l1(now):
        """Process every L1 departure due by `now`, each at its own cycle."""
        nonlocal last_dep, op_free, pipe, path, events, last_start
        while l1:
            at = depart_cycle()
            if at > now:
                return at
            kind, _ = l1.pop(0)
            last_dep = at
            if cg == 1:
                l2[:] = [r for r in l2 if r > at]
            else:
                events += sum(1 for r in pair if r <= at)
                pair[:] = [r for r in pair if r > at]
            if kind in "MO":
                start = max(at, pipe, path)
                pipe, path = start + beat, start + op
                if cg == 1:
                    op_start = max(at, op_free)
                    op_free = op_start + op
                    release = ceil_cycle(op_start + min(p["l2_release"], op))
                    if release > at:
                        l2.append(release)
                else:
                    if not pair:
                        events = 0
                    pair.append(ceil_cycle(
                        start + p["pair_release_mma"] +
                        p["pair_release_mma_operand_ratio"] * op))
                    last_start = max(last_start, start)
            elif kind == "C":
                start = max(at, path)
                path = start + copy_cycles
                if cg == 1:
                    op_start = max(at, op_free)
                    op_free = op_start + copy_cycles
                    release = ceil_cycle(op_free)
                    if release > at:
                        l2.append(release)
                else:
                    if not pair:
                        events = 0
                    pair.append(ceil_cycle(start + p["pair_release_copy"]))
                    last_start = max(last_start, start)
            elif cg == 2:
                start = max(at, last_start)
                if start > at:
                    if not pair:
                        events = 0
                    pair.append(ceil_cycle(start))
        return None

    out = []
    t = 0
    for k, kind in enumerate(seq):
        arrive = t + (gaps[k] if gaps else 0)
        now = arrive
        while True:
            nxt = drain_l1(now)
            if len(l1) < p["l1_depth"]:
                break
            now = max(now + 1, nxt if nxt else now + 1)
        l1.append((kind, now))
        drain_l1(now)
        out.append((arrive, now, now - arrive))
        t = now + 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("--cg", type=int, default=2)
    ap.add_argument("--beat", type=float, required=True)
    ap.add_argument("--op", type=float, required=True)
    ap.add_argument("--copy", type=float, default=8.26)
    a = ap.parse_args()
    rows = run(list(a.sequence), a.cg, a.beat, a.op, a.copy)
    for i, (arrive, issue, stall) in enumerate(rows, 1):
        print(f"{i}\t{a.sequence[i - 1]}\t{arrive}\t{issue}\t{stall}")
    print(f"total\t{sum(r[2] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
