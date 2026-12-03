"""Polling-fold rules for one warp's dynamic record stream.

Ported from blackwellsim convert/fold.py + gsync._instruction_drops:
a PHASECHK run of same (object, parity) whose final sample reports ready
folds to the surviving ready poll when every gap instruction is
side-effect-free; a global-sync poll run (same address, value unchanged)
folds its no-op-reader repeats by the same gap rule extended with
``CCTL.*IVALL*`` and constant-bank loads.
"""
from __future__ import annotations

from .operand_facts import poll_barrier_word

_NO_SIDE_EFFECT = {
    "BRA", "BRX", "BSSY", "BSYNC", "NANOSLEEP", "VOTEU", "VOTE",
    "ISETP", "FSETP", "DSETP", "PLOP3", "LOP3", "SEL", "FSEL", "MOV",
    "UMOV", "IMAD", "IADD3", "VIADD", "PRMT", "FLO", "BREV", "POPC",
    "UPOPC", "S2R", "S2UR", "CS2R", "LEA", "ULEA", "UMUF", "SHF", "USHF",
    "I2I", "F2F", "R2UR", "NOP", "USCHED", "WARPSYNC", "YIELD",
    # uniform-datapath ALU (same side-effect class as the vector ones)
    "UIADD3", "UISETP", "ULOP3", "USEL", "UPRMT", "UIMAD", "UFLO",
}

_GSYNC_GAP_EXTRA = {"LDC", "ULDC", "LDCU"}


def poll_ready(rec) -> bool | None:
    if rec.after_ready is None:
        return None
    return (rec.after_ready & rec.exec_mask) == rec.exec_mask


def _r_value(rec, op: str):
    value = rec.ops.get(op)
    if value is None:
        return 0
    if isinstance(value, (tuple, list)):
        return int(value[0]) if value else 0
    return int(value)


def _poll_key(rec, row) -> tuple:
    addr = rec.mrefs[0][0] if rec.mrefs and rec.mrefs[0] else 0
    parity = 0
    for op in reversed(row.ops_layout):
        if op.startswith("R") and not op.startswith(("UR", "RANK")):
            parity = (_r_value(rec, op) >> 31) & 1
            break
    return (addr, parity)


def _is_syncs_nanosleep(row) -> bool:
    op = row.inst.opcode.split(".", 1)[0].upper()
    if op != "NANOSLEEP":
        return False
    return ("SYNCS" in row.opcode_text.upper()
            or "SYNCS" in row.inst.opcode.upper())


def _is_trywait_poll(row) -> bool:
    return ("TRYWAIT" in row.inst.opcode.upper()
            or "TRYWAIT" in row.opcode_text.upper())


def _is_diverged_syncs_sleep(rec, row, live_mask: int = 0xFFFFFFFF) -> bool:
    if not _is_syncs_nanosleep(row):
        return False
    mask = (getattr(rec, "active_mask", 0) or rec.exec_mask) & 0xFFFFFFFF
    return mask != 0 and (live_mask & ~mask) != 0


def _gap_free(opcode: str, root: str, gsync: bool) -> bool:
    if root in _NO_SIDE_EFFECT:
        return True
    if gsync:
        if root in _GSYNC_GAP_EXTRA:
            return True
        if root == "CCTL" and "IVALL" in opcode.upper().split(".")[1:]:
            return True
    return False


_ORIGIN_REACH = 64


def _wait_origins(records, static_of, polls, folded,
                  promoted_ready=None) -> dict:
    """placement v5 rule P'' (converter fact): for every ready poll S
    that is kept, the chain = the maximal run of failed polls directly
    in front of it in poll order addressing the same barrier word with
    the same parity; P1 = its first poll.  W = the first record behind
    P1 (at most 64 ahead, not behind S) whose wait mask holds P1's
    write barrier b; the search ends at a record that writes b.  S ->
    W's absolute code address."""
    promoted = promoted_ready or {}
    keys = [(poll_barrier_word(r, static_of(r)),
             _poll_key(r, static_of(r))[1]) for _i, r in polls]
    origins: dict = {}
    for n, (i, rec) in enumerate(polls):
        ready = poll_ready(rec) is True or i in promoted
        if not ready or i in folded:
            continue
        m = n
        while m > 0 and poll_ready(polls[m - 1][1]) is False \
                and keys[m - 1] == keys[n]:
            m -= 1
        if m == n:
            continue
        p1 = polls[m][0]
        first, own = static_of(records[p1]), static_of(rec)
        if any(
            k not in folded
            and static_of(records[k]).inst.opcode.split(".", 1)[0].upper()
            == "NANOSLEEP"
            for k in range(p1 + 1, i)
        ):
            continue
        wbar = first.inst.control.write_barrier
        if first.inst.pc == own.inst.pc or wbar >= 7:
            continue
        for k in range(p1 + 1, min(p1 + _ORIGIN_REACH, i) + 1):
            ctl = static_of(records[k]).inst.control
            if (ctl.wait_mask >> wbar) & 1:
                address = static_of(records[k]).inst.code_address
                if address is not None:
                    origins[i] = address
                break
            if ctl.write_barrier == wbar:
                break
    return origins


def fold_warp_ex(records, static_of) -> tuple[set, int, dict, dict, set]:
    """Extended fold_warp returning ``(folded, dropped, wait_origins,
    promoted_ready, pred_off_sleeps)`` for 4-instruction retry loop
    canonicalization (WP-1)."""
    live_masks = []
    cur_live = 0xFFFFFFFF
    for r in records:
        live_masks.append(cur_live)
        if static_of(r).inst.opcode.split(".", 1)[0].upper() == "EXIT":
            cur_live &= ~(r.exec_mask & 0xFFFFFFFF)
    folded: set = set()
    promoted_ready: dict = {}
    pred_off_sleeps: set = set()
    polls = [(i, r) for i, r in enumerate(records)
             if "PHASECHK" in static_of(r).inst.opcode.upper()]
    dropped = 0
    pos = 0
    while pos < len(polls):
        i0, first = polls[pos]
        key = _poll_key(first, static_of(first))
        if poll_ready(first) is not False:
            pos += 1
            continue
        run = [(i0, first)]
        j = pos + 1
        while j < len(polls) \
                and _poll_key(polls[j][1], static_of(polls[j][1])) == key \
                and poll_ready(polls[j][1]) is False:
            run.append(polls[j])
            j += 1
        if j >= len(polls) \
                or _poll_key(polls[j][1], static_of(polls[j][1])) != key \
                or poll_ready(polls[j][1]) is not True:
            pos = j
            continue
        end_pos = polls[j][0]
        # fold the maximal clean suffix of the run — scan gaps from
        # the ready poll backwards; stop at the first dirty gap
        seq = run + [polls[j]]
        start = None
        for q in range(len(seq) - 1, 0, -1):
            lo, hi = seq[q - 1][0], seq[q][0]
            clean = all(
                _gap_free(static_of(records[k]).opcode_text,
                          static_of(records[k]).inst.opcode
                          .split(".", 1)[0].upper(), False)
                for k in range(lo + 1, hi))
            if not clean:
                break
            start = q - 1
        fold_ok = start is not None
        if fold_ok:
            for posn, _r in run[start:]:
                folded.add(posn)
                dropped += 1
            folded.update(range(run[start][0] + 1, end_pos))
            kept_diverged_sleep = False
            for k in range(end_pos - 1, run[start][0], -1):
                if _is_diverged_syncs_sleep(records[k], static_of(records[k]),
                                            live_masks[k]):
                    folded.discard(k)
                    kept_diverged_sleep = True
                    break
            # WP-1: canonicalize 4-inst loop (TRYWAIT -> NANOSLEEP.SYNCS
            # -> non-TRYWAIT PHASECHK -> BRA) when phase completes during
            # sleep: keep TRYWAIT (promoted ready) + NANOSLEEP (pred-off
            # waiter) and fold the non-TRYWAIT PHASECHK so retry waits
            # book on NANOSLEEP.SYNCS instead of BRA (~99.5% on H100).
            if not kept_diverged_sleep and len(run) > start:
                end_row = static_of(records[end_pos])
                p_try, r_try = run[-1]
                try_row = static_of(r_try)
                wbar_try = try_row.inst.control.write_barrier
                wbar_end = end_row.inst.control.write_barrier
                if (not _is_trywait_poll(end_row)
                        and _is_trywait_poll(try_row)
                        and wbar_try < 7 and wbar_try == wbar_end):
                    k_sleep = next(
                        (k for k in range(p_try + 1, end_pos)
                         if _is_syncs_nanosleep(static_of(records[k]))
                         and (static_of(records[k]).inst.control.wait_mask
                              >> wbar_try) & 1),
                        None)
                    if k_sleep is not None:
                        folded.discard(p_try)
                        folded.discard(k_sleep)
                        folded.add(end_pos)
                        promoted_ready[p_try] = r_try.exec_mask
                        pred_off_sleeps.add(k_sleep)

        pos = j + 1 if fold_ok else j
    origins = _wait_origins(records, static_of, polls, folded, promoted_ready)
    return folded, dropped, origins, promoted_ready, pred_off_sleeps


def fold_warp(records, static_of) -> tuple[set, int, dict]:
    """records: per-warp DynRecord list in issue order.

    ``static_of(rec)`` -> StaticRow for the record's (function_id, idx).
    Returns (folded positions, dropped_poll_count, wait origins:
    kept ready poll position -> absolute code address, rule P'').
    """
    folded, dropped, origins, _pr, _po = fold_warp_ex(records, static_of)
    return folded, dropped, origins
