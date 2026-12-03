"""poll_folding.fold_warp: maximal clean suffix + U* gap whitelist."""
from types import SimpleNamespace

from cyclescope.convert.poll_folding import fold_warp, fold_warp_ex


def _rec(opcode, after_ready=None, mrefs=((0x1000, 32),), ops=None,
         active_mask=0xFFFFFFFF, exec_mask=0xFFFFFFFF):
    return SimpleNamespace(
        after_ready=after_ready, active_mask=active_mask, exec_mask=exec_mask,
        mrefs=list(mrefs), ops=ops or {})


def _static(opcode, pc=0, wbar=7, wait=0):
    control = SimpleNamespace(write_barrier=wbar, wait_mask=wait)
    inst = SimpleNamespace(opcode=opcode, pc=pc, code_address=0x7000 + pc,
                           control=control)
    return SimpleNamespace(inst=inst, opcode_text=opcode,
                           operands_text="", ops_layout=[])


def _run(opcodes):
    records = [_rec(op) for op in opcodes]
    return records, lambda r: _static(
        r._op if hasattr(r, "_op") else r._opcode)


def make(opcodes, after, pcs=None, wbars=None, waits=None):
    """records: opcode list; after: per-record after_ready or None;
    pcs / wbars / waits: optional per-record static pc, write barrier,
    wait mask."""
    recs = []
    for op, a in zip(opcodes, after):
        r = _rec(op, after_ready=a)
        r._opcode = op
        recs.append(r)
    st = {id(r): _static(r._opcode,
                         pcs[i] if pcs else 16 * i,
                         wbars[i] if wbars else 7,
                         waits[i] if waits else 0)
          for i, r in enumerate(recs)}
    return recs, lambda r: st[id(r)]


def test_dirty_prefix_only_folds_suffix():
    # [PHASECHK fail, IABS dirty, PHASECHK fail, ULOP3, PHASECHK fail,
    #  PHASECHK ready] -> only the clean suffix folds
    ops = ["SYNCS.PHASECHK", "IABS", "SYNCS.PHASECHK", "ULOP3",
           "SYNCS.PHASECHK", "SYNCS.PHASECHK"]
    after = [0, None, 0, None, 0, 0xFFFFFFFF]
    recs, st = make(ops, after)
    folded, dropped, _origins = fold_warp(recs, st)
    assert 0 not in folded          # dirty prefix kept
    assert 2 in folded and 4 in folded   # clean suffix folded
    assert dropped == 2


def test_u_alu_gap_is_clean():
    ops = ["SYNCS.PHASECHK", "UIADD3", "SYNCS.PHASECHK",
           "SYNCS.PHASECHK"]
    after = [0, None, 0, 0xFFFFFFFF]
    recs, st = make(ops, after)
    folded, dropped, _origins = fold_warp(recs, st)
    assert dropped == 2
    assert 0 in folded and 2 in folded and 1 in folded


def test_fully_clean_run_folds_all():
    ops = ["SYNCS.PHASECHK", "NANOSLEEP", "SYNCS.PHASECHK",
           "SYNCS.PHASECHK"]
    after = [0, None, 0, 0xFFFFFFFF]
    recs, st = make(ops, after)
    folded, dropped, _origins = fold_warp(recs, st)
    assert dropped == 2


POLL = "SYNCS.PHASECHK.TRANS64.TRYWAIT"
READY = 0xFFFFFFFF


def mk(specs):
    """specs: dicts with op, pc, ready (None / 0 / 1), wbar, wait,
    text (operands_text), ops (captured registers), mref."""
    recs, rows = [], {}
    for sp in specs:
        ready = sp.get("ready")
        r = SimpleNamespace(
            after_ready=None if ready is None else (READY if ready else 0),
            exec_mask=0xFFFFFFFF, ops=dict(sp.get("ops", {})),
            mrefs=[[sp.get("mref", 0x1000), 32]])
        c = SimpleNamespace(write_barrier=sp.get("wbar", 7),
                            wait_mask=sp.get("wait", 0))
        rows[id(r)] = SimpleNamespace(
            inst=SimpleNamespace(opcode=sp["op"], pc=sp["pc"], control=c,
                                 code_address=0x7000 + sp["pc"]),
            opcode_text=sp["op"], operands_text=sp.get("text", ""),
            ops_layout=["R2"])
        recs.append(r)
    return recs, lambda r: rows[id(r)]


def P(pc, ready, wbar=0, **kw):
    return dict(op=POLL, pc=pc, ready=ready, wbar=wbar, **kw)


def X(op, pc, **kw):
    return dict(op=op, pc=pc, **kw)


def test_origin_same_address_none():
    # (i) same-address retry: folded as today, no origin
    recs, st = mk([P(0x100, 0), X("BRA", 0x110, wait=1), P(0x100, 0),
                   X("BRA", 0x110, wait=1), P(0x100, 1)])
    folded, dropped, origins = fold_warp(recs, st)
    assert folded == {0, 1, 2, 3} and dropped == 2 and origins == {}


def test_origin_pollcute_layout():
    # (ii) inline TRYWAIT (barrier 0), ISETP, @P0 BRA (wait 0x1), loop
    recs, st = mk([P(0x100, 0), X("ISETP", 0x110), X("BRA", 0x120, wait=1),
                   P(0x200, 0), X("NANOSLEEP", 0x210), P(0x200, 1)])
    folded, dropped, origins = fold_warp(recs, st)
    assert folded == {0, 1, 2, 3, 4} and dropped == 2
    assert origins == {5: 0x7000 + 0x120}


def test_origin_reach_64():
    # (iii) reader 10, 24, and 64 behind the inline poll; (iv) 65 behind (WP-1)
    for behind, want in ((10, True), (24, True), (64, True), (65, False)):
        specs = [P(0x100, 0)]
        specs += [X("SHF", 0x110 + 16 * n) for n in range(behind - 1)]
        specs.append(X("BRA", 0x110 + 16 * (behind - 1), wait=1))
        specs += [P(0x400, 0), P(0x400, 1)]
        recs, st = mk(specs)
        _f, _d, origins = fold_warp(recs, st)
        bra = 0x7000 + 0x110 + 16 * (behind - 1)
        assert origins == ({len(specs) - 1: bra} if want else {})


def test_origin_inline_poll_not_in_fold_run():
    # (v) u.pollfar.lds: an LDS between the inline poll and its BRA is
    # not gap-free, the fold's run starts at the loop poll; the chain
    # still starts at the inline poll
    recs, st = mk([P(0x100, 0, text="P0, [R8+URZ], R3", ops={"R8": 0x40}),
                   X("LDS", 0x110, wbar=1), X("IMAD", 0x120, wait=2),
                   X("BRA", 0x130, wait=1),
                   P(0x200, 0, text="P0, [R8+URZ], R3", ops={"R8": 0x40}),
                   P(0x200, 1, text="P0, [R8+URZ], R3", ops={"R8": 0x40})])
    folded, dropped, origins = fold_warp(recs, st)
    assert 0 not in folded and 4 in folded
    assert origins == {5: 0x7000 + 0x130}


def test_origin_barrier_word_from_registers_not_mref():
    # (vi) inline [UR4+0x28040] with mref A, loop [R3+URZ+0x28040] with
    # R3 == UR4 and mref A + 32649: the same word; other word / parity:
    # not in the chain
    A = 0x5000
    inl = dict(text="P0, [UR4+0x28040], R2", ops={"UR4": 0x100, "R2": 0},
               mref=A)
    def loop(ready, r3=0x100, r2=0):
        return P(0x200, ready, text="P0, [R3+URZ+0x28040], R2",
                 ops={"R3": r3, "R2": r2}, mref=A + 32649)
    recs, st = mk([P(0x100, 0, **inl), X("BRA", 0x110, wait=1),
                   loop(0), loop(1)])
    assert fold_warp(recs, st)[2] == {3: 0x7000 + 0x110}
    for other in (loop(1, r3=0x140), loop(1, r2=1 << 31)):
        recs, st = mk([P(0x100, 0, **inl), X("BRA", 0x110, wait=1),
                       loop(0), other])
        assert fold_warp(recs, st)[2] == {}
        # chain {loop(0)} alone: its first poll is the loop poll itself
        # with the same code address -> nothing


def test_origin_barrier_rewritten_before_waiter():
    # (vii) a record writing b between P1 and its would-be waiter
    recs, st = mk([P(0x100, 0), X("LDS", 0x110, wbar=0), X("BRA", 0x120,
                   wait=1), P(0x200, 0), P(0x200, 1)])
    assert fold_warp(recs, st)[2] == {}
    # a record that both waits for and writes b is W
    recs, st = mk([P(0x100, 0), X("LDS", 0x110, wbar=0, wait=1),
                   P(0x200, 0), P(0x200, 1)])
    assert fold_warp(recs, st)[2] == {3: 0x7000 + 0x110}


def test_origin_ready_unknown_ends_chain():
    # (viii) a poll with unknown result in front of S ends the chain
    recs, st = mk([P(0x100, 0), X("BRA", 0x110, wait=1), P(0x300, None),
                   P(0x200, 0), P(0x200, 1)])
    # chain of S = {P(0x200, 0)}: first poll has S's address -> none
    assert fold_warp(recs, st)[2] == {}


def test_origin_cublas_layout():
    # (ix) inline TRYWAIT writes barrier 2; first waiter is the
    # out-of-line TRYWAIT with wait mask 0x4
    recs, st = mk([P(0x100, 0, wbar=2), X("ISETP", 0x110),
                   P(0x200, 0, wait=4), X("NANOSLEEP", 0x210),
                   P(0x200, 1, wait=4)])
    folded, dropped, origins = fold_warp(recs, st)
    assert dropped == 2 and origins == {4: 0x7000 + 0x200}


def test_origin_none_without_barrier():
    recs, st = mk([P(0x100, 0, wbar=7), X("BRA", 0x110, wait=1),
                   P(0x200, 0), P(0x200, 1)])
    assert fold_warp(recs, st)[2] == {}


def test_wait_row_carries_origin(monkeypatch):
    # converter level: flag 0x200 and the address in earliest_issue
    from cyclescope.convert import model, semantics_common as sc
    monkeypatch.setattr(sc, "_mbarrier_object", lambda *a: 3)
    monkeypatch.setattr(sc, "_object_address", lambda dyn: 0)
    static = SimpleNamespace(opcode=POLL, operands=(), pc=0x100)
    def row(uniform):
        dyn = SimpleNamespace(operands=model.SemanticOperands(
            uniform=dict(uniform), after_ready_mask=0xFFFFFFFF))
        return sc._d_mbarrier_wait(static, dyn, None, 0, 0)
    got = row({"parity": 1, "wait_origin": 0x7000120})
    assert got.flags & 0x200 and got.earliest_issue == 0x7000120
    assert got.flags & sc.FLAG_AFTER_READY
    plain = row({"parity": 1})
    assert not plain.flags & 0x200 and plain.earliest_issue == 0


def test_diverged_nanosleep_syncs_kept_without_wait_origin():
    # Stage 6D: when NANOSLEEP.SYNCS runs under a non-full lane mask (0x1),
    # earlier failed polls/sleeps fold, the last NANOSLEEP.SYNCS before the
    # ready poll is kept, and wait_origin is suppressed for that ready poll.
    recs = [
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("BRA", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("NANOSLEEP.SYNCS", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("NANOSLEEP.SYNCS", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0x1, active_mask=0x1, exec_mask=0x1),
    ]
    st_rows = [
        _static(POLL, 0x100, wbar=0, wait=0),
        _static("BRA", 0x110, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
        _static("NANOSLEEP.SYNCS", 0x210, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
        _static("NANOSLEEP.SYNCS", 0x210, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
    ]
    st = {id(r): s for r, s in zip(recs, st_rows)}
    folded, dropped, origins = fold_warp(recs, lambda r: st[id(r)])
    assert dropped == 3
    assert 5 not in folded
    assert 3 in folded
    assert origins == {}

    # Converged full-warp NANOSLEEP.SYNCS stays folded with wait_origin intact.
    recs_full = [
        _rec(POLL, after_ready=0),
        _rec("BRA"),
        _rec(POLL, after_ready=0),
        _rec("NANOSLEEP.SYNCS"),
        _rec(POLL, after_ready=0xFFFFFFFF),
    ]
    st_full_rows = [
        _static(POLL, 0x100, wbar=0, wait=0),
        _static("BRA", 0x110, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
        _static("NANOSLEEP.SYNCS", 0x210, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
    ]
    st_full = {id(r): s for r, s in zip(recs_full, st_full_rows)}
    f2, d2, o2 = fold_warp(recs_full, lambda r: st_full[id(r)])
    assert d2 == 2 and 3 in f2 and o2 == {4: 0x7000 + 0x110}


def test_exited_other_lanes_folds_nanosleep_syncs():
    # (1) All 31 other lanes EXITed before the wait -> remaining active lane
    # 0x1 equals live_mask, so NANOSLEEP.SYNCS folds and wait_origin stays.
    recs = [
        _rec("EXIT", active_mask=0xFFFFFFFE, exec_mask=0xFFFFFFFE),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("BRA", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("NANOSLEEP.SYNCS", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0x1, active_mask=0x1, exec_mask=0x1),
    ]
    rows = [
        _static("EXIT", 0x090, wbar=7, wait=0),
        _static(POLL, 0x100, wbar=0, wait=0),
        _static("BRA", 0x110, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
        _static("NANOSLEEP.SYNCS", 0x210, wbar=7, wait=1),
        _static(POLL, 0x200, wbar=0, wait=1),
    ]
    st = {id(r): s for r, s in zip(recs, rows)}
    folded, dropped, origins = fold_warp(recs, lambda r: st[id(r)])
    assert dropped == 2 and 4 in folded and origins == {5: 0x7000 + 0x110}

    # (2) Partial exit leaves lanes 0..8 live (0x1ff), sleep runs on 0..7
    # (0xff) -> lane 8 is still alive so NANOSLEEP.SYNCS is kept and no
    # wait_origin is emitted.
    recs_part = [
        _rec("EXIT", active_mask=0xFFFFFE00, exec_mask=0xFFFFFE00),
        _rec(POLL, after_ready=0, active_mask=0xFF, exec_mask=0xFF),
        _rec("BRA", active_mask=0xFF, exec_mask=0xFF),
        _rec(POLL, after_ready=0, active_mask=0xFF, exec_mask=0xFF),
        _rec("NANOSLEEP.SYNCS", active_mask=0xFF, exec_mask=0xFF),
        _rec(POLL, after_ready=0xFF, active_mask=0xFF, exec_mask=0xFF),
    ]
    stp = {id(r): s for r, s in zip(recs_part, rows)}
    fp, dp, op = fold_warp(recs_part, lambda r: stp[id(r)])
    assert dp == 2 and 4 not in fp and op == {}

    # (3) Predicated untaken EXIT (exec_mask=0x0) does not clear live_mask ->
    # NANOSLEEP.SYNCS (0x1) stays preserved and wait_origin is suppressed.
    recs_untaken = [
        _rec("EXIT", active_mask=0xFFFFFFFE, exec_mask=0x0),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("BRA", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0, active_mask=0x1, exec_mask=0x1),
        _rec("NANOSLEEP.SYNCS", active_mask=0x1, exec_mask=0x1),
        _rec(POLL, after_ready=0x1, active_mask=0x1, exec_mask=0x1),
    ]
    stu = {id(r): s for r, s in zip(recs_untaken, rows)}
    fu, du, ou = fold_warp(recs_untaken, lambda r: stu[id(r)])
    assert du == 2 and 4 not in fu and ou == {}


def test_wp1_loop4_canonicalizes_onto_nanosleep_syncs():
    # WP-1: 4-instruction retry loop (TRYWAIT -> NANOSLEEP.SYNCS ->
    # non-TRYWAIT SYNCS.PHASECHK -> BRA) finishing during sleep keeps
    # promoted TRYWAIT + pred-off NANOSLEEP.SYNCS and folds the
    # non-TRYWAIT PHASECHK while preserving wait_origin on pre-branch.
    recs = [
        _rec(POLL, after_ready=0),
        _rec("ISETP"),
        _rec("BRA"),
        _rec(POLL, after_ready=0),
        _rec("NANOSLEEP.SYNCS"),
        _rec("SYNCS.PHASECHK.TRANS64", after_ready=READY),
        _rec("BRA", exec_mask=0),
    ]
    rows = [
        _static(POLL, 0x260, wbar=0, wait=0),
        _static("ISETP", 0x270, wbar=7, wait=0),
        _static("BRA", 0x280, wbar=7, wait=1),
        _static(POLL, 0x700, wbar=0, wait=0),
        _static("NANOSLEEP.SYNCS", 0x710, wbar=7, wait=1),
        _static("SYNCS.PHASECHK.TRANS64", 0x720, wbar=0, wait=0),
        _static("BRA", 0x730, wbar=7, wait=1),
    ]
    st = {id(r): s for r, s in zip(recs, rows)}
    folded, dropped, origins, promoted, pred_off = fold_warp_ex(
        recs, lambda r: st[id(r)])
    assert dropped == 2
    assert 3 not in folded and 4 not in folded and 5 in folded and 6 not in folded
    assert promoted == {3: 0xFFFFFFFF}
    assert pred_off == {4}
    assert origins == {3: 0x7280}
