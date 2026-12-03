"""control.branch binds control-transition classes (BRA/BREAK/BRX/BRXU/
BSYNC/CALL/RET/WARPSYNC); branch_taken, branch_divergent, and
control_register_target are converter axes."""
import json
from pathlib import Path

import pytest

from cyclescope.convert import mechanism_uses as muses, axes
from cyclescope.convert import model

TREES = Path(__file__).resolve().parents[2] / "configs" / "trees"


def _static(op, pc=0x10, operands=()):
    return model.StaticInstruction(
        pc=pc, code_address=None, opcode=op,
        operation_class=op.split(".", 1)[0], operands=tuple(operands),
        source_registers=(), destination_registers=(),
        register_roles={})


def _dyn(active_mask=0xFFFFFFFF, predicate_mask=0xFFFFFFFF):
    return model.DynamicInstruction(
        static_index=0, active_mask=active_mask,
        predicate_mask=predicate_mask, memory=(), operands=None)


class _Rules:
    NAME = "test"

    @staticmethod
    def operation_class(s, d=None):
        return s.opcode.split(".", 1)[0]

    @staticmethod
    def instruction_flags(s):
        return 0

    @staticmethod
    def semantics(s, d, ctx, cta=0, wslot=0):
        return None


def _ctx(next_pc=None, next_active_mask=None):
    return axes.AxisContext(unit=None, launch=None, warp=None,
                            flow=axes.FlowContext(), rules=_Rules,
                            next_static_pc=next_pc,
                            next_active_mask=next_active_mask)


@pytest.fixture(params=["h100", "b300"])
def tree(request):
    return json.loads(
        (TREES / f"{request.param}.json").read_text())


def test_program_binds_control_classes(tree):
    assert tree["programs"]["control.branch"]["operation_classes"] == [
        "BRA", "BREAK", "BRX", "BRXU", "BSYNC", "CALL", "RET", "WARPSYNC",
    ]


def test_bra_produces_row_with_branch_taken(tree):
    rt = muses.TreeRuntime(tree)
    rows = muses.program_facts(
        rt, _static("BRA", pc=0x40), _dyn(), _ctx(next_pc=0x60),
        "control_transition")
    rec = [r for r in rows if r.get("program") == "control.branch"]
    assert rec, f"no control.branch row in {rows}"
    assert rec[0]["facts"]["branch_taken"] == 1


def test_fallthrough_bra_axis_is_zero(tree):
    assert axes.axis_value("branch_taken", _static("BRA", pc=0x40),
                           _dyn(), _ctx(next_pc=0x50)) == 0
    # last instance of the warp -> 0
    assert axes.axis_value("branch_taken", _static("BRA", pc=0x40),
                           _dyn(), _ctx(next_pc=None)) == 0


def test_branch_divergent_axis():
    st = _static("BRA", pc=0x40)
    assert axes.axis_value(
        "branch_divergent", st, _dyn(0xFFFFFFFF),
        _ctx(next_pc=0x50, next_active_mask=0x0000FFFF)) == 1
    assert axes.axis_value(
        "branch_divergent", st, _dyn(0xFFFFFFFF),
        _ctx(next_pc=0x50, next_active_mask=0xFFFFFFFF)) == 0
    assert axes.axis_value(
        "branch_divergent", st, _dyn(0x0000FFFF),
        _ctx(next_pc=0x50, next_active_mask=0xFFFF0000)) == 0
    assert axes.axis_value(
        "branch_divergent", st, _dyn(0xFFFFFFFF),
        _ctx(next_pc=0x50, next_active_mask=None)) == 0


def test_control_register_target_axis():
    assert axes.axis_value(
        "control_register_target",
        _static("CALL.REL.NOINC", operands=("R24", "0x0")),
        _dyn(), _ctx()) == 1
    assert axes.axis_value(
        "control_register_target",
        _static("CALL.REL.NOINC", operands=("0x7ff08e0175f0",)),
        _dyn(), _ctx()) == 0
    assert axes.axis_value(
        "control_register_target",
        _static("WARPSYNC.EXCLUSIVE", operands=("R0",)),
        _dyn(), _ctx()) == 1
    assert axes.axis_value(
        "control_register_target",
        _static("WARPSYNC.ALL", operands=()),
        _dyn(), _ctx()) == 0
    assert axes.axis_value(
        "control_register_target",
        _static("BRXU", operands=("UR6", "-0x110")),
        _dyn(), _ctx()) == 0


def _cb_fields(tree, rows):
    cb = [r for r in rows if r.get("program") == "control.branch"]
    assert cb, f"no control.branch row in {rows}"
    nodes = {n["id"]: n for n in tree["nodes"]}
    fields = nodes[cb[0]["node"]]["parameter"]["fields"]
    return {k: v["model"]["value"] for k, v in fields.items()}


def test_indirect_and_warpsync_rows(tree):
    rt = muses.TreeRuntime(tree)
    # BRX
    rows = muses.program_facts(
        rt, _static("BRX", pc=0x110, operands=("R2", "-0x120")),
        _dyn(), _ctx(next_pc=0x1a0), "control_transition")
    f = _cb_fields(tree, rows)
    assert f["fallthrough_resolve_cycles"] == 28
    assert f["resolve_cycles"] == 3
    # BRXU
    rows = muses.program_facts(
        rt, _static("BRXU", pc=0x100, operands=("UR6", "-0x110")),
        _dyn(), _ctx(next_pc=0x170), "control_transition")
    f = _cb_fields(tree, rows)
    assert f["fallthrough_resolve_cycles"] == 0
    assert f["resolve_cycles"] == 3
    # CALL direct vs register-operand
    rows_dir = muses.program_facts(
        rt, _static("CALL.REL.NOINC", pc=0x100, operands=("0x200",)),
        _dyn(), _ctx(next_pc=0x200), "control_transition")
    assert _cb_fields(tree, rows_dir)["fallthrough_resolve_cycles"] == 0
    rows_reg = muses.program_facts(
        rt, _static("CALL.REL.NOINC", pc=0x150, operands=("R24", "0x0")),
        _dyn(), _ctx(next_pc=0x2c0), "control_transition")
    assert _cb_fields(tree, rows_reg)["fallthrough_resolve_cycles"] == 28
    # Space-separated operand token as parsed from SASS `CALL.REL.NOINC R24 0x0 ;`
    rows_space = muses.program_facts(
        rt, _static("CALL.REL.NOINC", pc=0x150, operands=("R24 0x0",)),
        _dyn(), _ctx(next_pc=0x2c0), "control_transition")
    assert _cb_fields(tree, rows_space)["fallthrough_resolve_cycles"] == 28
    # BRX / BRXU space-separated operand tokens (`BRX R2 -0x120`, `BRXU UR4 -0x120`)
    rows_brx_sp = muses.program_facts(
        rt, _static("BRX", pc=0x110, operands=("R2 -0x120",)),
        _dyn(), _ctx(next_pc=0x1a0), "control_transition")
    assert _cb_fields(tree, rows_brx_sp)["fallthrough_resolve_cycles"] == 28
    rows_brxu_sp = muses.program_facts(
        rt, _static("BRXU", pc=0x100, operands=("UR4 -0x120",)),
        _dyn(), _ctx(next_pc=0x170), "control_transition")
    assert _cb_fields(tree, rows_brxu_sp)["fallthrough_resolve_cycles"] == 0
    assert _cb_fields(tree, rows_brxu_sp)["resolve_cycles"] == 3
    # RET
    rows_ret = muses.program_facts(
        rt, _static("RET.REL.NODEC", pc=0x300, operands=("R20", "0x0")),
        _dyn(), _ctx(next_pc=0x160), "control_transition")
    assert _cb_fields(tree, rows_ret)["fallthrough_resolve_cycles"] == 28
    # WARPSYNC.ALL uniform vs diverged vs register-mask
    ws_uni = muses.program_facts(
        rt, _static("WARPSYNC.ALL", pc=0xe0), _dyn(),
        _ctx(next_pc=0xf0), "control_transition")
    assert _cb_fields(tree, ws_uni)["control_envelope"] == 0
    ws_div = muses.program_facts(
        rt, _static("WARPSYNC.ALL", pc=0x280), _dyn(),
        _ctx(next_pc=0x280), "control_transition")
    assert _cb_fields(tree, ws_div)["fallthrough_resolve_cycles"] == 44
    ws_reg = muses.program_facts(
        rt, _static("WARPSYNC", pc=0xf0, operands=("R0",)), _dyn(),
        _ctx(next_pc=0x100), "control_transition")
    assert _cb_fields(tree, ws_reg)["fallthrough_resolve_cycles"] == 30


def test_non_bra_produces_no_row(tree):
    rt = muses.TreeRuntime(tree)
    rows = muses.program_facts(rt, _static("FADD"), _dyn(), _ctx(),
                               "control_transition")
    assert not [r for r in rows
                if r.get("program") == "control.branch"]
