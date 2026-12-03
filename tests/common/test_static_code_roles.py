"""F0: the register behind a leading predicate is the destination for
SHFL / ATOM / ATOMG / LOP3 (the C++ twin is cpp/tests/static_code_test.cpp
with the same lines)."""
import pytest

from cyclescope.convert.static_code import _parse_operands

CASES = [
    ("SHFL.BFLY PT, R10, R40, 0x1, 0x1f ;", ["PT", "R10"], ["R40"]),
    ("SHFL.IDX PT, R5, R13, RZ, 0x1f ;", ["PT", "R5"], ["R13", "RZ"]),
    ("@P1 SHFL.IDX PT, R5, R13, RZ, 0x1f ;", ["PT", "R5"], ["R13", "RZ"]),
    ("ATOMG.E.ADD.STRONG.GPU PT, R8, desc[UR4][R2.64], R8 ;",
     ["PT", "R8"], ["UR4", "R2", "R8"]),
    ("LOP3.LUT P5, R21, R2, 0x7f, RZ, 0xc0, !PT ;", ["P5", "R21"],
     ["R2", "RZ", "PT"]),
    ("FCHK P0, R0, R13 ;", ["P0"], ["R0", "R13"]),
    ("ISETP.GE.AND P0, PT, R3, UR4, PT ;", ["P0"],
     ["PT", "R3", "UR4", "PT"]),
    ("FFMA R3, R4, R5, R6 ;", ["R3"], ["R4", "R5", "R6"]),
]


@pytest.mark.parametrize("sass,dests,srcs", CASES)
def test_parse_operands_roles(sass, dests, srcs):
    _g, _op, _ops, d, s = _parse_operands(sass)
    assert d == dests and s == srcs
