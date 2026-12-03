// Operand roles of one SASS line (capture static_code parse): the
// register behind a leading predicate is the destination for SHFL / ATOM /
// ATOMG / LOP3; the python twin is tests/common/test_static_code_roles.py
#include "capture/static_code.hpp"
#include <cstdio>

using V = std::vector<std::string>;

static int failures = 0;

static void expect(const char *sass, const V &want_d, const V &want_s) {
  V d, s;
  cyclescope_convert::capture::parse_register_roles(sass, d, s);
  if (d != want_d || s != want_s) {
    std::printf("FAIL %s\n", sass);
    ++failures;
  }
}

int main() {
  expect("SHFL.BFLY PT, R10, R40, 0x1, 0x1f ;", {"PT", "R10"}, {"R40"});
  expect("SHFL.IDX PT, R5, R13, RZ, 0x1f ;", {"PT", "R5"}, {"R13", "RZ"});
  expect("@P1 SHFL.IDX PT, R5, R13, RZ, 0x1f ;", {"PT", "R5"},
         {"R13", "RZ"});
  expect("ATOMG.E.ADD.STRONG.GPU PT, R8, desc[UR4][R2.64], R8 ;",
         {"PT", "R8"}, {"UR4", "R2", "R8"});
  expect("LOP3.LUT P5, R21, R2, 0x7f, RZ, 0xc0, !PT ;", {"P5", "R21"},
         {"R2", "RZ", "PT"});
  expect("FCHK P0, R0, R13 ;", {"P0"}, {"R0", "R13"});
  expect("ISETP.GE.AND P0, PT, R3, UR4, PT ;", {"P0"},
         {"PT", "R3", "UR4", "PT"});
  expect("FFMA R3, R4, R5, R6 ;", {"R3"}, {"R4", "R5", "R6"});
  if (failures) return 1;
  std::printf("static_code_test: ok\n");
  return 0;
}
