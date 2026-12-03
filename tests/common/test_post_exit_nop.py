"""Stage 6C: trim unreachable function-tail NOP after full-warp EXIT."""
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from cyclescope.convert.capture_pipeline import (  # noqa: E402
    _trim_post_exit_nop,
    convert_capture,
)
from cyclescope.convert.facts_format import FactsReader  # noqa: E402

HEAD = struct.Struct("<IHHHBBIIIII")


def _rec(fid, idx, active=0xFFFFFFFF, exec_mask=0xFFFFFFFF):
    return SimpleNamespace(
        function_id=fid, idx=idx, active_mask=active, exec_mask=exec_mask,
        mrefs=[], ops={}, after_ready=None, gsync=[])


def _static_map():
    return {
        (1, 0): SimpleNamespace(opcode_text="NOP"),
        (1, 1): SimpleNamespace(opcode_text="EXIT"),
        (1, 2): SimpleNamespace(opcode_text="NOP"),
    }


def test_trim_post_exit_nop_unit():
    st = _static_map()
    static_of = lambda r: st.get((r.function_id, r.idx))
    fn_max = {1: 2}

    # Full-warp EXIT followed by function-tail NOP -> dropped.
    recs = [_rec(1, 0), _rec(1, 1, 0xFFFFFFFF, 0xFFFFFFFF), _rec(1, 2)]
    assert _trim_post_exit_nop(recs, static_of, fn_max) is True
    assert [r.idx for r in recs] == [0, 1]

    # Partial-mask EXIT -> trailing NOP kept.
    recs_part = [_rec(1, 0), _rec(1, 1, 0xFFFFFFFF, 0x0000FFFF), _rec(1, 2)]
    assert _trim_post_exit_nop(recs_part, static_of, fn_max) is False
    assert [r.idx for r in recs_part] == [0, 1, 2]

    # Predicated-off EXIT (exec == 0) -> trailing NOP kept.
    recs_zero = [_rec(1, 0), _rec(1, 1, 0xFFFFFFFF, 0), _rec(1, 2)]
    assert _trim_post_exit_nop(recs_zero, static_of, fn_max) is False
    assert [r.idx for r in recs_zero] == [0, 1, 2]

    # NOP not at function tail (max_idx = 3) -> kept.
    recs_mid = [_rec(1, 0), _rec(1, 1, 0xFFFFFFFF, 0xFFFFFFFF), _rec(1, 2)]
    assert _trim_post_exit_nop(recs_mid, static_of, {1: 3}) is False
    assert [r.idx for r in recs_mid] == [0, 1, 2]


def _make_capture_case(case_dir: Path, exec_exit: int) -> None:
    (case_dir / "functions").mkdir(parents=True)
    (case_dir / "device.json").write_text(json.dumps({"name": "NVIDIA B300"}))
    (case_dir / "functions.jsonl").write_text(
        json.dumps({"function_id": 1, "name": "k", "mangled": "k",
                    "addr": "0x1000", "instructions": 3}) + "\n")
    nop_bytes = "18790000000000000000000000c00f00"
    exit_bytes = "4d790000000000000000800300ea8f00"
    (case_dir / "functions" / "1.tsv").write_text(
        f"0\t0000\t{nop_bytes}\tNOP ;\t\t0\n"
        f"1\t0010\t{exit_bytes}\tEXIT ;\t\t0\n"
        f"2\t0020\t{nop_bytes}\tNOP;\t\t0\n")
    (case_dir / "launches.jsonl").write_text(json.dumps({
        "launch": 1, "function_id": 1, "name": "k", "mangled": "k",
        "traced": True, "grid": [1, 1, 1], "block": [32, 1, 1],
        "cluster": [1, 1, 1], "smem_dynamic": 0, "smem_static": 0,
        "regs": 16, "local_bytes": 0, "function_prior_launches": 0,
    }) + "\n")
    (case_dir / "tensor_maps.jsonl").write_text("")
    body = b"".join([
        HEAD.pack(0, 0, 0, 0, 0, 0, 1, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0),
        HEAD.pack(0, 0, 0, 0, 0, 0, 1, 1, 0xFFFFFFFF, exec_exit, 0),
        HEAD.pack(0, 0, 0, 0, 0, 0, 1, 2, 0xFFFFFFFF, 0xFFFFFFFF, 0),
    ])
    fhdr = b"GSIMTRC\x00" + struct.pack("<2I", 1, 16)
    (case_dir / "trace-1.bin").write_bytes(fhdr + body)
    if shutil.which("zstd"):
        subprocess.run(
            ["zstd", "-q", "-f", str(case_dir / "trace-1.bin"),
             "-o", str(case_dir / "trace-1.bin.zst")],
            check=True,
        )


def test_convert_capture_trims_post_exit_nop(tmp_path):
    full_case = tmp_path / "full_exit"
    _make_capture_case(full_case, 0xFFFFFFFF)
    out_py = tmp_path / "facts_full_py"
    convert_capture(full_case, "blackwell", out_py, launch=1, cache=False)
    r = FactsReader(out_py / "000000.gsc")
    statics = r.statics()
    warps = list(r.warps())
    assert len(warps) == 1
    assert [statics[d.static_index].opcode for d in warps[0].instructions] == [
        "NOP", "EXIT"]

    part_case = tmp_path / "part_exit"
    _make_capture_case(part_case, 0x0000FFFF)
    out_part = tmp_path / "facts_part_py"
    convert_capture(part_case, "blackwell", out_part, launch=1, cache=False)
    r_part = FactsReader(out_part / "000000.gsc")
    st_part = r_part.statics()
    w_part = list(r_part.warps())
    assert [st_part[d.static_index].opcode for d in w_part[0].instructions] == [
        "NOP", "EXIT", "NOP"]

    bin_ = shutil.which("cyclescope-capture-facts") or str(
        REPO / "build" / "cyclescope-capture-facts")
    if Path(bin_).exists() and shutil.which("zstd"):
        out_cpp = tmp_path / "facts_full_cpp"
        subprocess.run([
            bin_, "--case", str(full_case), "--arch", "blackwell",
            "--out", str(out_cpp), "--launch", "1", "--clusters", "all",
            "--configs", str(REPO / "configs"),
        ], check=True)
        rc = FactsReader(out_cpp / "000000.gsc")
        stc = rc.statics()
        wc = list(rc.warps())
        assert [stc[d.static_index].opcode for d in wc[0].instructions] == [
            "NOP", "EXIT"]
