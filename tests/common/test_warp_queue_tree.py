"""instruction.warp_queue leaves and the disabled global store interval
(warp_queue protocol Q2 / Q5) in the generated device trees."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
R = {"STS": [4.0, 8.0, 10.0], "STG": [6.0, 8.0, 12.0], "LDS": [2.0],
     "LDG": [4.0], "SHFL.IDX": [4.0], "SHFL.BFLY": [2.0]}


SM_START = {"STS": [1.0, 4.0, 4.0], "STG": [2.0, 2.0, 2.0]}
RESULT = {"LDG": {"h100": 20.5, "b300": 20.5}}


def _nodes(device):
    tree = json.loads((ROOT / "configs" / "trees" / f"{device}.json")
                      .read_text())
    return {n["id"]: n for n in tree["nodes"]}


def _value(node, field):
    return node["parameter"]["fields"][field]["model"]["value"]


@pytest.mark.parametrize("device", ["h100", "b300"])
def test_warp_queue_leaves(device):
    nodes = _nodes(device)
    seen = 0
    for cls, rs in R.items():
        i = -1
        prefix = f"instruction.warp_queue.root/predicated_on=1/operation_class={cls}"
        ids = sorted(i for i in nodes
                     if (i == prefix or i.startswith(prefix + "/"))
                     and "parameter" in nodes[i])
        assert len(ids) == len(rs), (cls, ids)
        for node_id, r in zip(ids, rs):
            i += 1
            node = nodes[node_id]
            assert _value(node, "release_interval_cycles") == r, node_id
            assert _value(node, "queue_depth_count") == 10
            assert _value(node, "start_latency_cycles") == 5.5
            assert _value(node, "start_interval_ratio") == 0.5
            assert _value(node, "enabled") == 1
            assert _value(node, "is_global_entry") == int(
                cls in ("LDG", "STG"))
            assert _value(node, "has_chain_turn") == 0
            assert _value(node, "sm_depth_count") == 52
            assert _value(node, "sm_start_interval_cycles") == (
                (4.55 if (device == "b300" and cls == "STS" and i == 2) else SM_START[cls][i % 3]) if cls in SM_START else 1.0), node_id
            assert _value(node, "result_after_release_cycles") == (
                RESULT.get(cls, {}).get(device, RESULT.get(cls, 0.0))
                if cls in ("LDG",) else
                14.7 if cls in ("LDS", "SHFL.IDX", "SHFL.BFLY")
                else 0.0), node_id
            assert _value(node, "read_after_release_cycles") == 0.0, node_id
            seen += 1
    assert seen == 10


@pytest.mark.parametrize("device", ["h100", "b300"])
def test_warp_queue_topic4_leaves(device):
    nodes = _nodes(device)
    tma_classes = ("UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP",
                   "UBLKRED", "UTMACMDFLUSH")
    # LDSM / STSM by matrix_count
    for rng, rel_l, rel_s, sms_l, sms_s in (
        ("0-1", 2.0, 4.0, 1.0, 1.0),
        ("2-2", 4.0, 8.0, 2.0, 4.0),
        ("3-4294967295", 8.0, 10.0, 4.0, 4.55 if device == "b300" else 4.0),
    ):
        nl = nodes[f"instruction.warp_queue.root/predicated_on=1/"
                   f"operation_class=LDSM/matrix_count={rng}"]
        assert _value(nl, "release_interval_cycles") == rel_l
        assert _value(nl, "sm_start_interval_cycles") == sms_l
        assert _value(nl, "result_after_release_cycles") == 20.0
        assert _value(nl, "read_after_release_cycles") == 0.0
        ns = nodes[f"instruction.warp_queue.root/predicated_on=1/"
                   f"operation_class=STSM/matrix_count={rng}"]
        assert _value(ns, "release_interval_cycles") == rel_s
        assert _value(ns, "sm_start_interval_cycles") == sms_s
        assert _value(ns, "result_after_release_cycles") == 0.0
    # S2R
    s2r = nodes["instruction.warp_queue.root/predicated_on=1/operation_class=S2R"]
    assert _value(s2r, "release_interval_cycles") == 2.0
    assert _value(s2r, "sm_start_interval_cycles") == 2.0
    assert _value(s2r, "result_after_release_cycles") == 14.7
    assert _value(s2r, "read_after_release_cycles") == 0.0
    # LDGSTS / LDGDEPBAR
    for rng, sms in (("0-4", 1.0), ("5-8", 2.0), ("9-4294967295", 4.0)):
        n = nodes[f"instruction.warp_queue.root/predicated_on=1/"
                  f"operation_class=LDGSTS/width_bytes={rng}"]
        assert _value(n, "is_global_entry") == 1
        assert _value(n, "release_interval_cycles") == 4.0
        assert _value(n, "sm_start_interval_cycles") == sms
        assert _value(n, "read_after_release_cycles") == 0.5
    dep = nodes["instruction.warp_queue.root/predicated_on=1/operation_class=LDGDEPBAR"]
    assert _value(dep, "is_global_entry") == 1
    assert _value(dep, "release_interval_cycles") == 2.0
    assert _value(dep, "sm_start_interval_cycles") == 0.0
    # TMA command queue
    for cls in tma_classes:
        n = nodes[f"instruction.warp_queue.root/predicated_on=1/operation_class={cls}"]
        assert _value(n, "queue_depth_count") == 3
        assert _value(n, "start_latency_cycles") == 2.0
        assert _value(n, "start_interval_ratio") == 0.0
        assert _value(n, "release_interval_cycles") == 6.0
        assert _value(n, "read_after_release_cycles") == (
            0.0 if cls == "UTMACMDFLUSH" else 3.0)
    # predicated_on=0 for all 17 classes
    p0 = [i for i in nodes
          if i.startswith("instruction.warp_queue.root/predicated_on=0/")
          and "parameter" in nodes[i]]
    assert len(p0) == 17
    for nid in p0:
        n = nodes[nid]
        assert _value(n, "sm_start_interval_cycles") == 0.0, nid
        assert _value(n, "result_after_release_cycles") == 0.0, nid
        assert _value(n, "read_after_release_cycles") == 0.0, nid


@pytest.mark.parametrize("device", ["h100", "b300"])
def test_store_issue_interval_disabled(device):
    node = _nodes(device)["storage.global.store_issue.root"]
    assert _value(node, "enabled") == 0
