"""e22 naming schemes (prism.data.name_schemes), the geo_v2_schemes corpus and the
grader's free-name path (path_validator, only for graphs with non-``_NODE_ID`` names).

Corpus tests read the Mac copy under outputs/e22_geometric_scale/geo_v2_local and
skip when it is absent.
"""
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_hop_table_mask import _ensure_spine_importable  # noqa: E402

_ensure_spine_importable()
from prism.data import name_schemes as ns  # noqa: E402
from prism.eval import path_validator as pv  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / "outputs/e22_geometric_scale/geo_v2_local"
MIX, SCH = LOCAL / "n_geo_v2_mix/split", LOCAL / "n_geo_v2_schemes/split"
NAMES = [f"zone_{k}_room_{k % 7 + 1}" for k in range(1, 401)]


@pytest.mark.parametrize("scheme", ns.SCHEMES)
@pytest.mark.parametrize("n", [2, 40, 130, 400])
def test_scheme_map_is_a_seeded_bijection(scheme, n):
    names = NAMES[:n]
    a = ns.scheme_map(scheme, names, ns.scheme_rng(1, 7, scheme), ns.reserved_words("the server rack"))
    b = ns.scheme_map(scheme, names, ns.scheme_rng(1, 7, scheme), ns.reserved_words("the server rack"))
    assert a == b and set(a) == set(names)
    assert len(set(a.values())) == n
    ns.check_map(a, scheme)
    if scheme == "descriptive":
        assert all(k == v for k, v in a.items())
    if scheme == "shuffled":
        assert set(a.values()) == set(names) and all(k != v for k, v in a.items())
    if scheme in ns.TRAIN_SCHEMES:
        assert not [v for v in a.values() if ns.heldout_scheme_of(v)]
    else:
        assert all(ns.heldout_scheme_of(v) == scheme for v in a.values())
    if scheme == "random":
        assert not set(a.values()) & ns.reserved_words("the server rack")
    if n > 2 and scheme != "descriptive":
        assert a != ns.scheme_map(scheme, names, ns.scheme_rng(2, 7, scheme), ns.reserved_words())


def test_check_map_rejects():
    with pytest.raises(ValueError, match="not unique"):
        ns.check_map({"a_1": "x", "b_1": "x"}, "random")
    with pytest.raises(ValueError, match="held-out"):
        ns.check_map({"a_1": "C4"}, "random")
    with pytest.raises(ValueError, match="object"):
        ns.check_map({"a_1": "box_1"}, "random", ["box_1"])


def test_rename_graph_identity_is_byte_identical_and_mentions_render():
    g = {"regions": [{"name": "lab_hall_1", "coords": [0, 0]}, {"name": "lab_hall_2", "coords": [1, 0]},
                     {"name": "dock_1", "coords": [2, 0]}],
         "objects": [{"name": "pallet_1", "coords": [2, 1], "description": ""}],
         "region_connections": [["lab_hall_1", "lab_hall_2"], ["lab_hall_2", "dock_1"]],
         "object_connections": [["dock_1", "pallet_1"]], "robot_location": "lab_hall_1"}
    names = [r["name"] for r in g["regions"]]
    assert json.dumps(ns.rename_graph(g, ns.scheme_map("descriptive", names, None))) == json.dumps(g)
    m = {"lab_hall_1": "17", "lab_hall_2": "3", "dock_1": "8"}
    new = ns.rename_graph(g, m)
    assert new["robot_location"] == "17" and new["object_connections"] == [["8", "pallet_1"]]
    text, regs = ns.rename_text("From the dock 1, reach the area with the pallet 1.",
                                ns.MentionIndex(g), m, "number", new)
    assert text == "From 8, reach the area with the pallet 1." and regs == ["dock_1"]
    wp = {"lab_hall_1": "wp_001", "lab_hall_2": "wp_002", "dock_1": "wp_003"}
    text, _ = ns.rename_text("Go from lab hall 1 to the dock 1.", ns.MentionIndex(g), wp, "prefix_alt",
                             ns.rename_graph(g, wp))
    assert text == "Go from wp 001 to wp 003."


def test_grader_free_names_only_when_needed():
    g = {"regions": [{"name": n} for n in ("17", "3", "8")], "objects": [{"name": "pallet_1"}],
         "region_connections": [["17", "3"], ["3", "8"]], "object_connections": [["8", "pallet_1"]]}
    r = pv.validate_path("Route: 17 -> 3 -> 8", g)
    assert r["parsed_nodes"] == ["17", "3", "8"] and r["edge_validity_rate"] == 1.0
    goal, via, avoid, _, kind = pv.derive_targets(
        g, init_node="17", answer=r"(?i)\b17\b.*\b8\b",
        criterion="A correct answer goes from 17 to 8 without using 3.", task="From 17, reach 8, avoid 3.")
    assert (goal, avoid, kind) == ("8", ["3"], "path")
    # _NODE_ID-shaped graphs keep the old token (a digit-led token is not a node)
    old = {"regions": [{"name": "dock_1"}, {"name": "hall_2"}], "objects": [],
           "region_connections": [["dock_1", "hall_2"]], "object_connections": []}
    assert pv.parse_path("1 -> dock_1 -> hall_2") == pv.parse_path("1 -> dock_1 -> hall_2", digit_names=False)
    assert pv.validate_path("dock_1 -> hall_2", old)["parsed_nodes"] == ["dock_1", "hall_2"]


def test_edge_statements_free_names_gated():
    num = {"regions": [{"name": n} for n in ("17", "3", "8")], "objects": [{"name": "pallet_1"}],
           "region_connections": [["17", "3"], ["3", "8"]], "object_connections": [["8", "pallet_1"]]}
    nodes = {"17", "3", "8", "pallet_1"}
    assert pv.free_region_names(num)
    assert frozenset(("8", "pallet_1")) not in pv.parse_edges("8 <=> pallet_1", nodes)
    assert frozenset(("8", "pallet_1")) in pv.parse_edges("8 <=> pallet_1", nodes, free_names=True)
    # `*_alt_<k>` mixed into _NODE_ID regions does not open the free token
    mixed = {"regions": [{"name": "dock_1"}, {"name": "dock_1_alt_1"}]}
    assert not pv.free_region_names(mixed)
    assert not pv.free_region_names({"regions": [{"name": "dock_1"}, {"name": "hall_2"}]})


needs_corpus = pytest.mark.skipif(not (SCH / "schemes_manifest.json").exists() or not MIX.exists(),
                                  reason="needs the local geo_v2_mix + geo_v2_schemes build")


@needs_corpus
def test_corpus_descriptive_rows_byte_identical_and_no_heldout_names():
    man = json.loads((SCH / "schemes_manifest.json").read_text())
    for split in ("train", "val"):
        f = f"formatted_all_new__{split}.json"
        src, out = json.loads((MIX / f).read_text()), json.loads((SCH / f).read_text())
        assert len(src) == len(out)
        eff = man["row_scheme"][split]
        assert sum(json.dumps(a) == json.dumps(b) for a, b, s in zip(src, out, eff) if s == "descriptive") \
            == eff.count("descriptive")
        assert all(json.dumps(a) != json.dumps(b) for a, b, s in zip(src, out, eff) if s != "descriptive")
        for row in out:
            txt = json.dumps(row)
            for tok in set(re.findall(r'"name": "([^"]+)"', txt)):
                assert ns.heldout_scheme_of(tok) is None, (split, tok)


@needs_corpus
def test_subset_is_stratified_seeded_and_reused(tmp_path):
    cmd = [sys.executable, str(REPO / "scripts/e22_geo_v2_schemes.py"), "subset", "--src", str(SCH),
           "--fraction", "0.2"]
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        subprocess.run(cmd + ["--out", str(d)], check=True, capture_output=True)
    ma, mb = (json.loads((d / "subset_manifest.json").read_text()) for d in (a, b))
    assert ma["md5_train"] == mb["md5_train"] and ma["graphs"] == mb["graphs"]
    out = subprocess.run(cmd + ["--out", str(a)], check=True, capture_output=True, text=True).stdout
    assert "reusing" in out
    man = json.loads((SCH / "schemes_manifest.json").read_text())
    per = collections.Counter(man["graphs"][g]["scheme"] for g in ma["graphs"])
    tot = collections.Counter(man["graphs"][g]["scheme"] for g in set(man["row_gid"]["train"]))
    for s in ns.TRAIN_SCHEMES:
        assert abs(per[s] / tot[s] - 0.2) < 0.05, (s, per[s], tot[s])
    share = per["descriptive"] / sum(per.values())
    assert abs(share - ns.TRAIN_MIX["descriptive"]) < 0.05
    assert (a / "formatted_all_new__val.json").read_bytes() == (SCH / "formatted_all_new__val.json").read_bytes()
    assert np.isclose(sum(ns.TRAIN_MIX.values()), 1.0)
