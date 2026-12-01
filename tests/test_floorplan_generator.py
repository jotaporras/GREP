"""e22 floor-plan skeleton generator (scripts/generate_eval_graphs.py --layout).

Covers docs/2026-11-02 e22_geometric_scale_design.md §2 and §7 step 8:
- BSP floor plans are connected, rooms tile the plan without overlap, and
  every door sits on a shared wall >= MIN_WALL (planar adjacency);
- the mean topology over 20 seeds at 100 regions is inside the §2 band
  (TARGET_BAND_100), with door_extra / corridor_bias drawn as the CLI does;
- the CLI writes layout / zones metadata and community_assignments == zones;
- --layout sbm (the default) is byte-identical to the pre-e22 script for
  seeds 201-203 (md5s of files generated from the untouched script).
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
nx = pytest.importorskip("networkx")
pytest.importorskip("scipy")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_eval_graphs.py"
sys.path.insert(0, str(SCRIPT.parent))

import generate_eval_graphs as geg  # noqa: E402


def _cli_draw(seed, n_regions):
    """main()'s floorplan draw order: door_extra first, then the plan."""
    rng = np.random.default_rng(seed)
    door_extra = float(rng.uniform(0.05, 0.20))
    return geg.generate_floorplan_graph(n_regions, door_extra, 0.3, 3, 25.0, rng)


class TestFloorplanGeometry:
    @pytest.mark.parametrize("n_regions", [40, 70, 100, 130])
    def test_connected_and_sized(self, n_regions):
        for seed in range(5):
            G, coords, zones = _cli_draw(seed, n_regions)
            assert G.number_of_nodes() == n_regions == len(coords) == len(zones)
            assert nx.is_connected(G)

    def test_rooms_tile_the_plan(self):
        rooms = geg.bsp_rooms(100, 0.3, 3, np.random.default_rng(0))
        assert len(rooms) == 100
        assert all(r["w"] > 0 and r["h"] > 0 for r in rooms)
        assert sum(r["w"] * r["h"] for r in rooms) == pytest.approx(1.0 / geg.PLAN_ASPECT)
        for i, a in enumerate(rooms):
            for b in rooms[i + 1:]:
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                assert ox <= 1e-9 or oy <= 1e-9

    def test_doors_are_shared_walls(self):
        # Same seed: the generator's first plan IS bsp_rooms' output when the
        # candidate graph was connected on the first try (centroids confirm).
        for seed in range(10):
            rooms = geg.bsp_rooms(100, 0.3, 3, np.random.default_rng(seed))
            G, coords, _ = geg.generate_floorplan_graph(
                100, 0.1, 0.3, 3, 25.0, np.random.default_rng(seed))
            scale = float(np.sqrt(25.0 * 100 * geg.PLAN_ASPECT))
            assert coords[0] == [round((rooms[0]["x"] + rooms[0]["w"] / 2) * scale, 1),
                                 round((rooms[0]["y"] + rooms[0]["h"] / 2) * scale, 1)]
            for u, v in G.edges:
                assert geg._shared_wall(rooms[u], rooms[v]) >= geg.MIN_WALL

    def test_zones_follow_the_split_tree(self):
        _, _, zones = _cli_draw(0, 100)
        # 2**zone_depth = 8 subtrees, plus one zone per corridor carved above
        # that depth.
        assert 8 <= len(set(zones.values())) <= 16
        assert sorted(set(zones.values())) == list(range(len(set(zones.values()))))


class TestTargetBand:
    def test_mean_statistics_in_band_at_100_regions(self):
        stats = [geg.layout_statistics(_cli_draw(seed, 100)[0]) for seed in range(20)]
        for key, (lo, hi) in geg.TARGET_BAND_100.items():
            mean = float(np.mean([s[key] for s in stats]))
            assert lo <= mean <= hi, f"{key} mean {mean:.3f} outside [{lo}, {hi}]"

    def test_emst_fallback_connected(self):
        for seed in range(5):
            G, coords = geg.generate_emst_graph(100, 0.1, 25.0, np.random.default_rng(seed))
            assert G.number_of_nodes() == 100 == len(coords)
            assert nx.is_connected(G)


def _run(tmp_path, name, *args):
    out = tmp_path / f"{name}.json"
    subprocess.run([sys.executable, str(SCRIPT), *args, "--output", str(out)],
                   check=True, capture_output=True)
    return out


class TestCli:
    def test_floorplan_metadata(self, tmp_path):
        out = _run(tmp_path, "fp", "--layout", "floorplan", "--n-regions", "40",
                   "--robot-location", "random", "--seed", "7")
        skel = json.loads(out.read_text())
        meta, graph = skel["_metadata"], skel["graph"]
        assert meta["layout"] == "floorplan" and meta["n_regions"] == 40
        assert 0.05 <= meta["door_extra"] <= 0.20
        names = {r["name"] for r in graph["regions"]}
        assert set(meta["zones"]) == names
        assert meta["community_assignments"] == meta["zones"]
        assert graph["robot_location"] in names
        G = nx.Graph()
        G.add_nodes_from(names)
        G.add_edges_from(map(tuple, graph["region_connections"]))
        assert nx.is_connected(G)

    # md5 of the pre-e22 script's output (generated before any edit).
    SBM_BASELINE = {
        ("default", 201): "167d8fe69b96f86f8b9a2c2b77a389d5",
        ("default", 202): "7d1715b1667f4fe32d68abf491102750",
        ("default", 203): "72afa1608b97ced49041900f5406d752",
        ("n60", 201): "5d1030e25320e77c45e18debd64956e9",
        ("n60", 202): "f289cdd3a14125a937e0f0a1bbf0c395",
        ("n60", 203): "63ca0a192cac0152257c8a9f625c31dd",
    }
    N60 = ("--n-communities", "6", "--nodes-per-community", "8",
           "--object-rate", "0.3", "--n-tasks", "18")

    @pytest.mark.parametrize("config,seed", sorted(SBM_BASELINE))
    def test_sbm_byte_identical(self, tmp_path, config, seed):
        extra = self.N60 if config == "n60" else ()
        out = _run(tmp_path, f"{config}_{seed}", "--seed", str(seed), *extra)
        assert hashlib.md5(out.read_bytes()).hexdigest() == self.SBM_BASELINE[(config, seed)]

    # md5 of floorplan skeletons written by the script before --door-tree
    # existed (geo_v2 shard4 flags, seeds 6001 / 7003; files on disk under
    # outputs/e22_geometric_scale/geo_v2_local/n_geo_v2/shard4/).
    GEO_V2_FLAGS = ("--layout", "floorplan", "--door-extra-min", "0.05", "--door-extra-max", "0.20",
                    "--corridor-bias", "0.3", "--zone-depth", "3", "--region-area", "25.0",
                    "--robot-location", "random", "--object-rate", "0.4",
                    "--description-prob", "0.05", "--n-tasks", "16")
    FLOORPLAN_BASELINE = {
        (6001, 40): "9181c5cdc09a3b7189744023260b64df",
        (7003, 70): "1a2c70af9bf39bf28e387afab1792182",
    }

    @pytest.mark.parametrize("seed,n_regions", sorted(FLOORPLAN_BASELINE))
    def test_floorplan_default_door_tree_byte_identical(self, tmp_path, seed, n_regions):
        for extra in ((), ("--door-tree", "mst")):
            out = _run(tmp_path, f"fp_{seed}_{len(extra)}", *self.GEO_V2_FLAGS,
                       "--n-regions", str(n_regions), "--seed", str(seed), *extra)
            assert hashlib.md5(out.read_bytes()).hexdigest() == \
                self.FLOORPLAN_BASELINE[(seed, n_regions)]

    def test_corridor_metadata(self, tmp_path):
        out = _run(tmp_path, "corr", "--layout", "floorplan", "--n-regions", "40",
                   "--door-tree", "corridor", "--corridor-branch-min", "0.1",
                   "--corridor-branch-max", "0.6", "--short-loop-rate-min", "0.05",
                   "--short-loop-rate-max", "0.15", "--seed", "7")
        meta = json.loads(out.read_text())["_metadata"]
        assert meta["door_tree"] == "corridor" and meta["door_extra"] is None
        assert 0.1 <= meta["corridor_branch"] <= 0.6
        assert 0.05 <= meta["short_loop_rate"] <= 0.15
        assert meta["short_loop_max_dist"] == 3
        assert meta["short_loop_doors"] == round(meta["short_loop_rate"] * 40)


def _corridor_draw(seed, n_regions, branch=0.2, rate=0.1, max_dist=3):
    return geg.generate_floorplan_graph(
        n_regions, None, 0.3, 3, 25.0, np.random.default_rng(seed), door_tree="corridor",
        corridor_branch=branch, short_loop_rate=rate, short_loop_max_dist=max_dist)[0]


class TestCorridorDoors:
    @pytest.mark.parametrize("n_regions", [30, 40, 60])
    def test_connected_tree_plus_k(self, n_regions):
        for seed in range(10):
            G = _corridor_draw(seed, n_regions)
            assert G.number_of_nodes() == n_regions and nx.is_connected(G)
            # n - 1 tree doors + k short-loop doors (k = round(rate * n) when the
            # plan has enough short candidates; never more).
            k = G.number_of_edges() - (n_regions - 1)
            assert 0 <= k <= round(0.1 * n_regions)

    def test_short_loop_doors_close_short_tree_paths(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            rooms = geg.bsp_rooms(40, 0.3, 3, rng)
            W = nx.Graph()
            W.add_nodes_from(range(len(rooms)))
            W.add_edges_from((i, j) for i in range(len(rooms)) for j in range(i + 1, len(rooms))
                             if geg._shared_wall(rooms[i], rooms[j]) >= geg.MIN_WALL)
            if not nx.is_connected(W):
                continue
            T = geg.corridor_tree(W, 0.3, rng)
            assert nx.is_tree(T) and all(W.has_edge(*e) for e in T.edges)
            G = geg.add_short_loop_doors(T, W, 0.15, 3, rng)
            extra = [e for e in G.edges if not T.has_edge(*e)]
            assert len(extra) == G.number_of_edges() - (len(G) - 1)
            for a, b in extra:
                assert W.has_edge(a, b)
                assert nx.shortest_path_length(T, a, b) <= 3

    def test_depth_first_is_thinner_than_mst(self):
        seeds = range(20)
        d_corr = [nx.diameter(_corridor_draw(s, 40, branch=0.0)) for s in seeds]
        d_mst = [geg.layout_statistics(_cli_draw(s, 40)[0])["diameter"] for s in seeds]
        assert np.median(d_corr) > np.median(d_mst)
