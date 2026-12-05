"""Measure object ordering and cross-draw region identity for the frozen e22a graph channel."""

import argparse
import collections
import csv
import json
import pathlib

import torch
from torch import nn

from prism.data import utils
from prism.models import gt

ROOT = pathlib.Path("outputs/e22_geometric_scale")
CHECKPOINT = ROOT / "handover/e22_geo_mix_greg_k54eyujs"


def graph_ordered(graph: dict) -> bool:
    hosts = dict(graph["object_connections"])
    positions = {r["name"]: i for i, r in enumerate(graph["regions"])}
    ranks = [positions[hosts[o["name"]]] for o in graph["objects"]]
    return ranks == sorted(ranks)


def training_order(path: pathlib.Path) -> dict:
    counts = collections.Counter()
    for row in json.loads(path.read_text()):
        (turn,) = [
            m["content"]
            for m in row["conversations"]
            if m["role"] == "user" and "Scene graph:" in m["content"]
        ]
        graph = json.loads(turn.split("Scene graph:", 1)[1])
        counts[graph_ordered(graph)] += 1
    return {"ordered": counts[True], "total": counts.total()}


@torch.inference_mode()
def identity_probe(
    graph: dict, tower: nn.Module, weights: dict, draws: int, pairs: list
) -> dict:
    regions = [r["name"] for r in graph["regions"]]
    data = utils.scene_graph_dict_to_pyg(graph, edge_weights="binary")
    indices = [data.node_names.index(n) for n in regions]
    goal = [regions.index(g) for g, e in pairs]
    wrong_end = [regions.index(e) for g, e in pairs]
    banks = []
    for seed in range(4210, 4210 + draws * 2):
        torch.manual_seed(seed)
        psi = tower.forward_taps(data, n_blocks=0)[indices, 0]
        projected = nn.functional.linear(
            psi, weights["pf_proj"]["0.weight"], weights["pf_proj"]["0.bias"]
        )
        # Cosine cancels the positive per-row RMS divisor and shared scalar gate.
        banks.append(
            nn.functional.normalize(
                (projected * weights["pf_norm"]["0.weight"]).double()
            )
        )
    banks = torch.stack(banks)
    same = banks @ banks.transpose(1, 2)
    diagonal = same.diagonal(dim1=1, dim2=2)
    assert torch.allclose(diagonal, torch.ones_like(diagonal), atol=1e-12, rtol=0)
    identity = torch.eye(len(regions), dtype=torch.bool)
    other = same.masked_fill(identity, -torch.inf).amax(dim=2)
    assert (diagonal >= other - 1e-12).all()
    cross = banks[::2] @ banks[1::2].transpose(1, 2)
    assert torch.isfinite(cross).all()
    return {
        "same_draw_ties_within_1e-12": int((diagonal <= other + 1e-12).sum()),
        "correct": int(
            (
                cross.diagonal(dim1=1, dim2=2)
                > cross.masked_fill(identity, -torch.inf).amax(dim=2) + 1e-12
            ).sum()
        ),
        "comparisons": draws * len(regions),
        "wrong_end_beats_goal": int(
            (cross[:, goal, wrong_end] > cross[:, goal, goal]).sum()
        ),
        "wrong_end_comparisons": draws * len(pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=pathlib.Path, required=True)
    parser.add_argument("--penn", type=pathlib.Path, required=True)
    parser.add_argument("--draw-pairs", type=int, default=16)
    args = parser.parse_args()
    config = json.loads((CHECKPOINT / "train_config.json").read_text())
    assert (
        config["edge_weights"] == "binary"
        and config["gnn"]["post_fusion_hop_taps"] == "first"
    )
    weights = torch.load(CHECKPOINT / "gnn_weights.pt", map_location="cpu")
    torch.set_num_threads(3)
    tower = gt.build_psi_producer(config["gnn"]).eval()
    tower.load_state_dict(weights["pe_model"])
    with args.routes.open() as stream:
        pairs = [
            (r["goal"], r["end"])
            for r in csv.DictReader(stream, delimiter="\t")
            if r["evaluation"].startswith("hosp_")
            and r["correct"] == "False"
            and r["valid_from_start"] == "True"
        ]
    for corpus in ("mix", "thin"):
        path = (
            ROOT / f"geo_v2_local/n_geo_v2_{corpus}/split/formatted_all_new__train.json"
        )
        print(f"{corpus} ordered rows {training_order(path)}", flush=True)
    thin = sorted(
        (ROOT / "geo_v2_local/geo_thin_scale/n0040/test_graphs").glob("*.json")
    )
    assert len(thin) == 8
    hospital = pathlib.Path("data/hospital_graphs/hospital_v4_length_sweep.json")
    for path in [hospital, args.penn / "pennovation_site71.json", *thin]:
        graph = json.loads(path.read_text())["graph"]
        result = identity_probe(
            graph, tower, weights, args.draw_pairs, pairs if path == hospital else []
        )
        order = graph_ordered(graph) if graph["objects"] else "no objects"
        print(
            f"{path.stem} objects in host order {order}, identity {result}", flush=True
        )


if __name__ == "__main__":
    main()
