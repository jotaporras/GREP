"""Pair saved v4 hospital sweeps by physical route and regrade raw route-only answers.

Outputs one TSV row per evaluation and the pairs for which changing the goal at
a fixed start gave the identical answer. Run at repo root in GREP-PRISM-v3.
"""

import argparse
import csv
import itertools
import json
import pathlib
import re

import networkx as nx

ROOT = pathlib.Path("outputs/e22_geometric_scale")
DIAG = ROOT / "diag_names"
HOSP = pathlib.Path("data/hospital_graphs")
SWEEP = "hospital_v4_length_sweep"
RUN = "e22_geo_mix_greg_k54eyujs"
VARIANTS = (
    "hosp_base",
    "hosp_named_goal",
    "hosp_obj_hint",
    "hosp_named_shuffled",
    "hosp_number",
    "hosp_code",
    "hosp_prefix_alt",
    "hosp_random",
)
TWO_FILES = {"hosp_base", "hosp_named_goal", "hosp_obj_hint"}


def read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def write_tsv(path: pathlib.Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def audit_file(
    result: pathlib.Path, source: pathlib.Path, canonical: dict, oracle: list
) -> list[dict]:
    payload = read_json(source)
    graph = payload["graph"]
    by_coords = {tuple(r["coords"]): r["name"] for r in canonical["regions"]}
    to_canonical = {r["name"]: by_coords[tuple(r["coords"])] for r in graph["regions"]}
    assert (
        len(set(to_canonical.values()))
        == len(to_canonical)
        == len(canonical["regions"])
    )
    network = nx.Graph(canonical["region_connections"])
    assert {
        frozenset((to_canonical[a], to_canonical[b]))
        for a, b in graph["region_connections"]
    } == {frozenset(edge) for edge in network.edges}
    assert {o: to_canonical[r] for o, r in graph["object_connections"]} == dict(
        canonical["object_connections"]
    )
    hosts = dict(canonical["object_connections"])
    full_network = network.copy()
    full_network.add_edges_from(hosts.items())
    runs = read_json(result)
    assert len(oracle) == len(payload["tasks"]) == runs["num_samples"]
    assert sorted(s["idx"] for s in runs["samples"]) == list(range(len(oracle)))
    rows = []
    for sample in runs["samples"]:
        i = sample["idx"]
        task, truth = payload["tasks"][i], oracle[i]
        start, goal = truth["init_node"], truth["goal_node"]
        assert sample["task"] == task["task"] and sample["answer_key"] == task["answer"]
        assert (
            to_canonical[task["init_node"]] == start
            and to_canonical[sample["path_metrics"]["goal"]] == goal
        )
        assert truth["via_node"] is None and truth["avoid_node"] is None
        (action,) = sample["response"]["plan"]
        assert action[0] == "answer"
        # The evaluator accepts a final dangling arrow. Keep unknown names in the
        # raw walk so that a nonexistent edge makes the independent grade fail.
        path = [
            to_canonical.get(v, v)
            for v in re.split(r"\s*->\s*", action[1].strip())
            if v
        ]
        end = path[-1]
        valid = path[0] == start and all(
            network.has_edge(a, b) for a, b in itertools.pairwise(path)
        )
        ends_at_goal = end == goal or (
            len(path) > 1 and path[-2] == goal and hosts.get(end) == goal
        )
        ok = (
            path[0] == start
            and ends_at_goal
            and all(full_network.has_edge(a, b) for a, b in itertools.pairwise(path))
        )
        assert ok == sample["correct"], (result, i, action)
        hops = nx.shortest_path_length(network, start, goal)
        assert hops == truth["hops"]
        prefix = (
            valid
            and len(path) - 1 + nx.shortest_path_length(network, end, goal) == hops
        )
        rows.append(
            {
                "evaluation": result.parent.name,
                "graph": result.stem,
                "task_id": i,
                "task": sample["task"],
                "start": start,
                "goal": goal,
                "goal_object": truth["goal_object"],
                "oracle_hops": hops,
                "goal_degree": network.degree(goal),
                "goal_eccentricity": nx.eccentricity(network, goal),
                "start_at_file_robot": (start == canonical["robot_location"]),
                "end": end,
                "valid_from_start": valid,
                "correct": ok,
                "shortest_prefix": prefix,
                "raw_answer": action[1],
                "physical_path": " -> ".join(path),
            }
        )
    assert sum(row["correct"] for row in rows) == runs["num_correct"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN)
    parser.add_argument(
        "--variant-suffix",
        default="",
        help="Use _rep2 for the second name-variant pass.",
    )
    parser.add_argument(
        "--set-c", nargs="*", default=[], help="Directories in postfix_results/<run>."
    )
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    oracle = read_json(HOSP / f"{SWEEP}.sim_meta.json")["tasks"]
    canonical = read_json(HOSP / f"{SWEEP}.json")["graph"]
    results = {
        v + args.variant_suffix: (DIAG / "results" / args.run, v) for v in VARIANTS
    }
    results.update(
        {
            name: (ROOT / "postfix_results" / args.run, "hosp_base")
            for name in args.set_c
        }
    )
    rows, pairs = [], []
    for evaluation, (root, source_variant) in results.items():
        stems = (SWEEP, SWEEP + "_neutral") if source_variant in TWO_FILES else (SWEEP,)
        for stem in stems:
            filename = stem + ".json"
            batch = audit_file(
                root / evaluation / filename,
                DIAG / source_variant / "test_graphs" / filename,
                canonical,
                oracle,
            )
            rows.extend(batch)
            for left, right in itertools.combinations(batch, 2):
                if (
                    left["start"] == right["start"]
                    and left["goal"] != right["goal"]
                    and left["raw_answer"] == right["raw_answer"]
                ):
                    pairs.append(
                        {
                            "evaluation": evaluation,
                            "graph": stem,
                            "left": left["task_id"],
                            "right": right["task_id"],
                            "start": left["start"],
                            "goal_left": left["goal"],
                            "goal_right": right["goal"],
                            "end": left["end"],
                            "answer": left["raw_answer"],
                        }
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out / "routes.tsv", rows, list(rows[0]))
    write_tsv(
        args.out / "same_answer.tsv",
        pairs,
        [
            "evaluation",
            "graph",
            "left",
            "right",
            "start",
            "goal_left",
            "goal_right",
            "end",
            "answer",
        ],
    )
    print(f"Regraded {len(rows)} saved routes. Found {len(pairs)} same-answer pairs.")


if __name__ == "__main__":
    main()
