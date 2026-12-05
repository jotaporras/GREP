"""Build paired hospital and Pennovation evaluations that change only the goal mention.

The text control uses the existing named-goal hospital tasks and the two original
Pennovation sweeps. The treatment spells the destination with its exact region ID.
Validate both against the simulator oracle and tokenizer before exporting.
"""

import argparse
import json
import pathlib
import re

import transformers

from prism.data import compact_prompt
from prism.eval import path_validator
from prism.models import gnn_llm

REGION_MENTION = re.compile(
    r"(?<=route to )[^;]+?(?= without using | by passing through |;)"
)


def read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def make_pair(
    source: pathlib.Path, meta: pathlib.Path, out: pathlib.Path, tokenizer
) -> None:
    control = read_json(source)
    graph = control["graph"]
    truth = read_json(meta)["tasks"]
    regions = [r["name"] for r in graph["regions"]]
    names = [o["name"] for o in graph["objects"]] + regions
    variants = gnn_llm.node_token_variants(names, tokenizer)
    counts = []
    for condition in ("spoken", "literal"):
        tasks, matched = [], 0
        for task, oracle in zip(control["tasks"], truth, strict=True):
            goal = oracle["goal_node"]
            text = task["task"]
            (mention,) = REGION_MENTION.finditer(text)
            if condition == "literal":
                text = text[: mention.start()] + goal + text[mention.end() :]
            new_task = dict(task, task=text)
            assert task["init_node"] == oracle["init_node"]
            args = {
                "init_node": task["init_node"],
                "answer": task["answer"],
                "criterion": task["acceptance_criterion"],
                "task": text,
            }
            actual = path_validator.derive_targets(graph, **args)
            assert actual[:3] == (
                goal,
                [oracle["via_node"]] if oracle["via_node"] else [],
                [oracle["avoid_node"]] if oracle["avoid_node"] else [],
            )
            grade = path_validator.validate_structured(
                oracle["reference_route"], graph, **args
            )
            assert grade["structured_correct"] and grade["kind"] == "path"

            # Render via the evaluation compact prompt and the checkpoint template.
            # Restrict the span check to the user turn. The system graph lists the goal in both arms.
            episode_graph = dict(graph, robot_location=task["init_node"])
            msg = [
                {
                    "role": "user",
                    "content": f"task: {text}Scene graph:{json.dumps(episode_graph)}",
                }
            ]
            compact = compact_prompt.spine_to_compact_messages(
                msg,
                include_edges=False,
                include_tools=False,
                icl_examples=0,
                route_only=True,
            )
            assert compact[-1]["content"] == text
            rendered = tokenizer.apply_chat_template(
                compact, tokenize=False, add_generation_prompt=True
            )
            encoded = tokenizer(
                rendered, add_special_tokens=False, return_offsets_mapping=True
            )
            start = rendered.rindex(text)
            ids = [
                token
                for token, (a, b) in zip(
                    encoded["input_ids"], encoded["offset_mapping"]
                )
                if b > start and a < start + len(text)
            ]
            matches = gnn_llm.build_injection_map(ids, variants)
            matched += names.index(goal) in matches
            tasks.append(new_task)
        expected = len(truth) if condition == "literal" else 0
        assert matched == expected, (source, condition, matched, expected)
        counts.append(matched)
        folder = out / condition / "test_graphs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / source.name).write_text(
            json.dumps(dict(control, tasks=tasks), indent=2) + "\n"
        )
    print(
        f"{source.stem} — {len(truth)} oracle routes per arm, task goal spans {counts}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--penn", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = pathlib.Path("outputs/e22_geometric_scale")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        root / "handover/e22_geo_mix_greg_k54eyujs", local_files_only=True
    )
    for stem in ("hospital_v4_length_sweep", "hospital_v4_length_sweep_neutral"):
        make_pair(
            root / "diag_names/hosp_named_goal/test_graphs" / f"{stem}.json",
            pathlib.Path("data/hospital_graphs") / f"{stem}.sim_meta.json",
            args.out / "hospital",
            tokenizer,
        )
    for stem in ("pennovation_site71", "pennovation_site71_region_k"):
        make_pair(
            args.penn / f"{stem}.json",
            args.penn / f"{stem}.sim_meta.json",
            args.out / "pennovation",
            tokenizer,
        )


if __name__ == "__main__":
    main()
