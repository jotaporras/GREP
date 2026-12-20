"""E23 paired accuracy, latency, VRAM, and decode-hook benchmark driver.

Supports:
  1. 31B slowdown diagnosis (e22 vs e22a vs e22a+repeat) including optional
     --fixed-decode-tokens 64 replay to isolate per-token decode & hook cost.
  2. Paired accuracy evaluation across Hospital Set C, standard floor plans, and
     the direct/avoid/via instruction suite with shared per-task probe seeds.
  3. Single-GPU latency & VRAM profiling (TTFT, decode tok/s, peak allocated &
     reserved VRAM, device-wide memory, OOMs, and offload check).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

# Set CUDA_VISIBLE_DEVICES before importing torch when --device >= 0.
_early = argparse.ArgumentParser(add_help=False)
_early.add_argument("--device", type=int, default=0)
_early_args, _ = _early.parse_known_args()
if _early_args.device >= 0:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_early_args.device)

import networkx as nx
import numpy as np
import torch

from prism.data import compact_prompt
from prism.data import data as prism_data
from prism.data import utils as data_utils
from prism.eval import checkpoint
from prism.eval import path_validator
from prism.models import gnn_llm
from prism.models import inference


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_map_info(model) -> tuple[dict, int]:
    core = gnn_llm.core_graph_model(model)
    dmap = getattr(core.llm, "hf_device_map", None)
    if dmap is None:
        devs = {str(p.device) for p in model.parameters()}
        cpu_count = sum(1 for d in devs if d == "cpu")
        return {"devices": sorted(devs)}, cpu_count
    counts: dict[str, int] = {}
    cpu_count = 0
    for _, v in dmap.items():
        k = str(v)
        counts[k] = counts.get(k, 0) + 1
        if k in ("cpu", "disk"):
            cpu_count += 1
    return counts, cpu_count


def _shortest_feasible_hops(G: nx.Graph, start: str, goal: str, waypoints: list[str], avoid: list[str]) -> int | None:
    if start not in G or goal not in G:
        return None
    G_work = G.copy()
    G_work.remove_nodes_from([n for n in avoid if n in G_work])
    stops = [start] + list(waypoints) + [goal]
    total = 0
    for u, v in zip(stops[:-1], stops[1:]):
        if u not in G_work or v not in G_work or not nx.has_path(G_work, u, v):
            return None
        total += int(nx.shortest_path_length(G_work, u, v))
    return total


def _classify_task(sg: dict, task: dict) -> tuple[str, str, int | None, list[str] | None]:
    goal, waypoints, avoid, _, kind = path_validator.derive_targets(
        sg,
        init_node=task["init_node"],
        answer=task.get("answer"),
        criterion=task.get("acceptance_criterion"),
        task=task["task"],
    )
    obj_names = {o["name"] for o in sg.get("objects", [])}
    task_text = task["task"]
    goal_type = "object" if any(o in task_text for o in obj_names) else "region"
    if avoid and waypoints:
        constraint = "avoid+via"
    elif avoid:
        constraint = "avoid"
    elif waypoints:
        constraint = "via"
    else:
        constraint = "direct"

    G = path_validator.build_graph(sg)
    hops = _shortest_feasible_hops(G, task["init_node"], goal, waypoints, avoid) if goal else None
    oracle = None
    if goal and hops is not None:
        G_work = G.copy()
        G_work.remove_nodes_from([n for n in avoid if n in G_work])
        stops = [task["init_node"]] + list(waypoints) + [goal]
        oracle = [stops[0]]
        for u, v in zip(stops[:-1], stops[1:]):
            oracle.extend(nx.shortest_path(G_work, u, v)[1:])
    return goal_type, constraint, hops, oracle


def _failure_mode(grade: dict, stop_reason: str) -> str:
    if stop_reason in ("oom", "error"):
        return stop_reason
    if grade.get("structured_correct"):
        return "ok"
    if not grade.get("parsed_nodes"):
        return "no_route"
    if not grade.get("full_path_valid"):
        return "invalid_edge"
    if not grade.get("start_goal_ok"):
        return "wrong_dest"
    if not grade.get("avoid_ok", True):
        return "avoid_violation"
    if not grade.get("waypoints_ok", True):
        return "via_violation"
    return "other"


def _build_prompt_ids(sg: dict, task: dict, tokenizer, *, repeat: bool, keep_robot_location: bool):
    sg_prompt = dict(sg)
    if not keep_robot_location and not task.get("keep_robot_location", False):
        sg_prompt["robot_location"] = task["init_node"]
    # Build the exact same compact messages as GraphAugmentedInMemoryLLM.query_llm.
    sys_content = compact_prompt._system_content(
        sg_prompt,
        include_edges=False,
        include_tools=False,
        route_only=True,
        repeat_region_list=repeat,
    )
    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": task["task"].strip()},
    ]
    enc = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    return sg_prompt, enc["input_ids"], enc["attention_mask"]


def _run_one_task(
    graph_model,
    tokenizer,
    sg: dict,
    task: dict,
    *,
    repeat: bool,
    keep_robot_location: bool,
    edge_weights: str,
    injection_scope: str,
    max_new_tokens: int,
    seed: int,
    fixed_decode_tokens: int,
    oracle_nodes: list[str] | None,
) -> dict:
    device = next(graph_model.parameters()).device
    sg_prompt, input_ids, attention_mask = _build_prompt_ids(
        sg, task, tokenizer, repeat=repeat, keep_robot_location=keep_robot_location
    )
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    input_tokens = int(input_ids.shape[1])

    _seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_total_0 = time.perf_counter()

    # Graph setup (PyG, node token variants, injection map, structural bias, pf signal).
    t_setup_0 = time.perf_counter()
    pyg_graph = data_utils.scene_graph_dict_to_pyg(sg_prompt, edge_weights=edge_weights)
    input_ids_list = input_ids[0].tolist()
    node_token_seqs = gnn_llm.node_token_variants(pyg_graph.node_names, tokenizer)
    scope_start = gnn_llm.find_last_graph_scope(input_ids_list, tokenizer)
    injection_map = gnn_llm.build_injection_map(
        input_ids_list, node_token_seqs, scope_start=scope_start
    )
    prompt_len = input_ids.shape[1]

    hook_handle = None
    pre_timer_handle = None
    post_timer_handle = None
    step_state = {
        "call_idx": 0,
        "t_step": 0.0,
        "prefill_ms": 0.0,
        "decode_step_ms": [],
        "decode_hook_ms": 0.0,
        "decode_hook_calls": 0,
    }

    def _llm_pre(module, args, kwargs):
        torch.cuda.synchronize(device)
        step_state["t_step"] = time.perf_counter()

    def _llm_post(module, args, kwargs, output):
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - step_state["t_step"]) * 1000.0
        if step_state["call_idx"] == 0:
            step_state["prefill_ms"] = dt_ms
        else:
            step_state["decode_step_ms"].append(dt_ms)
        step_state["call_idx"] += 1

    with torch.no_grad():
        graph_model._struct_bias = graph_model.build_structural_mask(
            prompt_len, [pyg_graph], [injection_map], device, permutation=None
        )
        if getattr(graph_model, "_post_fusion", False):
            graph_model._pf_signal = graph_model.build_pf_signal(
                prompt_len, [pyg_graph], [injection_map], device, permutation=None
            )
        if injection_scope == "decode_consistent":
            injector = gnn_llm.MaskDecodeInjector(
                graph_model, pyg_graph, injection_map, prompt_len, node_token_seqs, permutation=None
            )

            def _timed_injector_hook(module, args, kwargs):
                t_h = time.perf_counter()
                out = injector.pre_hook(module, args, kwargs)
                # Count only cached single-token decode calls.
                inp = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
                if inp is not None and inp.shape[1] == 1:
                    step_state["decode_hook_ms"] += (time.perf_counter() - t_h) * 1000.0
                    step_state["decode_hook_calls"] += 1
                return out

            hook_handle = graph_model.llm.register_forward_pre_hook(
                _timed_injector_hook, with_kwargs=True
            )
        torch.cuda.synchronize(device)
        graph_setup_ms = (time.perf_counter() - t_setup_0) * 1000.0

        pre_timer_handle = graph_model.llm.register_forward_pre_hook(_llm_pre, with_kwargs=True)
        post_timer_handle = graph_model.llm.register_forward_hook(_llm_post, with_kwargs=True)

        if fixed_decode_tokens > 0:
            # Fixed-token replay: run prefill once, then feed fixed token sequence
            # through cached 1-token steps with the live decode hook active.
            replay_str = " -> ".join(oracle_nodes) if oracle_nodes else " -> ".join(pyg_graph.node_names[:16])
            replay_ids = tokenizer(replay_str, add_special_tokens=False)["input_ids"]
            while len(replay_ids) < fixed_decode_tokens:
                replay_ids = replay_ids + replay_ids
            replay_ids = replay_ids[:fixed_decode_tokens]

            out = graph_model.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            for step_i, tok_id in enumerate(replay_ids):
                step_inp = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                step_mask = torch.ones((1, prompt_len + step_i + 1), dtype=torch.long, device=device)
                out = graph_model.llm(
                    input_ids=step_inp,
                    attention_mask=step_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = out.past_key_values
            gen_ids = torch.tensor([replay_ids], dtype=torch.long, device=device)
            stop_reason = "fixed_replay"
        else:
            outputs = graph_model.llm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids = outputs[:, prompt_len:]
            n_gen = int(gen_ids.shape[1])
            eos_id = tokenizer.eos_token_id
            last_id = int(gen_ids[0, -1].item()) if n_gen > 0 else -1
            stop_reason = "eos" if (n_gen < max_new_tokens or last_id == eos_id) else "max_new_tokens"

    pre_timer_handle.remove()
    post_timer_handle.remove()
    if hook_handle is not None:
        hook_handle.remove()
        graph_model._decode_bias_row = None
    graph_model._struct_bias = None
    if getattr(graph_model, "_post_fusion", False):
        graph_model._pf_signal = None
        graph_model._pf_decode_vec = None

    torch.cuda.synchronize(device)
    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
    free_b, total_b = torch.cuda.mem_get_info(device)
    device_used_mb = (total_b - free_b) / (1024**2)
    device_total_mb = total_b / (1024**2)

    raw_output = tokenizer.batch_decode(
        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    output_tokens = int(gen_ids.shape[1])
    decode_ms = float(sum(step_state["decode_step_ms"]))
    decode_steps = len(step_state["decode_step_ms"])
    decode_tok_per_s = (decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stop_reason": stop_reason,
        "graph_setup_ms": round(graph_setup_ms, 3),
        "prefill_ms": round(step_state["prefill_ms"], 3),
        "decode_ms": round(decode_ms, 3),
        "decode_steps": decode_steps,
        "decode_ms_per_tok": round(decode_ms / decode_steps, 3) if decode_steps > 0 else 0.0,
        "decode_tok_per_s": round(decode_tok_per_s, 3),
        "decode_hook_ms": round(step_state["decode_hook_ms"], 3),
        "decode_hook_ms_per_tok": (
            round(step_state["decode_hook_ms"] / step_state["decode_hook_calls"], 3)
            if step_state["decode_hook_calls"] > 0
            else 0.0
        ),
        "decode_hook_calls": step_state["decode_hook_calls"],
        "total_ms": round(total_ms, 3),
        "peak_alloc_mb": round(peak_alloc_mb, 1),
        "peak_reserved_mb": round(peak_reserved_mb, 1),
        "device_mem_used_mb": round(device_used_mb, 1),
        "device_mem_total_mb": round(device_total_mb, 1),
        "raw_output": raw_output,
    }


def _summarize(rows: list[dict], meta: dict) -> dict:
    completed = [r for r in rows if r["stop_reason"] not in ("oom", "error")]
    ooms = sum(1 for r in rows if r["stop_reason"] == "oom")
    errors = sum(1 for r in rows if r["stop_reason"] == "error")
    cap_hits = sum(1 for r in rows if r["stop_reason"] == "max_new_tokens")
    n = len(rows)
    n_ok = sum(1 for r in rows if r.get("structured_correct"))

    def _pcts(key: str) -> dict:
        vals = [r[key] for r in completed if r.get(key) is not None]
        if not vals:
            return {"p50": None, "p95": None, "mean": None, "max": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "mean": round(float(a.mean()), 2),
            "max": round(float(a.max()), 2),
        }

    by_constraint: dict[str, dict] = {}
    for c in sorted({r["constraint"] for r in rows}):
        sub = [r for r in rows if r["constraint"] == c]
        by_constraint[c] = {
            "total": len(sub),
            "correct": sum(1 for r in sub if r.get("structured_correct")),
            "acc": round(sum(1 for r in sub if r.get("structured_correct")) / max(1, len(sub)), 4),
        }

    by_failure: dict[str, int] = {}
    for r in rows:
        fm = r["failure_mode"]
        by_failure[fm] = by_failure.get(fm, 0) + 1

    ok_excess = [r["excess_hops"] for r in rows if r.get("structured_correct") and r.get("excess_hops") is not None]
    loops_total = sum(1 for r in rows if r.get("has_loop"))

    return {
        "meta": meta,
        "total_tasks": n,
        "completed_tasks": len(completed),
        "oom_count": ooms,
        "error_count": errors,
        "cap_hit_count": cap_hits,
        "correct": n_ok,
        "accuracy": round(n_ok / max(1, n), 4),
        "valid_walks": sum(1 for r in rows if r.get("full_path_valid")),
        "loops_count": loops_total,
        "mean_excess_hops_on_success": round(float(np.mean(ok_excess)), 3) if ok_excess else None,
        "by_constraint": by_constraint,
        "by_failure_mode": by_failure,
        "input_tokens": _pcts("input_tokens"),
        "output_tokens": _pcts("output_tokens"),
        "total_ms": _pcts("total_ms"),
        "graph_setup_ms": _pcts("graph_setup_ms"),
        "prefill_ms": _pcts("prefill_ms"),
        "decode_ms": _pcts("decode_ms"),
        "decode_ms_per_tok": _pcts("decode_ms_per_tok"),
        "decode_tok_per_s": _pcts("decode_tok_per_s"),
        "decode_hook_ms": _pcts("decode_hook_ms"),
        "decode_hook_ms_per_tok": _pcts("decode_hook_ms_per_tok"),
        "peak_alloc_mb": _pcts("peak_alloc_mb"),
        "peak_reserved_mb": _pcts("peak_reserved_mb"),
        "device_mem_used_mb": _pcts("device_mem_used_mb"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--graphs", required=True, help="JSON file, directory, or glob.")
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--output-summary", required=True)
    p.add_argument("--four-bit", action="store_true", default=False)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeat", type=int, choices=[0, 1], default=0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--keep-robot-location", action="store_true", default=False)
    p.add_argument("--max-tasks", type=int, default=0, help="0 = all tasks.")
    p.add_argument("--fixed-decode-tokens", type=int, default=0, help=">0 replays N fixed tokens.")
    p.add_argument("--warmup-tasks", type=int, default=1)
    args = p.parse_args()

    os.environ["GREP_JUDGE"] = "0"
    os.environ["GREP_PATH_RESCUE"] = "0"
    os.environ["PRISM_DISABLE_SPINE_TOOLS"] = "1"
    os.environ["PRISM_REPEAT_REGION_LIST"] = str(args.repeat)
    os.environ["PRISM_EVAL_MAX_NEW_TOKENS"] = str(args.max_new_tokens)

    t_load_0 = time.perf_counter()
    model, tokenizer, is_gnn = checkpoint.load_checkpoint(
        args.checkpoint, four_bit=args.four_bit, device=args.device
    )
    if not is_gnn:
        raise RuntimeError(f"Expected a GNN checkpoint, got plain LLM at {args.checkpoint}")
    graph_model = gnn_llm.core_graph_model(model)
    device = next(graph_model.parameters()).device
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t_load_0

    gnn_cfg = checkpoint.load_gnn_config(args.checkpoint)
    edge_weights = checkpoint.resolve_edge_weights(args.checkpoint)
    injection_scope = checkpoint.resolve_injection_scope(args.checkpoint)
    dmap_counts, cpu_offload = _device_map_info(model)

    graphs_target = args.graphs
    if os.path.isdir(graphs_target) and os.path.isdir(os.path.join(graphs_target, "test_graphs")):
        graphs_target = os.path.join(graphs_target, "test_graphs")
    graph_files = prism_data._resolve_graph_files(graphs_target)
    task_items = []
    for gf in graph_files:
        stem = os.path.splitext(os.path.basename(gf))[0]
        with open(gf) as f:
            payload = json.load(f)
        sg = payload["graph"]
        for t_idx, task in enumerate(payload["tasks"]):
            task_items.append((stem, gf, sg, t_idx, task))
    if args.max_tasks > 0:
        task_items = task_items[: args.max_tasks]

    # Cold-start warmup (logged separately, not included in measured rows).
    cold_start_ms = None
    if args.warmup_tasks > 0 and task_items:
        _, _, w_sg, _, w_task = task_items[0]
        _, _, _, w_oracle = _classify_task(w_sg, w_task)
        w_res = _run_one_task(
            graph_model,
            tokenizer,
            w_sg,
            w_task,
            repeat=bool(args.repeat),
            keep_robot_location=args.keep_robot_location,
            edge_weights=edge_weights,
            injection_scope=injection_scope,
            max_new_tokens=min(16, args.max_new_tokens),
            seed=args.seed,
            fixed_decode_tokens=min(8, args.fixed_decode_tokens) if args.fixed_decode_tokens else 0,
            oracle_nodes=w_oracle,
        )
        cold_start_ms = w_res["total_ms"]
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_summary)), exist_ok=True)

    rows = []
    with open(args.output_jsonl, "w") as fout:
        for global_i, (stem, gf, sg, t_idx, task) in enumerate(task_items):
            task_seed = args.seed + global_i
            goal_type, constraint, shortest_hops, oracle_nodes = _classify_task(sg, task)
            try:
                run_rec = _run_one_task(
                    graph_model,
                    tokenizer,
                    sg,
                    task,
                    repeat=bool(args.repeat),
                    keep_robot_location=args.keep_robot_location,
                    edge_weights=edge_weights,
                    injection_scope=injection_scope,
                    max_new_tokens=args.max_new_tokens,
                    seed=task_seed,
                    fixed_decode_tokens=args.fixed_decode_tokens,
                    oracle_nodes=oracle_nodes,
                )
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                run_rec = {
                    "input_tokens": None,
                    "output_tokens": 0,
                    "stop_reason": "oom",
                    "graph_setup_ms": None,
                    "prefill_ms": None,
                    "decode_ms": None,
                    "decode_steps": 0,
                    "decode_ms_per_tok": None,
                    "decode_tok_per_s": None,
                    "decode_hook_ms": None,
                    "decode_hook_ms_per_tok": None,
                    "decode_hook_calls": 0,
                    "total_ms": None,
                    "peak_alloc_mb": None,
                    "peak_reserved_mb": None,
                    "device_mem_used_mb": None,
                    "device_mem_total_mb": None,
                    "raw_output": f"OOM: {exc}",
                }

            grade = (
                path_validator.evaluate_sample(
                    task["task"],
                    run_rec["raw_output"],
                    sg,
                    init_node=task["init_node"],
                    acceptance_criterion=task.get("acceptance_criterion"),
                    answer=task.get("answer"),
                )
                if run_rec["stop_reason"] not in ("oom", "error")
                else {}
            )
            parsed = grade.get("parsed_nodes", [])
            has_loop = len(parsed) != len(set(parsed))
            emitted_hops = max(0, len(parsed) - 1) if parsed else None
            excess_hops = (
                (emitted_hops - shortest_hops)
                if (emitted_hops is not None and shortest_hops is not None)
                else None
            )

            row = {
                "global_idx": global_i,
                "graph_id": stem,
                "graph_file": gf,
                "n_regions": len(sg["regions"]),
                "task_idx": t_idx,
                "task": task["task"],
                "init_node": task["init_node"],
                "goal_type": goal_type,
                "constraint": constraint,
                "shortest_feasible_hops": shortest_hops,
                "checkpoint": args.checkpoint,
                "base_model": gnn_cfg["base_model"],
                "model_revision": gnn_cfg.get("base_model_revision"),
                "four_bit": args.four_bit,
                "prompt_mode": "repeat" if args.repeat else "single",
                "seed": task_seed,
                "device_map": dmap_counts,
                "cpu_offload_modules": cpu_offload,
                **run_rec,
                "parsed_nodes": parsed,
                "structured_correct": bool(grade.get("structured_correct", False)),
                "full_path_valid": bool(grade.get("full_path_valid", False)),
                "start_goal_ok": bool(grade.get("start_goal_ok", False)),
                "waypoints_ok": bool(grade.get("waypoints_ok", False)),
                "avoid_ok": bool(grade.get("avoid_ok", False)),
                "has_loop": has_loop,
                "emitted_hops": emitted_hops,
                "excess_hops": excess_hops,
                "failure_mode": _failure_mode(grade, run_rec["stop_reason"]),
            }
            rows.append(row)
            fout.write(json.dumps(row) + "\n")
            fout.flush()

            if (global_i + 1) % 10 == 0 or (global_i + 1) == len(task_items):
                acc_so_far = sum(1 for r in rows if r["structured_correct"]) / len(rows)
                print(
                    f"[{global_i + 1}/{len(task_items)}] {stem}#{t_idx} "
                    f"in={row['input_tokens']} out={row['output_tokens']} "
                    f"tot={row['total_ms']}ms pre={row['prefill_ms']}ms "
                    f"dec={row['decode_ms']}ms hook={row['decode_hook_ms']}ms "
                    f"ok={row['structured_correct']} (running acc={acc_so_far:.3f})",
                    flush=True,
                )

    meta = {
        "checkpoint": args.checkpoint,
        "base_model": gnn_cfg["base_model"],
        "model_revision": gnn_cfg.get("base_model_revision"),
        "graphs": args.graphs,
        "four_bit": args.four_bit,
        "prompt_mode": "repeat" if args.repeat else "single",
        "max_new_tokens": args.max_new_tokens,
        "fixed_decode_tokens": args.fixed_decode_tokens,
        "keep_robot_location": args.keep_robot_location,
        "seed": args.seed,
        "gpu_name": torch.cuda.get_device_name(device),
        "load_s": round(load_s, 2),
        "cold_start_ms": cold_start_ms,
        "device_map": dmap_counts,
        "cpu_offload_modules": cpu_offload,
    }
    summary = _summarize(rows, meta)
    with open(args.output_summary, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
