"""E23 Step 3: Verify smoke checkpoint, parameter updates, 400-region step,
save/reload logit equivalence, and standalone route grader.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import networkx as nx
import numpy as np
import torch
from safetensors.torch import load_file

from prism.data import compact_prompt
from prism.data import utils as data_utils
from prism.eval import checkpoint
from prism.eval import path_validator
from prism.models import gnn_llm


def _check_updates(smoke_dir: str, stage1_lora_dir: str) -> dict:
    with open(os.path.join(smoke_dir, "adapter_config.json")) as f:
        acfg = json.load(f)
    with open(os.path.join(smoke_dir, "train_config.json")) as f:
        tcfg = json.load(f)

    s1_lora = load_file(os.path.join(stage1_lora_dir, "adapter_model.safetensors"))
    s2_lora = load_file(os.path.join(smoke_dir, "adapter_model.safetensors"))
    s1_norm = {k.replace("base_model.model.llm.", "base_model.model.", 1): v for k, v in s1_lora.items()}
    lora_changed = 0
    lora_max_diff = 0.0
    for k, v2 in s2_lora.items():
        v1 = s1_norm[k.replace("base_model.model.llm.", "base_model.model.", 1)]
        diff = float((v2.float() - v1.float()).abs().max().item())
        if diff > 0.0:
            lora_changed += 1
        if diff > lora_max_diff:
            lora_max_diff = diff

    gw = torch.load(os.path.join(smoke_dir, "gnn_weights.pt"), map_location="cpu")
    init_levels = torch.tensor(gnn_llm.hop_table_level_init(3), dtype=torch.float32)
    mask_level = gw["mask_level"].float()
    mask_level_diff = float((mask_level - init_levels).abs().max().item())

    pf_gain = gw["pf_gain"].float()
    pf_gain_diff = float((pf_gain - 1.0).abs().max().item())
    pf_ch_gain = gw["pf_ch_gain"].float()
    pf_ch_gain_diff = float((pf_ch_gain - 1.0).abs().max().item())
    pf_norm_max = max(float(v.float().abs().max().item()) for v in gw["pf_norm"].values())

    return {
        "adapter_base_model": acfg["base_model_name_or_path"],
        "train_config_base_model": tcfg["base_model"],
        "train_config_revision": tcfg.get("base_model_revision"),
        "mask_form": tcfg["gnn"]["mask_form"],
        "post_fusion_hop_taps": tcfg["gnn"]["post_fusion_hop_taps"],
        "lora_tensors_total": len(s2_lora),
        "lora_tensors_changed": lora_changed,
        "lora_max_abs_diff_vs_stage1": lora_max_diff,
        "mask_level": [round(x, 6) for x in mask_level.tolist()],
        "mask_level_max_abs_diff_vs_init": mask_level_diff,
        "pf_gain_len": int(pf_gain.numel()),
        "pf_gain_max_abs_diff_vs_1": pf_gain_diff,
        "pf_ch_gain_max_abs_diff_vs_1": pf_ch_gain_diff,
        "pf_norm_weight_max_abs": pf_norm_max,
    }


def _build_fixed_batch(graph_file: str, tokenizer, device: torch.device):
    with open(graph_file) as f:
        payload = json.load(f)
    sg = payload["graph"]
    task = payload["tasks"][0]
    G = path_validator.build_graph(sg)
    goal, *_ = path_validator.derive_targets(
        sg,
        init_node=task["init_node"],
        answer=task.get("answer"),
        criterion=task.get("acceptance_criterion"),
        task=task["task"],
    )
    oracle_path = nx.shortest_path(G, task["init_node"], goal)
    oracle_str = " -> ".join(oracle_path)

    sg_copy = dict(sg)
    sg_copy["robot_location"] = task["init_node"]
    messages = compact_prompt.build_conversation(
        sg_copy,
        [{"task": task["task"], "assistant": oracle_str}],
        include_edges=False,
        include_tools=False,
        route_only=True,
    )
    enc = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
    input_ids = enc["input_ids"]
    answer_start = len(
        tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
        )
    )
    pyg = data_utils.scene_graph_dict_to_pyg(sg_copy, edge_weights="binary")
    variants = gnn_llm.node_token_variants(pyg.node_names, tokenizer)
    scope = gnn_llm.find_last_graph_scope(input_ids, tokenizer)
    full_map = gnn_llm.build_injection_map(input_ids, variants, scope_start=scope)
    q_map = gnn_llm.decode_style_query_map(full_map, answer_start, input_ids, variants)
    labels = [-100] * answer_start + input_ids[answer_start:]

    from torch_geometric.data import Batch

    return {
        "n_regions": len(sg["regions"]),
        "seq_len": len(input_ids),
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "graphs": Batch.from_data_list([pyg]),
        "injection_maps": [q_map],
        "key_injection_maps": [full_map],
    }


def _check_reload_and_400_step(smoke_dir: str, size_graph_files: dict[str, str], device_idx: int) -> dict:
    # Load twice from disk to check deterministic reload logit equivalence at matching
    # BF16 precision and probe seed, plus verify 400-region forward/backward & timing.
    m1, tok, is_gnn = checkpoint.load_checkpoint(smoke_dir, four_bit=False, device=device_idx)
    if not is_gnn:
        raise RuntimeError(f"{smoke_dir} was not recognized as a GNN checkpoint")
    device = next(m1.parameters()).device

    sample_400 = _build_fixed_batch(size_graph_files["400"], tok, device)
    torch.manual_seed(12345)
    np.random.seed(12345)
    with torch.no_grad():
        logits1 = m1(
            input_ids=sample_400["input_ids"],
            attention_mask=sample_400["attention_mask"],
            graphs=sample_400["graphs"],
            injection_maps=sample_400["injection_maps"],
            key_injection_maps=sample_400["key_injection_maps"],
        ).logits.float().cpu()

    # Measure forward+backward timing on representative sizes with bf16 + grad ckpt.
    m1.train()
    m1.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in m1.parameters():
        p.requires_grad = False
    for p in m1.structural_parameters():
        p.requires_grad = True
    for p in m1.base_lr_parameters():
        p.requires_grad = True
    # Also enable grads on one q_proj weight to confirm gradient flow through backbone.
    m1.llm.model.layers[-1].self_attn.q_proj.weight.requires_grad = True

    size_timings = {}
    for label, gfile in size_graph_files.items():
        batch = _build_fixed_batch(gfile, tok, device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = m1(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            graphs=batch["graphs"],
            injection_maps=batch["injection_maps"],
            key_injection_maps=batch["key_injection_maps"],
        )
        loss = out.loss
        loss.backward()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        loss_val = float(loss.item())
        if not np.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss on {label}-region example: {loss_val}")
        mask_grad = float(m1.mask_level.grad.norm().item())
        pf_norm_grad = float(m1.pf_norm[0].weight.grad.norm().item())
        llm_grad = float(m1.llm.model.layers[-1].self_attn.q_proj.weight.grad.norm().item())
        for gname, gval in (("mask_level", mask_grad), ("pf_norm", pf_norm_grad), ("llm_q_proj", llm_grad)):
            if not np.isfinite(gval) or gval == 0.0:
                raise RuntimeError(f"Invalid grad for {gname} on {label}-region example: {gval}")
        size_timings[label] = {
            "n_regions": batch["n_regions"],
            "seq_len": batch["seq_len"],
            "loss": round(loss_val, 5),
            "fwd_bwd_s": round(dt, 4),
            "est_opt_step_s_bs2": round(dt * 2.0, 4),
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            "mask_level_grad_norm": round(mask_grad, 6),
            "pf_norm_grad_norm": round(pf_norm_grad, 6),
            "llm_q_proj_grad_norm": round(llm_grad, 6),
        }
        m1.zero_grad(set_to_none=True)

    del m1
    torch.cuda.empty_cache()

    # Reload cleanly and compare fixed-input logits at identical seed & precision.
    m2, _, _ = checkpoint.load_checkpoint(smoke_dir, four_bit=False, device=device_idx)
    torch.manual_seed(12345)
    np.random.seed(12345)
    with torch.no_grad():
        logits2 = m2(
            input_ids=sample_400["input_ids"],
            attention_mask=sample_400["attention_mask"],
            graphs=sample_400["graphs"],
            injection_maps=sample_400["injection_maps"],
            key_injection_maps=sample_400["key_injection_maps"],
        ).logits.float().cpu()
    max_logit_diff = float((logits1 - logits2).abs().max().item())
    mean_logit_diff = float((logits1 - logits2).abs().mean().item())
    del m2
    torch.cuda.empty_cache()

    return {
        "reload_max_abs_logit_diff": max_logit_diff,
        "reload_mean_abs_logit_diff": mean_logit_diff,
        "size_step_checks": size_timings,
    }


def _check_route_grader(constraints_dir: str) -> dict:
    os.environ["GREP_JUDGE"] = "0"
    os.environ["GREP_PATH_RESCUE"] = "0"
    files = sorted(glob.glob(os.path.join(constraints_dir, "n0130", "test_graphs", "*.json")))
    found = {"direct": None, "avoid": None, "via": None}
    for gf in files:
        with open(gf) as f:
            payload = json.load(f)
        sg = payload["graph"]
        G = path_validator.build_graph(sg)
        for task in payload["tasks"]:
            goal, waypoints, avoid, _, kind = path_validator.derive_targets(
                sg,
                init_node=task["init_node"],
                answer=task.get("answer"),
                criterion=task.get("acceptance_criterion"),
                task=task["task"],
            )
            if kind != "path" or goal is None:
                continue
            start = task["init_node"]
            if avoid and found["avoid"] is None:
                G_av = G.copy()
                G_av.remove_nodes_from(avoid)
                if nx.has_path(G_av, start, goal):
                    oracle = nx.shortest_path(G_av, start, goal)
                    # Build a walk that visits an avoided node (start -> avoid -> goal).
                    av = avoid[0]
                    bad = nx.shortest_path(G, start, av)[:-1] + nx.shortest_path(G, av, goal)
                    found["avoid"] = (sg, task, oracle, bad)
            elif waypoints and found["via"] is None:
                wp = waypoints[0]
                oracle = nx.shortest_path(G, start, wp)[:-1] + nx.shortest_path(G, wp, goal)
                G_no_wp = G.copy()
                G_no_wp.remove_node(wp)
                if nx.has_path(G_no_wp, start, goal):
                    bad = nx.shortest_path(G_no_wp, start, goal)
                    found["via"] = (sg, task, oracle, bad)
            elif not avoid and not waypoints and found["direct"] is None:
                oracle = nx.shortest_path(G, start, goal)
                if len(oracle) >= 4:
                    found["direct"] = (sg, task, oracle, None)
        if all(v is not None for v in found.values()):
            break

    report = {}
    for kind, item in found.items():
        if item is None:
            raise RuntimeError(f"Could not find {kind} task for route grader verification")
        sg, task, oracle, bad_constraint = item

        def _grade(route_nodes: list[str]) -> bool:
            m = path_validator.evaluate_sample(
                task["task"],
                " -> ".join(route_nodes),
                sg,
                init_node=task["init_node"],
                acceptance_criterion=task.get("acceptance_criterion"),
                answer=task.get("answer"),
            )
            return bool(m["structured_correct"])

        oracle_ok = _grade(oracle)
        trunc_ok = _grade(oracle[:-1])
        # Non-edge jump: start directly to goal (if not adjacent).
        G = path_validator.build_graph(sg)
        non_edge_ok = _grade([oracle[0], oracle[-1]]) if not G.has_edge(oracle[0], oracle[-1]) else False
        bad_c_ok = _grade(bad_constraint) if bad_constraint is not None else None

        if not oracle_ok or trunc_ok or non_edge_ok or bad_c_ok is True:
            raise RuntimeError(
                f"Route grader failed on {kind}: oracle={oracle_ok}, trunc={trunc_ok}, "
                f"non_edge={non_edge_ok}, bad_constraint={bad_c_ok}"
            )
        report[kind] = {
            "oracle_accepted": oracle_ok,
            "truncated_rejected": not trunc_ok,
            "non_edge_rejected": not non_edge_ok,
            "constraint_violation_rejected": (None if bad_c_ok is None else not bad_c_ok),
        }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-dir", required=True)
    p.add_argument("--stage1-lora", required=True)
    p.add_argument("--geo-scale-dir", required=True)
    p.add_argument("--constraints-dir", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    size_files = {
        "40": sorted(glob.glob(os.path.join(args.geo_scale_dir, "n0040", "test_graphs", "*.json")))[0],
        "130": sorted(glob.glob(os.path.join(args.geo_scale_dir, "n0130", "test_graphs", "*.json")))[0],
        "200": sorted(glob.glob(os.path.join(args.geo_scale_dir, "n0200", "test_graphs", "*.json")))[0],
        "400": sorted(glob.glob(os.path.join(args.geo_scale_dir, "n0400", "test_graphs", "*.json")))[0],
    }

    report = {
        "updates": _check_updates(args.smoke_dir, args.stage1_lora),
        "reload_and_steps": _check_reload_and_400_step(args.smoke_dir, size_files, args.device),
        "route_grader": _check_route_grader(args.constraints_dir),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
