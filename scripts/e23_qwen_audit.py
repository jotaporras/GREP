"""E23 Step 1: Verify Qwen2.5-7B-Instruct tokenizer, chat template, and layer selection.

Runs the pinned Qwen tokenizer over both training splits (Stage-1 nav100 and Stage-2
geo_v2_mix), checks row counts and MD5 against merge_manifest.json, reports sequence
lengths, dropped rows, supervised assistant tokens, node-name injection coverage,
inference chat-template rendering (repeat off and on), and active dense layer indices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter

import datasets
import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM

from prism.data import compact_prompt
from prism.data import data as prism_data
from prism.models import gnn_llm


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _len_stats(lengths: list[int]) -> dict:
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "gt_8192": int((arr > 8192).sum()),
        "gt_16384": int((arr > 16384).sum()),
    }


def _audit_split(
    name: str,
    train_file: str,
    val_file: str,
    tokenizer,
    *,
    text_edge_list: str,
    response_format: str,
    node_cov_sample: int = 200,
) -> dict:
    datasets.disable_caching()
    raw_train = datasets.load_dataset("json", data_files=[train_file], split="train")
    raw_val = datasets.load_dataset("json", data_files=[val_file], split="train")
    proc_train = prism_data.preprocess_dataset(
        raw_train,
        tokenizer,
        text_edge_list=text_edge_list,
        spine_tools="none",
        icl_examples=0,
        response_format=response_format,
        num_proc=8,
    )
    proc_val = prism_data.preprocess_dataset(
        raw_val,
        tokenizer,
        text_edge_list=text_edge_list,
        spine_tools="none",
        icl_examples=0,
        response_format=response_format,
        num_proc=8,
    )

    def _inspect(ds, raw_len: int) -> dict:
        lengths = [len(x) for x in ds["input_ids"]]
        empty_asst = 0
        ends_with_eos = 0
        empty_scene_idx = 0
        node_cov_ratios = []
        sample_checks = []
        eos_id = tokenizer.eos_token_id
        n = len(ds)
        # Check exact node-level span coverage across a stratified sample (and all of val/small splits).
        if n <= node_cov_sample:
            cov_indices = set(range(n))
        else:
            cov_indices = set(int(i * (n - 1) / (node_cov_sample - 1)) for i in range(node_cov_sample))
        for i in range(n):
            row = ds[i]
            ids = row["input_ids"]
            asst_idx = row["assistant_idx"]
            if not asst_idx:
                empty_asst += 1
            elif ids[asst_idx[-1]] == eos_id:
                ends_with_eos += 1
            if not row["scene_node_idx"]:
                empty_scene_idx += 1
            if i in cov_indices or i < 3:
                sg = row["scene_graph_dict"]
                all_names = [nd["name"] for nd in sg["regions"] + sg["objects"]]
                variants = gnn_llm.node_token_variants(all_names, tokenizer)
                scope = gnn_llm.find_last_graph_scope(ids, tokenizer)
                imap = gnn_llm.build_injection_map(ids, variants, scope_start=scope)
                node_cov_ratios.append(len(imap) / max(1, len(all_names)))
                if i < 3:
                    sup_ids = [ids[p] for p in asst_idx]
                    sample_checks.append(
                        {
                            "idx": i,
                            "seq_len": len(ids),
                            "num_nodes": len(all_names),
                            "injected_nodes": len(imap),
                            "assistant_tokens": len(asst_idx),
                            "last_supervised_id": sup_ids[-1] if sup_ids else None,
                            "last_supervised_tok": (
                                tokenizer.convert_ids_to_tokens([sup_ids[-1]])[0]
                                if sup_ids
                                else None
                            ),
                            "decoded_supervised_preview": tokenizer.decode(
                                sup_ids[:40], skip_special_tokens=False
                            ),
                            "decoded_supervised_tail": tokenizer.decode(
                                sup_ids[-20:], skip_special_tokens=False
                            ),
                        }
                    )
        return {
            "raw_rows": raw_len,
            "kept_rows": n,
            "dropped_rows": raw_len - n,
            "lengths": _len_stats(lengths),
            "empty_assistant_idx": empty_asst,
            "empty_scene_node_idx": empty_scene_idx,
            "ends_with_eos_count": ends_with_eos,
            "node_coverage_checked": len(node_cov_ratios),
            "node_coverage_min": float(min(node_cov_ratios)),
            "node_coverage_mean": float(np.mean(node_cov_ratios)),
            "node_coverage_full_count": int(sum(r == 1.0 for r in node_cov_ratios)),
            "samples": sample_checks,
        }

    return {
        "name": name,
        "train": _inspect(proc_train, len(raw_train)),
        "val": _inspect(proc_val, len(raw_val)),
    }


def _audit_inference_repeat(val_file: str, tokenizer, n_examples: int = 8) -> dict:
    with open(val_file) as f:
        rows = json.load(f)
    # Pick spread of graph sizes including the largest available in val.
    scored = []
    for idx, row in enumerate(rows):
        msgs = compact_prompt.strip_icl(row["conversations"])
        user_turn = next(m for m in msgs if m["role"] == "user")
        sg = compact_prompt._extract_scene_graph_dict(user_turn["content"])
        scored.append((len(sg["regions"]), idx, msgs, sg))
    scored.sort(key=lambda x: x[0])
    picks = [scored[int(i * (len(scored) - 1) / max(1, n_examples - 1))] for i in range(n_examples)]

    results = []
    for n_reg, idx, msgs, sg in picks:
        # Build single-turn eval prompt matching GraphAugmentedInMemoryLLM.query_llm
        head = [msgs[0]] if msgs[0].get("role") == "system" else []
        user = next(m for m in msgs if m["role"] == "user")
        eval_msg = head + [user]
        region_names = [r["name"] for r in sg["regions"]]
        all_names = [n["name"] for n in sg["objects"] + sg["regions"]]
        variants = gnn_llm.node_token_variants(all_names, tokenizer)
        n_obj = len(sg["objects"])

        entry = {"val_idx": idx, "n_regions": n_reg, "n_objects": n_obj}
        for rep in (False, True):
            cmsg = compact_prompt.spine_to_compact_messages(
                eval_msg,
                include_edges=False,
                include_tools=False,
                icl_examples=0,
                route_only=True,
                repeat_region_list=rep,
                strict_route=False,
            )
            enc = tokenizer.apply_chat_template(
                cmsg, tokenize=True, add_generation_prompt=True, return_dict=True
            )
            ids = enc["input_ids"]
            scope = gnn_llm.find_last_graph_scope(ids, tokenizer)
            imap = gnn_llm.build_injection_map(ids, variants, scope_start=scope)
            # Regions occupy indices [n_obj, n_obj + n_reg) in all_names.
            reg_span_counts = [len(imap.get(n_obj + j, [])) for j in range(n_reg)]
            key = "repeat_on" if rep else "repeat_off"
            entry[key] = {
                "prompt_tokens": len(ids),
                "scope_start": scope,
                "regions_covered": sum(c >= 1 for c in reg_span_counts),
                "regions_with_ge2_spans": sum(c >= 2 for c in reg_span_counts),
                "min_region_spans": min(reg_span_counts),
                "span_count_hist": dict(sorted(Counter(reg_span_counts).items())),
            }
        results.append(entry)
    return {"checked": len(results), "examples": results}


def _audit_layers(model_path: str, revision: str) -> dict:
    cfg = AutoConfig.from_pretrained(model_path, revision=revision)
    with torch.device("meta"):
        llm = Qwen2ForCausalLM(cfg)
    layers = llm.model.layers
    mask_flags = gnn_llm.resolve_mask_active_flags(layers, "dense")
    pf_flags = gnn_llm.resolve_mask_active_flags(layers, "dense")
    pf_top_half = gnn_llm.resolve_mask_active_flags(layers, "dense_top_half")
    return {
        "model_type": cfg.model_type,
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "use_sliding_window": getattr(cfg, "use_sliding_window", None),
        "max_window_layers": getattr(cfg, "max_window_layers", None),
        "max_position_embeddings": cfg.max_position_embeddings,
        "mask_dense_indices": [i for i, f in enumerate(mask_flags) if f],
        "pf_dense_indices": [i for i, f in enumerate(pf_flags) if f],
        "pf_top_half_indices": [i for i, f in enumerate(pf_top_half) if f],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    p.add_argument("--stage1-split", required=True)
    p.add_argument("--stage2-split", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, use_fast=True
    )

    manifest_path = os.path.join(args.stage2_split, "merge_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    stage2_train_path = os.path.join(args.stage2_split, "formatted_all_new__train.json")
    stage2_val_path = os.path.join(args.stage2_split, "formatted_all_new__val.json")
    actual_md5 = _md5_file(stage2_train_path)
    if actual_md5 != manifest["md5_train"]:
        raise RuntimeError(
            f"Stage-2 train MD5 mismatch: got {actual_md5}, manifest has {manifest['md5_train']}"
        )

    report = {
        "model": args.model,
        "revision": args.revision,
        "tokenizer_info": {
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "vocab_size": len(tokenizer),
        },
        "stage2_manifest_check": {
            "manifest_train": manifest["train"],
            "manifest_val": manifest["val"],
            "md5_train_match": True,
            "md5_train": actual_md5,
        },
        "layers": _audit_layers(args.model, args.revision),
        "stage1": _audit_split(
            "nav100_stage1",
            os.path.join(args.stage1_split, "formatted_all_new__train.json"),
            os.path.join(args.stage1_split, "formatted_all_new__val.json"),
            tokenizer,
            text_edge_list="present",
            response_format="think_route",
        ),
        "stage2": _audit_split(
            "geo_v2_mix_stage2",
            stage2_train_path,
            stage2_val_path,
            tokenizer,
            text_edge_list="none",
            response_format="route_only",
        ),
        "inference_repeat_check": _audit_inference_repeat(stage2_val_path, tokenizer),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
