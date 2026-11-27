"""e22 warm start (``trainer.init_from=<run dir>``): weights only, fresh optimizer.

A finished run dir is loaded as the starting point of a NEW run: the LoRA adapter
(``adapter_model.safetensors``) and, for ``learnable_graph_mask``, every module in
``gnn_weights.pt`` through ``loaders.load_mask_llm_weights`` — the same load set
the eval reload uses. The optimizer, LR schedule and step counter start fresh
(this is NOT ``resume_from_checkpoint``).

Fail-loud contract: :func:`check_files` before the model is touched;
:func:`check_gnn_config` against the new run's gnn_config; :func:`coverage`
after the trainer is built, which counts every trainable tensor the warm start
did not set (must be 0 for a graph arch).
"""
import json
import os
import re
from typing import Dict, Iterable, List, Optional

import torch

SUPPORTED = ("llm", "learnable_graph_mask")
_FILES = ("train_config.json", "adapter_config.json", "adapter_model.safetensors")
# Provenance / optimizer-only keys that may differ between the source run and
# the warm-started run without changing the function the weights compute.
_GNN_FREE = {"pe_gt_from", "semantic_gt_from", "structural_lr_mult", "fusion_lr_mult",
             "init_from"}
_PEFT_PREFIX = "base_model.model."


def required_files(arch: str) -> List[str]:
    return list(_FILES) + (["gnn_weights.pt"] if arch == "learnable_graph_mask" else [])


def check_files(path: str, arch: str) -> dict:
    """Raise unless ``path`` holds every file the warm start loads and its
    recorded architecture is ``arch``. Returns the source train_config."""
    if arch not in SUPPORTED:
        raise ValueError(f"trainer.init_from supports gnn.arch in {SUPPORTED}, got {arch!r}")
    missing = [f for f in required_files(arch) if not os.path.isfile(os.path.join(path, f))]
    if missing:
        raise FileNotFoundError(f"trainer.init_from={path} is missing {missing}")
    with open(os.path.join(path, "train_config.json")) as f:
        tc = json.load(f)
    if tc.get("architecture") != arch:
        raise ValueError(f"trainer.init_from={path} was trained as {tc.get('architecture')!r}, "
                         f"this run is gnn.arch={arch!r}")
    return tc


def check_gnn_config(src_tc: dict, gnn_config: dict) -> List[str]:
    """Raise on a load-bearing key whose value differs between the source run and
    this run (a warm start into a differently-shaped or differently-wired model).
    Returns the keys present on one side only (printed, not fatal)."""
    src = {**src_tc.get("gnn", {}), **{k: v for k, v in src_tc.items() if k != "gnn"}}
    diff = {k: (src[k], gnn_config[k]) for k in src.keys() & gnn_config.keys()
            if k not in _GNN_FREE and src[k] != gnn_config[k]}
    if diff:
        raise ValueError(f"trainer.init_from: gnn config differs from the source run: {diff}")
    return sorted((src.keys() ^ gnn_config.keys()) - _GNN_FREE)


def lora_model_key(file_key: str) -> str:
    """adapter_model.safetensors key -> live PeftModel parameter name."""
    return re.sub(r"\.lora_([AB])\.weight$", r".lora_\1.default.weight", file_key)


def coverage(model, path: str, gnn_loaded: Iterable[str] = (), check_values: bool = True) -> Dict:
    """Which trainable tensors of ``model`` (the PeftModel the trainer optimizes)
    the warm start set.

    LoRA: every adapter file tensor must match a model parameter by name and (when
    ``check_values``) by value. Graph modules: a parameter under a top-level module
    named in ``gnn_loaded`` (from ``load_mask_llm_weights``) counts as loaded.
    Returns counts plus the uncovered trainable names and unmatched file keys.
    """
    from safetensors import safe_open
    params = dict(model.named_parameters())
    lora_loaded, unmatched, mismatched = set(), [], []
    with safe_open(os.path.join(path, "adapter_model.safetensors"), framework="pt") as f:
        for k in f.keys():
            name = lora_model_key(k)
            p = params.get(name)
            if p is None:
                unmatched.append(k)
                continue
            if check_values and p.device.type != "meta":
                t = f.get_tensor(k)
                if not torch.equal(p.detach().cpu(), t.to(p.dtype)):
                    mismatched.append(k)
            lora_loaded.add(name)
    gnn_loaded = set(gnn_loaded)

    def top(n):
        n = n[len(_PEFT_PREFIX):] if n.startswith(_PEFT_PREFIX) else n
        return n.split(".", 1)[0]

    gnn_names = {n for n in params if n not in lora_loaded and top(n) in gnn_loaded}
    trainable = [n for n, p in params.items() if p.requires_grad]
    uncovered = [n for n in trainable if n not in lora_loaded and n not in gnn_names]
    return {"lora_loaded": len(lora_loaded), "gnn_loaded": len(gnn_names),
            "trainable": len(trainable), "uncovered": uncovered,
            "unmatched_file_keys": unmatched, "mismatched": mismatched}


def report(cov: Dict, path: str, strict: bool) -> str:
    """The log line; raises when anything did not land (or, ``strict``, when a
    trainable tensor is not covered)."""
    line = (f"[init_from] {path}: loaded {cov['lora_loaded'] + cov['gnn_loaded']} tensors "
            f"(LoRA {cov['lora_loaded']}, graph modules {cov['gnn_loaded']}); "
            f"trainable tensors {cov['trainable']}, not covered by the warm start: "
            f"{len(cov['uncovered'])}")
    print(line)
    if cov["unmatched_file_keys"] or cov["mismatched"]:
        raise RuntimeError(
            f"[init_from] adapter tensors did not land: {len(cov['unmatched_file_keys'])} file keys "
            f"with no model parameter (e.g. {cov['unmatched_file_keys'][:2]}), "
            f"{len(cov['mismatched'])} with different values (e.g. {cov['mismatched'][:2]})")
    if strict and cov["uncovered"]:
        raise RuntimeError(f"[init_from] {len(cov['uncovered'])} trainable tensors start fresh, "
                           f"e.g. {cov['uncovered'][:5]}")
    return line
