"""e22 warm start (``trainer.init_from``): every trainable tensor comes from the run dir.

Two layers:
* the REAL greg run dir (``k54eyujs`` handover copy) against the REAL Gemma-4-31B
  structure built on the meta device (config only, no weights): names line up,
  0 trainable tensors uncovered;
* a tiny 31B-shaped greg model saved with the trainer's own run-dir contract and
  warm-started into a fresh model: every trainable tensor equal by value.
"""
import json
import os
import sys

import omegaconf
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_hop_table_mask import _ensure_spine_importable  # noqa: E402

_ensure_spine_importable()
from prism.models import loaders  # noqa: E402
from prism.training import warm_start  # noqa: E402

K54 = "outputs/e22_geometric_scale/handover/e22_geo_mix_greg_k54eyujs"
BASE = "google/gemma-4-31B-it"


def _greg_gnn(**shrink):
    """base_config gnn + the k54eyujs recorded gnn values (= the e22 greg arm)."""
    gnn = omegaconf.OmegaConf.load("experiments/base_config.yaml").gnn
    gnn.arch = "learnable_graph_mask"
    src = json.load(open(os.path.join(K54, "train_config.json")))["gnn"]
    for k, v in src.items():
        if k in gnn:
            gnn[k] = v
    gnn.pe_gt_from = None
    for k, v in shrink.items():
        gnn[k] = v
    return gnn


def _trainer_grads(peft_model):
    """What GraphSFTTrainer.__init__ re-enables after PEFT froze the graph side."""
    inner = peft_model.base_model.model
    for p in inner.structural_parameters():
        p.requires_grad = True
    for p in inner.base_lr_parameters():
        p.requires_grad = True


def _hf_cached():
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(BASE, local_files_only=True)
        return True
    except Exception:
        return False


needs_k54 = pytest.mark.skipif(
    not (os.path.isdir(K54) and _hf_cached()),
    reason="needs the k54eyujs handover dir and the cached gemma-4-31B config")


@needs_k54
def test_k54eyujs_covers_every_trainable_tensor_of_31b_greg():
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from prism.models.architectures import build_planner_model

    tc = warm_start.check_files(K54, "learnable_graph_mask")
    tok = AutoTokenizer.from_pretrained(BASE)
    with torch.device("meta"):
        llm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(BASE))
        model, _ = build_planner_model(_greg_gnn(), llm, tok)
    loaded = loaders.load_mask_llm_weights(model, K54, loaders.load_gnn_config(K54))
    assert loaded == ["pe_model", "mask_level", "pf_proj", "pf_norm", "pf_gain", "pf_ch_gain"]
    model = PeftModel.from_pretrained(model, K54, is_trainable=True, low_cpu_mem_usage=True)
    _trainer_grads(model)
    cov = warm_start.coverage(model, K54, loaded)
    assert cov["unmatched_file_keys"] == [] and cov["mismatched"] == []
    assert cov["uncovered"] == []
    assert (cov["lora_loaded"], cov["gnn_loaded"], cov["trainable"]) == (820, 75, 895)
    assert "loaded 895 tensors" in warm_start.report(cov, K54, strict=True)
    assert tc["architecture"] == "learnable_graph_mask"


def _tiny_greg(seed):
    from transformers import AutoTokenizer
    from gemma4_fixture import gemma4_31b_shaped
    from prism.models.architectures import build_planner_model
    tok = AutoTokenizer.from_pretrained(BASE)
    gnn = _greg_gnn(d_model=32, pe_hidden_channels=16, num_samples=4, gt_heads=4)
    model, _ = build_planner_model(gnn, gemma4_31b_shaped(seed=seed), tok)
    return model, gnn


@needs_k54
def test_tiny_greg_round_trip_sets_every_trainable_value(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model
    from prism.training.run_dir import save_run_dir

    src_cfg = json.load(open(os.path.join(K54, "adapter_config.json")))
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=src_cfg["target_modules"],
                      exclude_modules=src_cfg["exclude_modules"], task_type="CAUSAL_LM")
    trained, gnn = _tiny_greg(seed=0)
    trained = get_peft_model(trained, lora)
    _trainer_grads(trained)
    torch.manual_seed(7)
    with torch.no_grad():  # move every trainable tensor off its init
        for p in trained.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p))
    run = str(tmp_path / "run")
    trained.save_pretrained(run)
    gnn_config = {"architecture": "learnable_graph_mask",
                  **omegaconf.OmegaConf.to_container(gnn)}
    save_run_dir(trained.base_model.model, gnn_config, run)

    # train_v3 order: graph modules into the bare wrapper, then attach the adapter.
    fresh, _ = _tiny_greg(seed=1)
    loaded = loaders.load_mask_llm_weights(fresh, run, loaders.load_gnn_config(run))
    fresh = PeftModel.from_pretrained(fresh, run, is_trainable=True)
    _trainer_grads(fresh)
    cov = warm_start.coverage(fresh, run, loaded)
    warm_start.report(cov, run, strict=True)
    assert cov["uncovered"] == [] and cov["trainable"] > 0
    want = dict(trained.named_parameters())
    for n, p in fresh.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p, want[n], msg=n)

    # A graph module the loader skipped is reported and fatal for greg.
    cov2 = warm_start.coverage(fresh, run, [k for k in loaded if k != "pf_proj"])
    assert any(".pf_proj." in n for n in cov2["uncovered"])
    with pytest.raises(RuntimeError, match="start fresh"):
        warm_start.report(cov2, run, strict=True)


def test_check_files_fails_loud(tmp_path):
    with pytest.raises(FileNotFoundError, match="gnn_weights.pt"):
        for f in ("train_config.json", "adapter_config.json", "adapter_model.safetensors"):
            (tmp_path / f).write_text("{}")
        warm_start.check_files(str(tmp_path), "learnable_graph_mask")
    (tmp_path / "gnn_weights.pt").write_text("")
    (tmp_path / "train_config.json").write_text(json.dumps({"architecture": "rpearl_llm"}))
    with pytest.raises(ValueError, match="trained as 'rpearl_llm'"):
        warm_start.check_files(str(tmp_path), "learnable_graph_mask")
    with pytest.raises(ValueError, match="supports gnn.arch"):
        warm_start.check_files(str(tmp_path), "wire_llm")


def test_check_gnn_config_allows_provenance_only():
    src = {"architecture": "learnable_graph_mask",
           "gnn": {"mask_k_hops": 3, "pe_gt_from": "/a", "fusion_lr_mult": 5.0, "old_only": 1}}
    new = {"architecture": "learnable_graph_mask", "mask_k_hops": 3, "pe_gt_from": "/b",
           "fusion_lr_mult": 2.0, "init_from": "/run"}
    assert warm_start.check_gnn_config(src, new) == ["old_only"]
    with pytest.raises(ValueError, match="mask_k_hops"):
        warm_start.check_gnn_config(src, {**new, "mask_k_hops": 4})


def test_lora_model_key():
    k = "base_model.model.llm.model.language_model.layers.0.mlp.down_proj.lora_A.weight"
    assert warm_start.lora_model_key(k).endswith("down_proj.lora_A.default.weight")
