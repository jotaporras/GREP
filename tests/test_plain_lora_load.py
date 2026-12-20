"""loaders.load_lora_state_dict: saved LoRA weights must actually land (2026-11-04).

Before the fix, the plain-LLM loader fed ``save_pretrained`` keys
(``...lora_A.weight``) to a PeftModel whose keys are ``...lora_A.default.weight``
with ``strict=False``: nothing loaded and every text-arm cross_eval ran the
untrained base model. These tests use PEFT's own save format on a tiny model.
"""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

from prism.models.loaders import load_lora_state_dict


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8)
        self.v_proj = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.v_proj(self.q_proj(x))


def _peft(seed):
    torch.manual_seed(seed)
    return get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))


def _lora(model):
    return {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}


def test_saved_adapter_loads_into_fresh_model(tmp_path):
    trained = _peft(0)
    with torch.no_grad():  # make B nonzero, as after training
        for n, p in trained.named_parameters():
            if "lora_B" in n:
                p.normal_()
    trained.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "adapter_model.safetensors")
    assert not any(".default." in k for k in saved)  # the format that broke the old load

    fresh = _peft(1)
    n = load_lora_state_dict(fresh, saved, str(tmp_path))
    assert n == len(saved)
    want, got = _lora(trained), _lora(fresh)
    assert want.keys() == got.keys()
    for k in want:
        torch.testing.assert_close(got[k], want[k])


def test_mismatched_keys_fail_loud(tmp_path):
    trained = _peft(0)
    trained.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "adapter_model.safetensors")
    wrong = {k.replace("q_proj", "k_proj"): v for k, v in saved.items()}
    with pytest.raises(RuntimeError, match="did not load"):
        load_lora_state_dict(_peft(1), wrong, str(tmp_path))


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.llm = Tiny()

    def forward(self, x):
        return self.llm(x)


def test_plain_adapter_loads_into_graph_wrapper_and_back(tmp_path):
    plain = _peft(0)
    with torch.no_grad():
        for n, p in plain.named_parameters():
            if "lora_B" in n:
                p.normal_()
    plain_dir = tmp_path / "plain"
    plain.save_pretrained(plain_dir)
    saved_plain = load_file(plain_dir / "adapter_model.safetensors")

    wrapped = get_peft_model(Wrapper(), LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    n = load_lora_state_dict(wrapped, saved_plain, str(plain_dir))
    assert n == len(saved_plain)
    for k, v in _lora(plain).items():
        wk = k.replace("base_model.model.", "base_model.model.llm.", 1)
        torch.testing.assert_close(_lora(wrapped)[wk], v)

    wrap_dir = tmp_path / "wrapped"
    wrapped.save_pretrained(wrap_dir)
    saved_wrap = load_file(wrap_dir / "adapter_model.safetensors")
    fresh_plain = _peft(1)
    assert load_lora_state_dict(fresh_plain, saved_wrap, str(wrap_dir)) == len(saved_wrap)
    for k, v in _lora(plain).items():
        torch.testing.assert_close(_lora(fresh_plain)[k], v)
