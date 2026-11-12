import pytest
import torch

from app import lora
from conftest import WIDTH, TinyClip, TinyTimmClip, tiny_builder


def _randomize(model):
    """Move every adapter away from its zero start, as training would."""
    g = torch.Generator().manual_seed(11)
    for p in lora.lora_parameters(model):
        p.data = torch.randn(p.shape, generator=g) * 0.3


def _encode(model, inputs):
    images, tokens = inputs
    with torch.no_grad():
        return model.encode_image(images), model.encode_text(tokens)


def test_injection_keeps_outputs_and_freezes_the_base(inputs):
    model = tiny_builder("tiny")[0]
    before = _encode(model, inputs)
    adapted = lora.inject_lora(model, rank=4, alpha=8)
    after = _encode(model, inputs)
    assert torch.allclose(before[0], after[0], atol=1e-6) and torch.allclose(before[1], after[1], atol=1e-6)
    assert len(adapted) == 4                      # two blocks in each tower
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".adapters." in n for n in trainable)
    counts = lora.count_parameters(model)
    assert counts["trainable"] == counts["lora"] == 4 * 2 * (4 * WIDTH + WIDTH * 4)


def test_only_the_selected_attention_blocks_change():
    model = tiny_builder("tiny")[0]
    attn = model.transformer.resblocks[0].attn
    original = attn.in_proj_weight.detach().clone()
    lora.inject_lora(model, rank=4, alpha=8, targets=("q", "v"))
    _randomize(model)
    changed = attn.in_proj_weight.detach()
    q, k, v = (slice(i * WIDTH, (i + 1) * WIDTH) for i in range(3))
    assert not torch.allclose(changed[q], original[q])
    assert torch.equal(changed[k], original[k])
    assert not torch.allclose(changed[v], original[v])


@pytest.mark.parametrize("name,targets", [("tiny", ("q", "v")), ("tiny", ("q", "k", "v", "out", "mlp")),
                                          ("tiny-timm", ("q", "v")), ("tiny-timm", ("q", "v", "out", "mlp"))])
def test_merged_weights_reproduce_the_adapted_model(inputs, name, targets):
    model = tiny_builder(name)[0]
    lora.inject_lora(model, rank=4, alpha=8, targets=targets)
    _randomize(model)
    expected = _encode(model, inputs)

    plain = tiny_builder(name)[0]                 # an unmodified model, as glimpse-eval builds it
    merged = lora.merged_state_dict(model)
    assert set(merged) == set(plain.state_dict())     # same keys; order does not matter for loading
    plain.load_state_dict(merged, strict=True)
    got = _encode(plain, inputs)
    assert torch.allclose(expected[0], got[0], atol=1e-5) and torch.allclose(expected[1], got[1], atol=1e-5)
    assert not torch.allclose(got[0], _encode(tiny_builder(name)[0], inputs)[0], atol=1e-4)


def test_gain_interpolates_between_pretrained_and_finetuned():
    base = tiny_builder("tiny")[0].state_dict()
    model = tiny_builder("tiny")[0]
    lora.inject_lora(model, rank=4, alpha=8)
    _randomize(model)
    key = "transformer.resblocks.0.attn.in_proj_weight"
    full = lora.merged_state_dict(model, gain=1.0)[key]
    half = lora.merged_state_dict(model, gain=0.5)[key]
    zero = lora.merged_state_dict(model, gain=0.0)
    assert all(torch.equal(zero[k], base[k]) for k in base)
    assert torch.allclose(half, base[key] + 0.5 * (full - base[key]), atol=1e-6)


def test_merging_leaves_the_model_untouched(inputs):
    model = tiny_builder("tiny")[0]
    lora.inject_lora(model, rank=4, alpha=8)
    _randomize(model)
    before = _encode(model, inputs)
    lora.merged_state_dict(model, gain=0.25)
    after = _encode(model, inputs)
    assert torch.equal(before[0], after[0])
    assert all(lw.gain == 1.0 for *_, lw in lora.lora_modules(model))


def test_adapter_roundtrip_and_mismatch(inputs):
    model = tiny_builder("tiny")[0]
    lora.inject_lora(model, rank=4, alpha=8)
    _randomize(model)
    state = lora.adapter_state_dict(model)
    assert all(".adapters." in k for k in state)

    other = tiny_builder("tiny")[0]
    lora.inject_lora(other, rank=4, alpha=8)
    lora.load_adapter_state_dict(other, state)
    assert torch.equal(_encode(model, inputs)[0], _encode(other, inputs)[0])

    wrong = tiny_builder("tiny")[0]
    lora.inject_lora(wrong, rank=4, alpha=8, targets=("q", "k", "v"))
    with pytest.raises(ValueError, match="does not match"):
        lora.load_adapter_state_dict(wrong, state)


def test_tower_selection():
    model = tiny_builder("tiny")[0]
    adapted = lora.inject_lora(model, rank=2, alpha=4, towers=("text",))
    assert adapted and all(not name.startswith("visual.") for name in adapted)
    model = tiny_builder("tiny-timm")[0]
    adapted = lora.inject_lora(model, rank=2, alpha=4, targets=("q", "v", "out", "mlp"), towers=("visual",))
    assert sorted(adapted) == sorted(
        f"visual.trunk.blocks.{i}.{leaf}.weight" for i in range(2)
        for leaf in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"))


def test_no_matching_weight_is_an_error():
    with pytest.raises(ValueError, match="no weights matched"):
        lora.inject_lora(torch.nn.Linear(4, 4), rank=2, alpha=4)


def test_gradients_reach_only_the_adapters(inputs):
    model = tiny_builder("tiny")[0]
    lora.inject_lora(model, rank=4, alpha=8)
    images, tokens = inputs
    loss = (model.encode_image(images) * model.encode_text(tokens)).sum()
    loss.backward()
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
    assert with_grad and all(".adapters." in n for n in with_grad)
    # B starts at zero, so the first gradient step can only move B.
    grads = {n: p.grad.abs().sum().item() for n, p in model.named_parameters() if p.grad is not None}
    assert any(v > 0 for n, v in grads.items() if n.endswith(".B"))
    assert all(v == 0 for n, v in grads.items() if n.endswith(".A"))


def test_classes_used_in_tests_match_expectations():
    assert isinstance(tiny_builder("tiny")[0], TinyClip)
    assert isinstance(tiny_builder("tiny-timm")[0], TinyTimmClip)
