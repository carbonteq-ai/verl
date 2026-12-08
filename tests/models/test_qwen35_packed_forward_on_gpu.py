"""Packed Qwen3.5 forward equivalence on the current transformers layout.

veRL replaces the Qwen3.5 decoder layer and Gated DeltaNet forwards so that
several sequences packed into one row keep their linear-attention state apart
(``cu_seqlens``). This checks the patched packed forward against the native,
unpatched per-sequence forward of the same random tiny model.
"""

import pytest
import torch

pytest.importorskip("fla")
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5  # noqa: E402

from verl.models.transformers.monkey_patch import apply_monkey_patch  # noqa: E402


def _tiny_config() -> Qwen3_5Config:
    text = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512,
    )
    vision = dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128)
    return Qwen3_5Config(text_config=text, vision_config=vision)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA kernels need CUDA")
def test_packed_patched_forward_matches_native_per_sequence(monkeypatch):
    torch.manual_seed(0)
    classes = [
        modeling_qwen3_5.Qwen3_5Model,
        modeling_qwen3_5.Qwen3_5DecoderLayer,
        modeling_qwen3_5.Qwen3_5GatedDeltaNet,
        modeling_qwen3_5.Qwen3_5ForConditionalGeneration,
    ]
    for cls in classes:
        monkeypatch.setattr(cls, "forward", cls.forward)

    config = _tiny_config()
    model = Qwen3_5ForConditionalGeneration(config).to("cuda", torch.float32).eval()
    lengths = [5, 11, 7]
    sequences = [torch.randint(0, config.text_config.vocab_size, (n,), device="cuda") for n in lengths]

    with torch.no_grad():
        native = []
        for seq in sequences:
            out = model(input_ids=seq[None], use_cache=False)
            native.append(out.logits[0])
        native = torch.cat(native, dim=0)

        apply_monkey_patch(model, use_remove_padding=True, use_fused_kernels=False)
        assert modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward.__name__ == "qwen3_5_gated_delta_net_forward"
        input_ids = torch.cat(sequences)[None]
        positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
        position_ids = positions[None, None].expand(4, 1, -1).clone()
        position_ids[0] = positions  # text position row
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
        packed = model(
            input_ids=input_ids,
            attention_mask=None,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens.cpu(),
            use_cache=False,
        ).logits[0]

    torch.testing.assert_close(packed, native, rtol=2e-3, atol=2e-3)
