"""The reduced vocabulary projection must preserve the masked causal-LM objective."""
import copy

import pytest

from labkit.data import IGNORE
from labkit.train import Collator

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("normalizer", [None, 13])
def test_qwen3_loss_and_gradients_match_full_projection(monkeypatch, batch_size, normalizer):
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(21)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                        head_dim=8, max_position_embeddings=32, attention_dropout=0.0)
    config._attn_implementation = "eager"
    dense = Qwen3ForCausalLM(config).train()
    reduced = copy.deepcopy(dense)
    records = [
        {"input_ids": [3, 4, 5, 6, 7, 8], "labels": [IGNORE, IGNORE, 5, IGNORE, 7, 8]},
        {"input_ids": [9, 10, 11, 12], "labels": [IGNORE, 10, IGNORE, 12]},
    ][:batch_size]
    original = Collator(0)(records)
    selected = Collator(0, supervised_logits=True)(records)
    assert torch.equal(original["input_ids"], selected["input_ids"])
    assert torch.equal(original["labels"], selected["labels"])
    assert torch.equal(original["attention_mask"], selected["attention_mask"])
    assert selected["logits_to_keep"].numel() < original["input_ids"].shape[1]
    extra = {} if normalizer is None else {"num_items_in_batch": normalizer}
    a = dense(**original, **extra).loss
    b = reduced(**selected, **extra).loss
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    a.backward()
    b.backward()
    for (name_a, pa), (name_b, pb) in zip(dense.named_parameters(), reduced.named_parameters()):
        assert name_a == name_b
        if pa.grad is None:
            assert pb.grad is None
        else:
            torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-5, atol=1e-7, msg=name_a)


def test_reduced_projection_rejects_batch_without_targets():
    with pytest.raises(ValueError, match="no supervised"):
        Collator(0, supervised_logits=True)([{"input_ids": [3, 4], "labels": [IGNORE, IGNORE]}])
