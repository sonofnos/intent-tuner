import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from intent_tuner import data, lora, metrics
from intent_tuner.constrained import build_trie, classify
from intent_tuner.train import answer_loss, collate


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).eval()


IDS = torch.tensor([[5, 9, 11, 3, 7, 2]])


def randomise_b(model):
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if name.endswith(".B"):
            torch.nn.init.normal_(p, std=0.05)


def test_fresh_adapter_changes_nothing():
    model = tiny()
    before = model(IDS).logits
    lora.inject(model, rank=4, alpha=8, dropout=0.0)
    assert torch.allclose(model(IDS).logits, before, atol=1e-6)


def test_only_adapter_weights_train():
    model = tiny()
    wrapped = lora.inject(model, rank=4, alpha=8)
    assert wrapped == 14
    assert all(n.endswith((".A", ".B")) for n, p in model.named_parameters() if p.requires_grad)


def test_matches_peft_with_the_same_weights():
    ours = tiny()
    reference = get_peft_model(copy.deepcopy(ours), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=list(lora.TARGETS)))
    lora.inject(ours, rank=4, alpha=8, dropout=0.0)
    randomise_b(ours)
    theirs = dict(reference.named_parameters())
    with torch.no_grad():
        for name, p in ours.named_parameters():
            if name.endswith((".A", ".B")):
                stem, which = name.rsplit(".", 1)
                theirs[f"base_model.model.{stem}.lora_{which}.default.weight"].copy_(p)
    reference.eval()
    ours.eval()
    assert torch.allclose(ours(IDS).logits, reference(IDS).logits, atol=1e-5)


def test_merge_keeps_the_outputs():
    model = tiny()
    base = model(IDS).logits
    lora.inject(model, rank=4, alpha=8, dropout=0.0)
    randomise_b(model)
    model.eval()
    adapted = model(IDS).logits
    assert not torch.allclose(adapted, base, atol=1e-4)
    lora.merge(model)
    assert not any(isinstance(m, lora.LoRALinear) for m in model.modules())
    assert torch.allclose(model(IDS).logits, adapted, atol=1e-5)


def test_adapter_for_a_different_setup_is_refused():
    model = tiny()
    lora.inject(model, rank=4, alpha=8, targets=("q_proj",))
    other = tiny()
    lora.inject(other, rank=4, alpha=8)
    with pytest.raises(ValueError):
        lora.load_adapter(model, lora.adapter_state(other))


def test_batched_constrained_decoding_matches_one_at_a_time():
    model = tiny()
    trie = build_trie([[10, 11, 1], [10, 12, 1], [13, 1]])
    prompts = [[5, 9], [3, 7, 2, 8, 6, 4]]
    batched = classify(model, prompts, trie, pad_id=0, device="cpu")
    single = [classify(model, [p], trie, pad_id=0, device="cpu")[0] for p in prompts]
    assert [i for i, _ in batched] == [i for i, _ in single]
    assert [c for _, c in batched] == pytest.approx([c for _, c in single], rel=1e-4)
    assert all(i in {0, 1, 2} and 0 < c <= 1 for i, c in batched)


def test_only_answer_tokens_are_scored():
    ids, mask, labels = collate([([1, 2, 3], [7, 8]), ([1], [9])], pad_id=0, device="cpu")
    assert labels.tolist() == [[-100, -100, -100, 7, 8], [-100, 9, -100, -100, -100]]
    assert mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]


def test_split_keeps_every_label_and_never_overlaps():
    rows = [(f"q{i}", f"l{i % 3}") for i in range(30)]
    train, val = data.stratified_split(rows)
    assert not set(train) & set(val)
    assert len(train) + len(val) == 30
    assert {y for _, y in val} == {"l0", "l1", "l2"}


def test_threshold_and_coverage():
    gold = ["a", "a", "a", "a"]
    pred = ["a", "a", "b", "a"]
    conf = [0.9, 0.8, 0.7, 0.6]
    cut = metrics.threshold_for_precision(gold, pred, conf, 1.0)
    assert cut == 0.8
    assert metrics.selective(gold, pred, conf, cut) == (0.5, 1.0)


def test_mcnemar_is_one_when_systems_agree():
    assert metrics.mcnemar_p(["a"], ["a"], ["a"]) == 1.0
    assert metrics.mcnemar_p(["a"] * 20, ["a"] * 20, ["b"] * 20) < 0.001


def test_trimmed_loss_equals_the_full_causal_loss():
    model = tiny()
    ids, mask, labels = collate([([5, 9, 3], [7, 8]), ([4], [9])], pad_id=0, device="cpu", bucket=8)
    assert ids.shape == (2, 8)
    full = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert answer_loss(model, ids, mask, labels).item() == pytest.approx(full.item(), rel=1e-5)
