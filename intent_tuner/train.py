"""Fine-tune with the hand-written LoRA layers. python -m intent_tuner.train"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from . import data, lora
from .model import BASE, load

ROOT = Path(__file__).resolve().parent.parent
BUCKET = 32


def encode(tokenizer, rows):
    out = []
    for text, label in rows:
        prompt = data.prompt_ids(tokenizer, data.messages(text))
        out.append((prompt, data.target_ids(tokenizer, label)))
    return out


def collate(batch, pad_id, device, bucket=1):
    """Right-padded batch. Only the answer tokens are scored; prompt and padding are -100."""
    width = max(len(p) + len(t) for p, t in batch)
    # Apple's GPU backend caches a graph per tensor shape; a few fixed widths keep that bounded.
    width = -(-width // bucket) * bucket
    ids, mask, labels = [], [], []
    for prompt, target in batch:
        pad = width - len(prompt) - len(target)
        ids.append(prompt + target + [pad_id] * pad)
        mask.append([1] * (len(prompt) + len(target)) + [0] * pad)
        labels.append([-100] * len(prompt) + target + [-100] * pad)
    return tuple(torch.tensor(x, device=device) for x in (ids, mask, labels))


def answer_loss(model, ids, mask, labels):
    """Same value as the usual causal LM loss, but logits are only built from the first
    answer token onwards. The full 150k-word output for every prompt token is wasted memory."""
    first = int((labels != -100).any(0).int().argmax())
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, first - 1:-1]
    return torch.nn.functional.cross_entropy(
        model.lm_head(hidden).flatten(0, 1), labels[:, first:].flatten(), ignore_index=-100)


def lr_at(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def val_loss(model, encoded, pad_id, device, batch_size):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(encoded), batch_size):
        ids, mask, labels = collate(encoded[i:i + batch_size], pad_id, device, BUCKET)
        n = len(ids)
        total += float(answer_loss(model, ids, mask, labels)) * n
        count += n
    model.train()
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", default="adapters/r16")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_rows, val_rows, _, _ = data.load()
    model, tokenizer = load()
    device = model.device
    wrapped = lora.inject(model, args.rank, args.alpha)
    params = [x for x in model.parameters() if x.requires_grad]
    trainable = sum(x.numel() for x in params)
    total_params = sum(x.numel() for x in model.parameters())
    print(f"wrapped {wrapped} layers, {trainable:,} trainable of {total_params:,}", flush=True)

    train_set, val_set = encode(tokenizer, train_rows), encode(tokenizer, val_rows)
    steps_per_epoch = math.ceil(len(train_set) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    log, started, step = [], time.time(), 0
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(train_set)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = [train_set[j] for j in order[i:i + args.batch_size]]
            ids, mask, labels = collate(batch, tokenizer.pad_token_id, device, BUCKET)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, 100, args.lr)
            loss = answer_loss(model, ids, mask, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if device.type == "mps":
                torch.mps.empty_cache()
            if step % 50 == 0 or step == total:
                log.append({"step": step, "train_loss": round(float(loss), 4)})
                print(f"step {step}/{total} loss {float(loss):.4f} {time.time()-started:.0f}s", flush=True)
        v = val_loss(model, val_set, tokenizer.pad_token_id, device, args.batch_size)
        log.append({"step": step, "epoch": epoch + 1, "val_loss": round(v, 4)})
        print(f"epoch {epoch+1} val_loss {v:.4f}", flush=True)
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        torch.save(lora.adapter_state(model), out / "adapter.pt")

    run = {**vars(args), "base_model": BASE, "device": str(device), "train_examples": len(train_set),
           "trainable_parameters": trainable, "total_parameters": total_params,
           "seconds": round(time.time() - started), "log": log}
    (ROOT / args.out / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
