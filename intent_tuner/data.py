"""Banking77 loading, splits and prompt building."""
import csv
import random
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SYSTEM = "You route bank customer messages. Reply with the intent label only."


def read(name):
    with open(DATA / f"{name}.csv", newline="", encoding="utf-8") as f:
        return [(r["text"].strip(), r["category"]) for r in csv.DictReader(f)]


def stratified_split(rows, val_fraction=0.1, seed=13):
    """Hold out a validation slice from train. The official test set is never touched."""
    by_label = defaultdict(list)
    for row in rows:
        by_label[row[1]].append(row)
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        k = max(1, round(len(group) * val_fraction))
        val += group[:k]
        train += group[k:]
    rng.shuffle(train)
    return train, val


def load():
    train, val = stratified_split(read("train"))
    test = read("test")
    labels = sorted({label for _, label in train})
    return train, val, test, labels


def messages(text, labels=None, examples=()):
    """Chat messages for one query. labels and examples are only for the untuned baselines."""
    system = SYSTEM
    if labels:
        system += "\nValid labels: " + ", ".join(labels)
    out = [{"role": "system", "content": system}]
    for example_text, example_label in examples:
        out.append({"role": "user", "content": example_text})
        out.append({"role": "assistant", "content": example_label})
    out.append({"role": "user", "content": text})
    return out


def prompt_ids(tokenizer, msgs):
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def target_ids(tokenizer, label):
    return tokenizer(label, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
