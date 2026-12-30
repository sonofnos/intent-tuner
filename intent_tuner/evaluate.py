"""Run one system on val and test. python -m intent_tuner.evaluate tfidf|zeroshot|fewshot|lora"""
import argparse
import json
import time
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from . import data, lora
from .constrained import build_trie, classify
from .model import load

ROOT = Path(__file__).resolve().parent.parent


def features():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )


def run_tfidf(train, splits, labels):
    clf = make_pipeline(features(), LogisticRegression(C=10, max_iter=2000))
    clf.fit([t for t, _ in train], [y for _, y in train])
    out = {}
    for name, rows in splits.items():
        texts = [t for t, _ in rows]
        started = time.time()
        probs = clf.predict_proba(texts)
        seconds = time.time() - started
        best = probs.argmax(1)
        out[name] = {"pred": [clf.classes_[i] for i in best], "conf": [float(x) for x in probs.max(1)],
                     "ms_per_query": 1000 * seconds / len(rows)}
    return out


def nearest_examples(train, texts, k):
    vec = features()
    matrix = vec.fit_transform([t for t, _ in train])
    scores = (vec.transform(texts) @ matrix.T).toarray()
    # Most similar example last, closest to the question.
    return [[train[i] for i in row.argsort()[-k:]] for row in scores]


def run_llm(kind, train, splits, labels, adapter, batch_size, limit):
    model, tokenizer = load()
    if kind == "lora":
        lora.inject(model)
        lora.load_adapter(model, torch.load(ROOT / adapter / "adapter.pt", map_location=model.device))
        lora.merge(model)
    model.eval()
    trie = build_trie([data.target_ids(tokenizer, label) for label in labels])
    out = {}
    for name, rows in splits.items():
        rows = rows[:limit] if limit else rows
        texts = [t for t, _ in rows]
        if kind == "lora":
            msgs = [data.messages(t) for t in texts]
        elif kind == "zeroshot":
            msgs = [data.messages(t, labels=labels) for t in texts]
        else:
            shots = nearest_examples(train, texts, 10)
            msgs = [data.messages(t, labels=labels, examples=s) for t, s in zip(texts, shots)]
        prompts = [data.prompt_ids(tokenizer, m) for m in msgs]
        pred, conf, started = [], [], time.time()
        for i in range(0, len(prompts), batch_size):
            for index, c in classify(model, prompts[i:i + batch_size], trie,
                                     tokenizer.pad_token_id, model.device):
                pred.append(labels[index])
                conf.append(c)
            if i // batch_size % 25 == 0:
                print(f"{kind} {name} {i + batch_size}/{len(prompts)} {time.time()-started:.0f}s", flush=True)
        out[name] = {"pred": pred, "conf": conf, "ms_per_query": 1000 * (time.time() - started) / len(rows),
                     "mean_prompt_tokens": sum(map(len, prompts)) / len(prompts)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("system", choices=["tfidf", "zeroshot", "fewshot", "lora"])
    p.add_argument("--adapter", default="adapters/r16")
    p.add_argument("--name")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    train, val, test, labels = data.load()
    splits = {"val": val, "test": test}
    if args.system == "tfidf":
        out = run_tfidf(train, splits, labels)
    else:
        out = run_llm(args.system, train, splits, labels, args.adapter, args.batch_size, args.limit)
    for name, rows in splits.items():
        out[name]["gold"] = [y for _, y in rows][:len(out[name]["pred"])]
        hits = sum(g == p for g, p in zip(out[name]["gold"], out[name]["pred"]))
        print(f"{args.system} {name} accuracy {hits / len(out[name]['pred']):.4f}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{args.name or args.system}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
