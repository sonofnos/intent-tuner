# intent-tuner

I fine-tuned a 0.5B language model to route bank customer messages into 77 intents, and compared it with the cheaper ways of doing the same job. LoRA is written out by hand in [intent_tuner/lora.py](intent_tuner/lora.py) and tested against the `peft` library.

The data is Banking77 (PolyAI, CC BY 4.0). Scores are on its official test set of 3,080 messages.

| System | Accuracy | ms per query, batched | Prompt tokens |
|---|---|---|---|
| Qwen2.5-0.5B with my LoRA adapter | 93.3% | 72.5 | 39 |
| TF-IDF and logistic regression | 91.5% | 0.1 | none |
| Untuned model, 10 retrieved examples in the prompt | 83.4% | 667 | 667 |
| Untuned model, label list in the prompt | 27.0% | 398 | 414 |

The full tables, intervals and common mistakes are in [docs/RESULTS.md](docs/RESULTS.md).

## Should you fine-tune at all?

Prompting alone is not enough for this model on this task. Fine-tuning beats the classical baseline by 1.8 points, and the difference is unlikely to be chance (McNemar p = 7e-05). It also costs hundreds of times more compute per query.

So my answer to a client would depend on the price of a mistake. If a wrong route is cheap, ship the TF-IDF model. If each one costs a support agent real time, the adapter earns its keep: at a 98% accuracy target it automates 82.5% of messages, against 77.7% for TF-IDF.

## How it works

- 8.8M trainable parameters out of 503M. Two epochs on 9,000 examples took 67 minutes on an M1 Pro.
- Decoding is restricted to the 77 labels with a token trie, so the model cannot invent an intent. All three model rows use it.
- The confidence cut for automation is picked on 1,003 validation messages and then applied to test.

## What went wrong on the way

- Memory climbed to 18 GB. Apple's GPU backend caches a graph per tensor shape, and every batch had a different width. I pad to fixed widths, clear the cache each step and use a batch of 8.
- The loss built a 150k-word output for every prompt token. It now builds output only from the first answer token, with a test that the value is unchanged.

## Limits

- One training run with one seed, at one rank and learning rate.
- The baseline got no hyperparameter search either.
- 6 of the 3,080 test messages also appear word for word in training.
- Latency is from a laptop and says nothing about a GPU server.
- Banking77 is clean English. I have not tested other languages or messages outside the 77 intents, and a constrained decoder will always pick one of them.

## Run it

```sh
pip install -r requirements.txt
./get_data.sh
python -m pytest
python -m intent_tuner.train
python -m intent_tuner.evaluate tfidf
python -m intent_tuner.evaluate zeroshot --batch-size 8
python -m intent_tuner.evaluate fewshot --batch-size 8
python -m intent_tuner.evaluate lora --batch-size 8
python -m intent_tuner.report
```
