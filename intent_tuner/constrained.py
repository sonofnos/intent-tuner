"""Greedy decoding restricted to the label set, so the model cannot invent an intent."""
import torch


def build_trie(sequences):
    """sequences: token id lists, one per label, each ending in EOS."""
    root = {}
    for index, seq in enumerate(sequences):
        node = root
        for token in seq[:-1]:
            node = node.setdefault(token, {})
        node[seq[-1]] = index
    return root


@torch.no_grad()
def classify(model, prompts, trie, pad_id, device):
    """Returns (label index, confidence) per prompt.

    Confidence is the product of the probabilities of the choices made, renormalised over
    the tokens that were still allowed at each step.
    """
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)

    nodes = [trie] * len(prompts)
    result = [None] * len(prompts)
    logprob = [0.0] * len(prompts)
    past = None
    while any(r is None for r in result):
        out = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
        if ids.device.type == "mps":
            torch.mps.empty_cache()
        logits = out.logits[:, -1, :].float().cpu()
        chosen = []
        for row, node in enumerate(nodes):
            if result[row] is not None:
                chosen.append(pad_id)
                continue
            allowed = list(node)
            probs = torch.log_softmax(logits[row, allowed], dim=-1)
            best = int(probs.argmax())
            token = allowed[best]
            logprob[row] += float(probs[best])
            if isinstance(node[token], int):
                result[row] = node[token]
            else:
                nodes[row] = node[token]
            chosen.append(token)
        ids = torch.tensor(chosen, device=device).unsqueeze(1)
        positions = positions[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
    return [(r, float(torch.tensor(lp).exp())) for r, lp in zip(result, logprob)]
