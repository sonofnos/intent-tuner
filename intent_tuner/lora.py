"""LoRA written out by hand: frozen weight W plus a trainable low-rank update B @ A."""
import math

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = (self.dropout(x) @ self.A.T) @ self.B.T
        return self.base(x) + update * self.scaling

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        self.base.weight += (self.B @ self.A) * self.scaling
        return self.base


def _children(model):
    for parent in model.modules():
        for name, child in parent.named_children():
            yield parent, name, child


def inject(model, rank=16, alpha=32, dropout=0.05, targets=TARGETS):
    """Freeze the model and wrap every target linear layer. Returns the number wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    found = [(p, n, c) for p, n, c in _children(model) if n in targets and isinstance(c, nn.Linear)]
    for parent, name, child in found:
        setattr(parent, name, LoRALinear(child, rank, alpha, dropout))
    if not found:
        raise ValueError(f"no linear layers matched {targets}")
    return len(found)


def adapter_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def load_adapter(model, state):
    expected = set(adapter_state(model))
    if set(state) != expected:
        raise ValueError("adapter does not match this model: parameter names differ")
    model.load_state_dict(state, strict=False)


def merge(model):
    """Fold the updates into the base weights so inference costs the same as the base model."""
    for parent, name, child in list(_children(model)):
        if isinstance(child, LoRALinear):
            setattr(parent, name, child.merged())
    return model
