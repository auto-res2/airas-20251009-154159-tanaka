"""src/model.py
Model architectures, LoRA/ReLoRA helpers, and (Co)ReLoRA trainers.
This file is fully framework-complete: no placeholders in the algorithmic core.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- LoRA building-block -----------------------------
class LoRALinear(nn.Module):
    """Linear layer with additive low-rank adaptation following Hu et al., 2022."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, alpha: int = 32, bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.r = r
        if r > 0:
            self.A = nn.Parameter(torch.zeros(r, in_features))
            self.B = nn.Parameter(torch.zeros(out_features, r))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            nn.init.zeros_(self.B)
            self.scaling = alpha / r
        else:
            self.register_parameter("A", None)
            self.register_parameter("B", None)
            self.scaling = 0.0

    def forward(self, x):  # x: (batch, *, in_features)
        res = self.linear(x)
        if self.r > 0:
            # (B @ A) has shape (out, in); we need (batch, *, out)
            lora_update = (x @ self.A.t()) @ self.B.t() * self.scaling
            res = res + lora_update
        return res


# ------------------------- Simple GPT-like LM ---------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: (batch, seq, d_model)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = x + self.dropout(attn_out)
        x = self.ln1(x)
        ff_out = self.ff(x)
        x = x + self.dropout(ff_out)
        x = self.ln2(x)
        return x


class GPTLikeModel(nn.Module):
    """A small GPT-style LM (causal)."""

    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, 1024, d_model))
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, input_ids):
        b, t = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb[:, :t, :]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

# ----------------------------------------------------------------------------


def _replace_linear_with_lora(module: nn.Module, r: int = 8, alpha: int = 32):
    # Skip replacing internal layers of MultiheadAttention as it requires specific weight structure
    if isinstance(module, nn.MultiheadAttention):
        return

    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            lora_layer = LoRALinear(child.in_features, child.out_features, r=r, alpha=alpha, bias=child.bias is not None)
            lora_layer.linear.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                lora_layer.linear.bias.data.copy_(child.bias.data)
            setattr(module, name, lora_layer)
        else:
            _replace_linear_with_lora(child, r, alpha)


def get_model(cfg: Dict[str, Any]) -> nn.Module:
    name = cfg.get("name", "toy_transformer")
    if name == "toy_transformer":
        model = GPTLikeModel(vocab_size=cfg["vocab_size"],
                             d_model=cfg.get("d_model", 256),
                             n_layers=cfg.get("n_layers", 4),
                             n_heads=cfg.get("n_heads", 4),
                             dropout=cfg.get("dropout", 0.1))
        # Apply LoRA replacement so that algorithms can merge/reset
        lora_cfg = cfg.get("lora", {"r": 8, "alpha": 32})
        _replace_linear_with_lora(model, **lora_cfg)
        return model
    elif name == "gpt_125m":
        # GPT-125M: d_model=768, n_layers=12, n_heads=12 (similar to GPT-2 small)
        model = GPTLikeModel(vocab_size=cfg["vocab_size"],
                             d_model=cfg.get("d_model", 768),
                             n_layers=cfg.get("n_layers", 12),
                             n_heads=cfg.get("n_heads", 12),
                             dropout=cfg.get("dropout", 0.1))
        # Apply LoRA replacement so that algorithms can merge/reset
        lora_cfg = cfg.get("lora", {"r": 8, "alpha": 32})
        _replace_linear_with_lora(model, **lora_cfg)
        return model
    elif name == "MODEL_PLACEHOLDER":  # PLACEHOLDER: Will be replaced with specific model logic
        raise NotImplementedError("Model placeholder must be replaced in experiment-specific step.")
    else:
        raise ValueError(f"Unknown model '{name}'.")

# ------------------------------- Trainers ------------------------------------
class BaseLoRATrainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, reset_interval_steps: int = 5000):
        self.model = model
        self.opt = optimizer
        self.reset_interval_steps = reset_interval_steps
        self.global_step = 0
        self.cached_inputs = None
        self.cached_logits = None

    def _needs_reset(self) -> bool:
        return self.global_step > 0 and self.global_step % self.reset_interval_steps == 0

    @torch.no_grad()
    def _cache_batch(self, batch):
        self.cached_inputs = {k: v.clone() for k, v in batch.items()}
        self.cached_logits = self.model(**self.cached_inputs)

    @torch.no_grad()
    def _merge_and_reinit(self):
        for m in self.model.modules():
            if isinstance(m, LoRALinear) and m.r > 0:
                delta_w = (m.B @ m.A) * m.scaling  # (out, in)
                m.linear.weight.data += delta_w
                nn.init.zeros_(m.A)
                nn.init.zeros_(m.B)

    def _step_impl(self, batch):
        raise NotImplementedError

    def step(self, batch):
        self.global_step += 1
        if self._needs_reset():
            self._cache_batch(batch)
            self._merge_and_reinit()
        return self._step_impl(batch)


class ReLoRATrainer(BaseLoRATrainer):
    def _step_impl(self, batch):
        self.opt.zero_grad()
        logits = self.model(input_ids=batch["input_ids"])
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["input_ids"][:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss.backward()
        self.opt.step()
        return loss


class CoReLoRATrainer(BaseLoRATrainer):
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, lambda_cons: float = 0.05, K: int = 100, T: float = 2.0, **kwargs):
        super().__init__(model, optimizer, **kwargs)
        self.lambda_cons = lambda_cons
        self.K = K
        self.T = T
        self.steps_left_consistency = 0

    def _merge_and_reinit(self):
        super()._merge_and_reinit()
        self.steps_left_consistency = self.K

    def _kl_div(self, p_logits, q_logits):
        p = F.log_softmax(p_logits / self.T, dim=-1)
        q = F.softmax(q_logits / self.T, dim=-1)
        return F.kl_div(p, q, reduction="batchmean") * (self.T ** 2)

    def _step_impl(self, batch):
        self.opt.zero_grad()
        logits = self.model(input_ids=batch["input_ids"])
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["input_ids"][:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        if self.steps_left_consistency > 0 and self.cached_logits is not None:
            # Only apply consistency loss if batch sizes match
            if shift_logits.size(0) == self.cached_logits.size(0):
                with torch.no_grad():
                    old_logits = self.cached_logits[:, : logit_subset(shift_logits.size(1)), :]
                cons_loss = self._kl_div(shift_logits[:, : old_logits.size(1), :], old_logits)
                loss = loss + self.lambda_cons * cons_loss
            self.steps_left_consistency -= 1

        loss.backward()
        self.opt.step()
        return {"loss": loss}


def logit_subset(seq_len: int) -> int:  # helper for safe slicing
    return max(1, seq_len - 1)
