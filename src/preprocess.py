"""src/preprocess.py
Data loading and preprocessing utilities.

This module implements real, *token-level* language-model datasets based on
HuggingFace ``datasets`` + ``transformers`` so that the training pipeline works
out-of-the-box for the robustness-ablation experiments described in the paper.

Supported datasets (``dataset_cfg['name']``)
1. "synthetic" – tiny random dataset useful for CI / smoke tests.
2. "wikitext-2" – raw WikiText-2 benchmark (HF id *mikasenghaas/wikitext-2*).
   • Optional ``noise_prob`` ∈ [0,1]: probability of randomly replacing a token
     with another token **during training only** (corruption is *not* applied to
     validation).

Returned objects
---------------
get_dataloaders(...) → (train_dl, val_dl, vocab_size)
Each DataLoader yields a dict with a single key ``"input_ids"`` containing a
LongTensor of shape *(seq_len,)*.
"""
from __future__ import annotations

import math
import random
from typing import Tuple, List, Dict

import torch
from torch.utils.data import Dataset, DataLoader

# External libs ----------------------------------------------------------------
from datasets import load_dataset  # type: ignore
from transformers import GPT2TokenizerFast  # type: ignore

# ------------------------- Synthetic Dataset ---------------------------------
class _SyntheticLMDataset(Dataset):
    """Small random language-modeling dataset to keep smoke-tests lightweight."""

    def __init__(self, vocab_size: int = 100, seq_len: int = 32, num_samples: int = 1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        rng = random.Random(0)
        self.data = [torch.tensor([rng.randrange(vocab_size) for _ in range(seq_len)], dtype=torch.long) for _ in range(num_samples)]

    def __len__(self) -> int:  # noqa: D401 – simple
        return len(self.data)

    def __getitem__(self, idx):
        return {"input_ids": self.data[idx]}

# --------------------------- WikiText-2 Dataset ------------------------------
class _TokenSeqDataset(Dataset):
    """Dataset wrapper around *fixed-length* token sequences.

    Parameters
    ----------
    sequences: List[torch.Tensor]
        Each element is a 1-D LongTensor of length ``seq_len``.
    noise_prob: float, optional
        If >0, each returned sequence is corrupted **on-the-fly** by randomly
        replacing tokens with a uniform random token id with probability
        ``noise_prob``.  This is used for the *Noisy WikiText-2* ablation.
    vocab_size: int
        Needed to sample replacement tokens.
    """

    def __init__(self, sequences: List[torch.Tensor], noise_prob: float = 0.0, vocab_size: int | None = None):
        super().__init__()
        self.seqs = sequences
        self.noise_prob = noise_prob
        self.vocab_size = vocab_size
        assert 0.0 <= self.noise_prob <= 1.0, "noise_prob must be in [0,1]"

    def __len__(self):
        return len(self.seqs)

    def _corrupt(self, seq: torch.Tensor) -> torch.Tensor:
        if self.noise_prob == 0.0 or self.vocab_size is None:
            return seq
        mask = torch.rand(seq.shape) < self.noise_prob  # type: ignore[attr-defined]
        if mask.any():
            rand_tokens = torch.randint(low=0, high=self.vocab_size, size=(mask.sum().item(),), dtype=torch.long)
            seq = seq.clone()
            seq[mask] = rand_tokens
        return seq

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        seq = self._corrupt(seq)
        return {"input_ids": seq}

# ----------------------------------------------------------------------------

def _build_fixed_length_sequences(tokenizer, text_list: List[str], seq_len: int) -> List[torch.Tensor]:
    """Tokenise *text_list* and pack into non-overlapping sequences of length
    *seq_len*.  Any remaining partial sequence at the end is discarded so that
    every sample has identical length (and therefore needs no padding)."""
    # Tokenise ----------------------------------------------------------------
    tok = tokenizer(text_list, add_special_tokens=False, return_attention_mask=False, truncation=False)
    all_tokens: List[int] = []
    for ids in tok["input_ids"]:
        all_tokens.extend(ids)

    # Truncate to a multiple of seq_len --------------------------------------
    n_tokens = len(all_tokens)
    n_tokens = (n_tokens // seq_len) * seq_len
    all_tokens = all_tokens[:n_tokens]

    # Slice into contiguous blocks -------------------------------------------
    sequences = [torch.tensor(all_tokens[i : i + seq_len], dtype=torch.long) for i in range(0, n_tokens, seq_len)]
    return sequences

# ----------------------------------------------------------------------------

def get_dataloaders(dataset_cfg: Dict, batch_size: int = 32) -> Tuple[DataLoader, DataLoader, int]:
    """Factory that returns *(train_loader, val_loader, vocab_size)* for the
    requested dataset.  The DataLoaders emit dicts compatible with the training
    loop in ``src.train``.
    """

    name = dataset_cfg.get("name", "synthetic")
    seq_len = dataset_cfg.get("seq_len", 128)

    if name == "synthetic":
        vocab_size = dataset_cfg.get("vocab_size", 100)
        full_ds = _SyntheticLMDataset(vocab_size=vocab_size, seq_len=seq_len)
        # 90/10 split ---------------------------------------------------------
        val_split = dataset_cfg.get("val_split", 0.1)
        n_val = max(1, int(len(full_ds) * val_split))
        n_train = len(full_ds) - n_val
        train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    elif name == "wikitext-2":
        # ---------------- Tokeniser -----------------------------------------
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token  # ensure defined
        vocab_size = tokenizer.vocab_size

        # --------------- Load HF dataset ------------------------------------
        hf_id = dataset_cfg.get("hf_id", "mikasenghaas/wikitext-2")
        ds = load_dataset(hf_id)
        train_text = list(ds["train"]["text"])  # Convert to list for tokenizer
        val_text = list(ds["validation"]["text"])

        # --------------- Build sequences ------------------------------------
        train_seqs = _build_fixed_length_sequences(tokenizer, train_text, seq_len)
        val_seqs = _build_fixed_length_sequences(tokenizer, val_text, seq_len)

        noise_prob = dataset_cfg.get("noise_prob", 0.0)  # training corruption only
        train_ds = _TokenSeqDataset(train_seqs, noise_prob=noise_prob, vocab_size=vocab_size)
        val_ds = _TokenSeqDataset(val_seqs, noise_prob=0.0, vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown dataset '{name}'.")

    # ------------------ DataLoaders -----------------------------------------
    dl_kwargs = dict(batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    dl_train = DataLoader(train_ds, **dl_kwargs)
    dl_val = DataLoader(val_ds, **{**dl_kwargs, "shuffle": False})

    return dl_train, dl_val, vocab_size
