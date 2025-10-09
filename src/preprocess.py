"""src/preprocess.py
Dataset loading & preprocessing helpers.
Supports both a synthetic toy dataset (for CI / smoke tests) and real language-
model corpora such as WikiText-2 via HuggingFace *datasets*.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Tuple, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader, random_split

# External dependencies -------------------------------------------------------
from datasets import load_dataset  # type: ignore
from transformers import GPT2TokenizerFast  # type: ignore


# -----------------------------------------------------------------------------
# Synthetic toy dataset – keeps smoke tests lightweight & offline
# -----------------------------------------------------------------------------
class _SyntheticLMDataset(Dataset):
    """Tiny random LM dataset (uniform token sampling)."""

    def __init__(self, vocab_size: int = 100, seq_len: int = 32, num_samples: int = 1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        rng = random.Random(0)
        self.samples = [
            torch.tensor([rng.randrange(vocab_size) for _ in range(seq_len)], dtype=torch.long)
            for _ in range(num_samples)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return {"input_ids": self.samples[idx]}


# -----------------------------------------------------------------------------
# WikiText-2 loading & tokenisation
# -----------------------------------------------------------------------------
class _WikiText2Dataset(Dataset):
    """WikiText-2 processed into fixed-length sequences."""

    _TOKENIZER: GPT2TokenizerFast | None = None  # cached singleton

    def __init__(self, split: str = "train", seq_len: int = 1024):
        super().__init__()
        if _WikiText2Dataset._TOKENIZER is None:
            _WikiText2Dataset._TOKENIZER = GPT2TokenizerFast.from_pretrained("gpt2")
            # ensure an EOS token exists (gpt2 has <|endoftext|>)
            _WikiText2Dataset._TOKENIZER.pad_token = _WikiText2Dataset._TOKENIZER.eos_token

        tok = _WikiText2Dataset._TOKENIZER
        ds_hf = load_dataset("mikasenghaas/wikitext-2", split=split)

        # Concatenate all documents then chunk --------------------------------
        eos_id = tok.eos_token_id
        all_ids: List[int] = []
        for rec in ds_hf["text"]:
            if rec is None or len(rec.strip()) == 0:
                continue
            all_ids.extend(tok.encode(rec, add_special_tokens=False))
            all_ids.append(eos_id)

        # ensure length is multiple of seq_len
        n_tokens = len(all_ids)
        n_seq = n_tokens // seq_len
        self.data = torch.tensor(all_ids[: n_seq * seq_len], dtype=torch.long).view(n_seq, seq_len)

    # ---------------- Dataset interface -------------------------------------
    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return {"input_ids": self.data[idx]}

    @property
    def vocab_size(self) -> int:
        assert _WikiText2Dataset._TOKENIZER is not None
        return _WikiText2Dataset._TOKENIZER.vocab_size


# -----------------------------------------------------------------------------
# Public factory
# -----------------------------------------------------------------------------

def get_dataloaders(dataset_cfg: Dict, batch_size: int = 32) -> Tuple[DataLoader, DataLoader, int]:
    """Return (train_dl, val_dl, vocab_size)."""

    name = dataset_cfg.get("name", "synthetic").lower()
    seq_len = int(dataset_cfg.get("seq_len", 32))
    val_split = float(dataset_cfg.get("val_split", 0.1))

    # ---------------- Instance creation --------------------------------------
    if name == "synthetic":
        full_ds = _SyntheticLMDataset(
            vocab_size=int(dataset_cfg.get("vocab_size", 100)),
            seq_len=seq_len,
            num_samples=int(dataset_cfg.get("num_samples", 1024)),
        )
        vocab_size = int(dataset_cfg.get("vocab_size", 100))
    elif name in {"wikitext-2", "wikitext2"}:
        full_ds = _WikiText2Dataset(split="train", seq_len=seq_len)
        vocab_size = full_ds.vocab_size
        # Build validation set separately (keeps sequence alignment)
        val_ds = _WikiText2Dataset(split="validation", seq_len=seq_len)
        dl_kwargs = dict(batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        return (
            DataLoader(full_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
            DataLoader(val_ds, **dl_kwargs),
            vocab_size,
        )
    else:
        raise ValueError(f"Unknown dataset '{name}'.")

    # -------- generic random split (for synthetic)
    n_val = max(1, int(len(full_ds) * val_split))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    dl_kwargs = dict(batch_size=batch_size, num_workers=0, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, **dl_kwargs),
        DataLoader(val_ds, shuffle=False, **dl_kwargs),
        vocab_size,
    )
