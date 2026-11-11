import re
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent  # repo root

IGNORE_INDEX = -100  # target value skipped by F.cross_entropy(ignore_index=...)

# A phrase = text up to and including a run of delimiters (",", ".", "\n"),
# or the trailing text if the file doesn't end with a delimiter.
PHRASE_RE = re.compile(r"[^,.\n]*[,.\n]+|[^,.\n]+$")


def split_phrases(text):
    """Split `text` into phrases; the delimiters stay at the end of each phrase."""
    return PHRASE_RE.findall(text)


class PhraseDataset(Dataset):
    """One item per phrase: (x, y) where y is x shifted one token to the right.
    Phrases longer than seq_len + 1 tokens are truncated (after tokenization);
    phrases with fewer than 2 tokens have no (x, y) pair and are dropped.
    Items have variable length: padding happens per batch in `make_collate_fn`."""

    def __init__(self, text, tokenizer, seq_len):
        self.items = []
        for phrase in split_phrases(text):
            ids = tokenizer.encode(phrase)[: seq_len + 1]
            if len(ids) >= 2:
                t = torch.tensor(ids, dtype=torch.long)
                self.items.append((t[:-1], t[1:]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate_fn(pad_id):
    """Right-pad a batch to its longest sequence.
    Returns x (B, T) padded with pad_id, y (B, T) padded with IGNORE_INDEX,
    and pad_mask (B, T): True for real tokens, False for padding."""

    def collate(batch):
        xs, ys = zip(*batch)
        T = max(len(x) for x in xs)
        x = torch.full((len(xs), T), pad_id, dtype=torch.long)
        y = torch.full((len(xs), T), IGNORE_INDEX, dtype=torch.long)
        for i, (xi, yi) in enumerate(zip(xs, ys)):
            x[i, : len(xi)] = xi
            y[i, : len(yi)] = yi
        return x, y, x != pad_id

    return collate


def get_dataloader(path, tokenizer, seq_len=32, batch_size=16, shuffle=True):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    dataset = PhraseDataset(text, tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate_fn(tokenizer.pad_id))


if __name__ == "__main__":
    tok = CharTokenizer()
    loader = get_dataloader(ROOT / "data" / "train.txt", tok, seq_len=32, batch_size=4)
    X, Y, M = next(iter(loader))
    print(X.shape, Y.shape, M.shape)
    print(repr(tok.decode(X[0].tolist())))
    print(Y[0].tolist())
    print(M[0].tolist())
