import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "base_model"))  # reuse tokenizer/model; appended so local data_prep/inference win

from tokenizer import CharTokenizer  # noqa: E402

DATA_DIR = HERE / "data"
LABELS = ["negative", "positive"]


class SentimentDataset(Dataset):
    """One item per CSV row: (ids, label).
    Texts longer than seq_len tokens are truncated."""

    def __init__(self, csv_path, tokenizer, seq_len):
        self.items = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ids = tokenizer.encode(row["text"])[:seq_len]
                self.items.append((torch.tensor(ids, dtype=torch.long), int(row["label"])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate_fn(pad_id):
    """Right-pad to the longest text in the batch.
    Returns ids (B, T), pad_mask (B, T) True = real token, labels (B,)."""

    def collate(batch):
        xs, ys = zip(*batch)
        T = max(len(x) for x in xs)
        ids = torch.full((len(xs), T), pad_id, dtype=torch.long)
        mask = torch.zeros(len(xs), T, dtype=torch.bool)
        for i, x in enumerate(xs):
            ids[i, : len(x)] = x
            mask[i, : len(x)] = True  # mask built from length, not from `ids != pad_id`
        return ids, mask, torch.tensor(ys, dtype=torch.long)

    return collate


def get_dataloader(csv_path, tokenizer, seq_len=32, batch_size=16, shuffle=True):
    dataset = SentimentDataset(csv_path, tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=make_collate_fn(tokenizer.pad_id))


if __name__ == "__main__":
    tok = CharTokenizer()
    loader = get_dataloader(DATA_DIR / "train.csv", tok, batch_size=4)
    ids, mask, y = next(iter(loader))
    print(ids.shape, mask.shape, y.shape)
    print(repr(tok.decode(ids[0][mask[0]].tolist())), y[0].item())
