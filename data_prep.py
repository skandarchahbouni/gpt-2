import re

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer

IGNORE_INDEX = -100  # label value skipped by F.cross_entropy(ignore_index=...)

# A phrase = text up to and including a run of delimiters (",", ".", "\n"),
# or the trailing text if the file doesn't end with a delimiter.
PHRASE_RE = re.compile(r"[^,.\n]*[,.\n]+|[^,.\n]+$")


def split_phrases(text):
    """Split `text` into phrases; the delimiters stay at the end of each phrase."""
    return PHRASE_RE.findall(text)


class PhraseDataset(Dataset):
    """One item per phrase: the token ids wrapped as [BOS] ... [EOS].
    Phrases longer than seq_len - 2 tokens are truncated (so BOS/EOS always fit).
    Items have variable length: padding and masking happen per batch in `MLMCollator`."""

    def __init__(self, text, tokenizer, seq_len):
        self.items = []
        for phrase in split_phrases(text):
            ids = tokenizer.encode(phrase)[: seq_len - 2]
            if ids:
                self.items.append(torch.tensor([tokenizer.bos_id] + ids + [tokenizer.eos_id], dtype=torch.long))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class MLMCollator:
    """Right-pads a batch and applies RoBERTa-style dynamic masking (new masks every time
    a batch is built). Of the ~mlm_prob of real, non-BOS/EOS positions that are selected:
    80% -> MASK, 10% -> random token, 10% -> unchanged.
    Returns x (B, T) masked inputs, labels (B, T) original ids at selected positions and
    IGNORE_INDEX elsewhere, and pad_mask (B, T): True for real tokens, False for padding."""

    def __init__(self, tokenizer, mlm_prob=0.15, seed=None):
        self.tok = tokenizer
        self.mlm_prob = mlm_prob
        self.seed = seed
        self.reset()

    def reset(self):
        """Restart the RNG (call before each validation pass for identical masks)."""
        self.gen = torch.Generator()
        if self.seed is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(self.seed)

    def __call__(self, batch):
        tok = self.tok
        T = max(len(x) for x in batch)
        ids = torch.tensor([x.tolist() + [tok.pad_id] * (T - len(x)) for x in batch])  # (B, T)
        pad_mask = ids != tok.pad_id

        eligible = pad_mask & (ids != tok.bos_id) & (ids != tok.eos_id)
        rand = torch.rand(ids.shape, generator=self.gen)
        selected = (rand < self.mlm_prob) & eligible
        # WARNING: short phrases can end up with no selected token (e.g. 38% of 6-token
        # phrases at mlm_prob=0.15). Such rows add nothing to the loss, and if a whole batch
        # has no selected token, cross_entropy averages over 0 targets and returns NaN.
        # Unlikely with batch_size > 1 and enough phrases, but keep it in mind for tiny batches.

        labels = ids.clone()
        labels[~selected] = IGNORE_INDEX

        x = ids.clone()
        action = torch.rand(ids.shape, generator=self.gen)
        x[selected & (action < 0.8)] = tok.mask_id
        rnd = selected & (action >= 0.8) & (action < 0.9)
        # random replacement from the regular (non-special) vocab: ids [0, pad_id)
        x[rnd] = torch.randint(0, tok.pad_id, (int(rnd.sum()),), generator=self.gen)
        return x, labels, pad_mask  # the last 10% of selected positions stay unchanged


def get_dataloader(path, tokenizer, seq_len=32, batch_size=16, shuffle=True, mlm_prob=0.15, seed=None):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    dataset = PhraseDataset(text, tokenizer, seq_len)
    collator = MLMCollator(tokenizer, mlm_prob, seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


if __name__ == "__main__":
    tok = CharTokenizer()
    loader = get_dataloader("data/train.txt", tok, seq_len=32, batch_size=4)
    X, Y, M = next(iter(loader))
    print(X.shape, Y.shape, M.shape)
    print(repr(tok.decode(X[0].tolist())))
    print(Y[0].tolist())
    print(M[0].tolist())
