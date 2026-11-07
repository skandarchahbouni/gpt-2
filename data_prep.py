import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer


class TextDataset(Dataset):
    """Tokenizes a text and serves (x, y) pairs of length `seq_len`,
    where y is x shifted one token to the right (next-token targets)."""

    def __init__(self, text, tokenizer, seq_len):
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, i):
        x = self.data[i : i + self.seq_len]
        y = self.data[i + 1 : i + self.seq_len + 1]
        return x, y


def get_dataloader(path, tokenizer, seq_len=32, batch_size=16, shuffle=True):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    dataset = TextDataset(text, tokenizer, seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    tok = CharTokenizer()
    loader = get_dataloader("data/data.txt", tok, seq_len=8, batch_size=4)
    X, Y = next(iter(loader))
    print(X.shape, Y.shape)  # (4, 8) (4, 8)
    print(repr(tok.decode(X[0].tolist())))
    print(repr(tok.decode(Y[0].tolist())))
