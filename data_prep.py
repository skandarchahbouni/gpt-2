import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer


class TextDataset(Dataset):
    """Tokenizes a text and serves (x, y) pairs of length `block_size`,
    where y is x shifted one token to the right (next-token targets)."""

    def __init__(self, text, tokenizer, block_size):
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, i):
        x = self.data[i : i + self.block_size]
        y = self.data[i + 1 : i + self.block_size + 1]
        return x, y


def get_dataloader(path, tokenizer, block_size=32, batch_size=16, shuffle=True):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    dataset = TextDataset(text, tokenizer, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    tok = CharTokenizer()
    loader = get_dataloader("data/data.txt", tok, block_size=8, batch_size=4)
    X, Y = next(iter(loader))
    print(X.shape, Y.shape)  # (4, 8) (4, 8)
    print(repr(tok.decode(X[0].tolist())))
    print(repr(tok.decode(Y[0].tolist())))
