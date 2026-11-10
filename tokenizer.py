import string


class CharTokenizer:
    """Character-level tokenizer: letters, comma, period, space and newline,
    plus an unknown token and optional single-character special tokens
    (e.g. "@", "#")."""

    UNK = "�"
    PAD = "#"  # always in the vocab; must not appear in the raw data

    def __init__(self, special_tokens=""):
        chars = self.UNK + string.ascii_letters + ",. \n" + self.PAD + special_tokens
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def pad_id(self):
        return self.stoi[self.PAD]

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text):
        """Convert a string to a list of token ids (unknown chars -> UNK)."""
        unk = self.stoi[self.UNK]
        return [self.stoi.get(ch, unk) for ch in text]

    def decode(self, ids):
        """Convert a list of token ids back to a string."""
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    tok = CharTokenizer(special_tokens="@#")
    ids = tok.encode("Hello, world.@\nBye!")
    print(ids, repr(tok.decode(ids)), tok.vocab_size)
    print(tok.decode(tok.encode("This is a test.")) == "This is a test.")
