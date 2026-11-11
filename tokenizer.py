import string


class CharTokenizer:
    """Character-level tokenizer (RoBERTa-style special tokens): letters, comma, period,
    space and newline, plus an unknown token and the special tokens
    PAD "#", BOS "<", EOS ">", MASK "?".

    The special characters must not appear in the raw data."""

    UNK = "�"
    PAD = "#"
    BOS = "<"
    EOS = ">"
    MASK = "?"
    SPECIALS = PAD + BOS + EOS + MASK

    def __init__(self):
        chars = self.UNK + string.ascii_letters + ",. \n" + self.SPECIALS
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def pad_id(self):
        return self.stoi[self.PAD]

    @property
    def bos_id(self):
        return self.stoi[self.BOS]

    @property
    def eos_id(self):
        return self.stoi[self.EOS]

    @property
    def mask_id(self):
        return self.stoi[self.MASK]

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
    tok = CharTokenizer()
    ids = tok.encode("<Hello, ?orld.>#")
    print(ids, repr(tok.decode(ids)), tok.vocab_size)
    print(tok.decode(tok.encode("This is a test.")) == "This is a test.")
