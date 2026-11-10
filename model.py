import torch
import torch.nn as nn

from tokenizer import CharTokenizer

GPT_CONFIG = {
    "vocab_size": CharTokenizer().vocab_size,  # 58 (incl. PAD)
    "context_length": 32,  # max sequence length
    "emb_dim": 64,  # embedding dimension
    "n_heads": 4,  # attention heads
    "n_layers": 2,  # number of transformer blocks
    "ff_mult": 4,  # feed-forward hidden size = ff_mult * emb_dim
    "drop_rate": 0.1,  # dropout probability
}


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))  # gamma, (emb_dim,)
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # beta, (emb_dim,)

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        mean = x.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (batch, seq_len, 1)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)  # (batch, seq_len, emb_dim)
        return self.scale * x_norm + self.shift  # (batch, seq_len, emb_dim)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        assert emb_dim % cfg["n_heads"] == 0, "emb_dim must be divisible by n_heads"
        self.n_heads = cfg["n_heads"]
        self.head_dim = emb_dim // cfg["n_heads"]

        self.W_q = nn.Linear(emb_dim, emb_dim)
        self.W_k = nn.Linear(emb_dim, emb_dim)
        self.W_v = nn.Linear(emb_dim, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.drop = nn.Dropout(cfg["drop_rate"])

        # upper-triangular mask: True where a token would attend to the future
        T = cfg["context_length"]
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1))

    def forward(self, x, pad_mask=None):
        # x: (batch, seq_len, emb_dim); pad_mask: (batch, seq_len), True = real token
        B, T, _ = x.shape

        # project, then split heads -> (batch, n_heads, seq_len, head_dim)
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # scores -> (batch, n_heads, seq_len, seq_len)
        scores = q @ k.transpose(2, 3) / self.head_dim**0.5
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))  # causal mask
        if pad_mask is not None:
            # no query attends to padded keys. A row is never fully masked: with right
            # padding, position 0 is real, so every query still sees at least that key.
            scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        weights = self.drop(torch.softmax(scores, dim=-1))

        # weighted sum of values, then merge heads -> (batch, seq_len, emb_dim)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)  # (batch, seq_len, emb_dim)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg["ff_mult"] * cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], hidden),  # expand
            nn.GELU(),
            nn.Linear(hidden, cfg["emb_dim"]),  # project back
        )

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        return self.layers(x)  # (batch, seq_len, emb_dim)


class TransformerDecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.att = MultiHeadAttention(cfg)
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, pad_mask=None):
        # x: (batch, seq_len, emb_dim)
        x = x + self.drop(self.att(self.norm1(x), pad_mask))  # (batch, seq_len, emb_dim)
        x = x + self.drop(self.ff(self.norm2(x)))  # (batch, seq_len, emb_dim)
        return x  # (batch, seq_len, emb_dim)


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])
        self.blocks = nn.ModuleList([TransformerDecoderBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, ids, pad_mask=None):
        # ids: (batch, seq_len); pad_mask: (batch, seq_len), True = real token (None = no padding)
        batch, seq_len = ids.shape
        tok = self.tok_emb(ids)  # (batch, seq_len, emb_dim)
        pos = self.pos_emb(torch.arange(seq_len).to(ids.device))  # (seq_len, emb_dim)
        x = self.drop(tok + pos)  # (batch, seq_len, emb_dim)
        for block in self.blocks:
            x = block(x, pad_mask)  # (batch, seq_len, emb_dim)
        x = self.final_norm(x)  # (batch, seq_len, emb_dim)
        logits = self.out_head(x)  # (batch, seq_len, vocab_size)
        return logits


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPTModel(GPT_CONFIG).to(device)
    ids = torch.randint(0, GPT_CONFIG["vocab_size"], (2, 8)).to(device)  # (batch=2, seq_len=8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPTModel(GPT_CONFIG).to(device)
    ids = torch.randint(0, GPT_CONFIG["vocab_size"], (2, 8)).to(device)  # (batch=2, seq_len=8)
    logits = model(ids)
    print(ids.shape, "->", logits.shape)  # (2, 8) -> (2, 8, 57)
