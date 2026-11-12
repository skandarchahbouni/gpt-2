import torch
import torch.nn as nn

from data_prep import CHAT_TOKENS  # also sets up sys.path for `base_model.xxx`
from base_model.model import GPTModel  # noqa: E402  (the architecture is NOT changed)
from base_model.tokenizer import CharTokenizer  # noqa: E402


def resize_vocab(model, new_vocab_size):
    """Grow the two vocab-sized layers (token embedding + output head) to `new_vocab_size`.
    Old rows are copied, so the old tokens keep exactly what the base model learned.
    New rows start at the mean of the old ones (a neutral starting point)."""
    old_vocab_size, emb_dim = model.tok_emb.weight.shape

    # token embedding: (vocab_size, emb_dim)
    new_emb = nn.Embedding(new_vocab_size, emb_dim)
    # output head: Linear(emb_dim -> vocab_size), its weight is also (vocab_size, emb_dim)
    new_head = nn.Linear(emb_dim, new_vocab_size, bias=False)

    with torch.no_grad():
        new_emb.weight[:old_vocab_size] = model.tok_emb.weight
        new_emb.weight[old_vocab_size:] = model.tok_emb.weight.mean(dim=0)
        new_head.weight[:old_vocab_size] = model.out_head.weight
        new_head.weight[old_vocab_size:] = model.out_head.weight.mean(dim=0)

    model.tok_emb = new_emb.to(model.tok_emb.weight.device)
    model.out_head = new_head.to(model.out_head.weight.device)
    return model


def load_base_for_sft(checkpoint_path, device="cpu"):
    """Load a pre-trained base checkpoint and prepare it for chat fine-tuning:
    extend the tokenizer with the chat tokens and resize the model to match.
    Returns (model, tokenizer, cfg, special_tokens)."""
    # 1. The pre-trained base model, exactly as it was trained
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = dict(ckpt["cfg"])
    model = GPTModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    # 2. New tokenizer = old vocab + chat tokens at the END -> old ids are unchanged
    old_tok = CharTokenizer(special_tokens=ckpt["special_tokens"])
    special_tokens = ckpt["special_tokens"] + CHAT_TOKENS
    tokenizer = CharTokenizer(special_tokens=special_tokens)
    print(f"vocab: {old_tok.vocab_size} -> {tokenizer.vocab_size}  (new: {CHAT_TOKENS!r})")

    # 3. Resize embedding + output head to the new vocab size
    resize_vocab(model, tokenizer.vocab_size)
    cfg["vocab_size"] = tokenizer.vocab_size  # so a saved cfg rebuilds the resized model
    return model, tokenizer, cfg, special_tokens


if __name__ == "__main__":
    from data_prep import ROOT

    model, tokenizer, cfg, _ = load_base_for_sft(ROOT / "checkpoints" / "epoch_005.pt")
    ids = torch.tensor([tokenizer.encode("<hi>{")])  # (batch=1, seq_len=5)
    print(ids.shape, "->", model(ids).shape)  # (1, 5) -> (1, 5, 62)
