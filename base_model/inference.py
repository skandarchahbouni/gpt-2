import argparse
import sys

import torch

from model import GPT_CONFIG, GPTModel
from tokenizer import CharTokenizer


# --- decoding strategies: each maps next-token logits (batch, vocab) -> ids (batch, 1) ---
def greedy(logits):
    """Pick the token with the highest probability."""
    # logits: (batch, vocab_size)
    return torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)


def temperature_sample(logits, temperature=1.0):
    """Sample from softmax(logits / temperature).
    T < 1 sharpens the distribution (-> greedy as T -> 0), T > 1 flattens it (more random)."""
    assert temperature > 0, "temperature must be > 0 (use greedy for the T -> 0 limit)"
    # logits: (batch, vocab_size)
    probs = torch.softmax(logits / temperature, dim=-1)  # (batch, vocab_size)
    return torch.multinomial(probs, num_samples=1)  # (batch, 1)


STRATEGIES = ["greedy", "temperature"]


@torch.no_grad()
def generate(model, ids, max_new_tokens, strategy="greedy", temperature=1.0, context_length=None):
    """Autoregressively extend `ids` (batch, seq_len) by `max_new_tokens` tokens."""
    model.eval()
    context_length = context_length or GPT_CONFIG["context_length"]
    for _ in range(max_new_tokens):
        # ids: (batch, seq_len), grows by 1 each step
        context = ids[:, -context_length:]  # (batch, min(seq_len, context_length))
        # TODO: batch > 1 with prompts of different lengths needs padding, so we would have to
        # pass a pad_mask here: model(context, pad_mask). Note that the logits[:, -1, :] below
        # then reads a pad position for the shorter prompts, so it needs left-padding
        # (plus position ids that skip the pads) or per-row last-real-token indexing.
        # With batch = 1 there is no padding, so no mask is needed.
        logits = model(context)  # (batch, ctx_len, vocab_size)
        logits = logits[:, -1, :]  # last position only: (batch, vocab_size)
        if strategy == "greedy":
            next_id = greedy(logits)  # (batch, 1)
        elif strategy == "temperature":
            next_id = temperature_sample(logits, temperature)  # (batch, 1)
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        ids = torch.cat([ids, next_id], dim=1)  # (batch, seq_len + 1)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--strategy", choices=STRATEGIES, default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0, help="used by the temperature strategy")
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint saved by pre_train.py")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.checkpoint:
        # checkpoints from pre_train.py are dicts: weights under "model", plus the cfg and
        # special tokens used in training, so the model/tokenizer match what was trained
        ckpt = torch.load(args.checkpoint, map_location=device)
        tokenizer = CharTokenizer(special_tokens=ckpt["special_tokens"])
        model = GPTModel(ckpt["cfg"]).to(device)
        model.load_state_dict(ckpt["model"])
    else:
        print("[warning] no checkpoint given: using random weights, output will be gibberish")
        tokenizer = CharTokenizer()
        model = GPTModel(GPT_CONFIG).to(device)

    ids = torch.tensor(tokenizer.encode(args.prompt), device=device)  # (seq_len,)
    ids = ids.unsqueeze(0)  # add batch dim: (1, seq_len)
    context_length = model.pos_emb.num_embeddings  # the model's own context length
    out = generate(model, ids, args.max_new_tokens, args.strategy, args.temperature, context_length)  # (1, prompt_len + max_new_tokens)
    out = out.squeeze(0)  # drop batch dim: (prompt_len + max_new_tokens,)
    sys.stdout.reconfigure(encoding="utf-8")  # the UNK char "�" can't be printed by the Windows console codec
    print(tokenizer.decode(out.tolist()))


if __name__ == "__main__":
    main()
