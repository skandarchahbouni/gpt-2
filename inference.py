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


def top_k_sample(logits, k=10, temperature=1.0):
    """Keep only the k highest logits, then sample from them (optionally with temperature)."""
    assert k >= 1, "k must be >= 1"
    # logits: (batch, vocab_size)
    k = min(k, logits.size(-1))  # k can't exceed the vocabulary size
    top_values, _ = torch.topk(logits, k, dim=-1)  # (batch, k), sorted descending
    kth_value = top_values[:, -1].unsqueeze(-1)  # (batch, 1): smallest logit we keep
    logits = logits.masked_fill(logits < kth_value, float("-inf"))  # (batch, vocab_size)
    return temperature_sample(logits, temperature)  # (batch, 1)


def top_p_sample(logits, p=0.9, temperature=1.0):
    """Nucleus sampling: keep the smallest set of top tokens whose cumulative probability >= p,
    then sample from them (temperature is applied before the cutoff)."""
    assert 0 < p <= 1, "p must be in (0, 1]"
    assert temperature > 0, "temperature must be > 0"
    # logits: (batch, vocab_size)
    probs = torch.softmax(logits / temperature, dim=-1)  # (batch, vocab_size)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)  # both (batch, vocab_size)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)  # (batch, vocab_size)
    # drop a token if the tokens ranked above it already reach p (so the token crossing p is kept,
    # and the top-1 token is always kept)
    remove_sorted = (cum_probs - sorted_probs) >= p  # (batch, vocab_size), in sorted order
    sorted_probs = sorted_probs.masked_fill(remove_sorted, 0.0)  # (batch, vocab_size)
    # multinomial renormalizes, so sample a position in sorted order, then map back to the vocab id
    sorted_choice = torch.multinomial(sorted_probs, num_samples=1)  # (batch, 1)
    sorted_choice = sorted_choice.squeeze(-1)  # (batch,)
    batch_idx = torch.arange(sorted_idx.size(0), device=sorted_idx.device)  # (batch,)
    next_id = sorted_idx[batch_idx, sorted_choice]  # row b -> sorted_idx[b, sorted_choice[b]]: (batch,)
    return next_id.unsqueeze(-1)  # (batch, 1)


def min_p_sample(logits, min_p=0.1, temperature=1.0):
    """Min-p sampling: keep tokens whose probability is >= min_p * (probability of the top token),
    then sample from them. The cutoff scales with the model's confidence (temperature is applied first)."""
    assert 0 <= min_p <= 1, "min_p must be in [0, 1]"
    assert temperature > 0, "temperature must be > 0"
    # logits: (batch, vocab_size)
    probs = torch.softmax(logits / temperature, dim=-1)  # (batch, vocab_size)
    max_prob = probs.max(dim=-1, keepdim=True).values  # (batch, 1)
    threshold = min_p * max_prob  # (batch, 1): relative to the top token
    probs = probs.masked_fill(probs < threshold, 0.0)  # (batch, vocab_size); top token always survives
    return torch.multinomial(probs, num_samples=1)  # (batch, 1), multinomial renormalizes


def beam_search(model, ids, max_new_tokens, num_beams, context_length):
    """Keep the `num_beams` most likely sequences (by cumulative log-probability) at every step
    and return the best one. Unlike the strategies above, it needs the model, so it has its own loop.
    No stop token exists, so all beams have equal length and no length normalization is needed."""
    B, T = ids.shape
    K = num_beams
    V = GPT_CONFIG["vocab_size"]

    # step 0: one hypothesis per batch row -> expand into K beams using the top-K first tokens
    logits = model(ids[:, -context_length:])[:, -1, :]  # (B, V)
    log_probs = torch.log_softmax(logits, dim=-1)  # (B, V)
    scores, first_tokens = torch.topk(log_probs, K, dim=-1)  # both (B, K)
    beams = ids.unsqueeze(1).expand(B, K, T)  # (B, K, T)
    beams = torch.cat([beams, first_tokens.unsqueeze(-1)], dim=-1)  # (B, K, T + 1)

    batch_idx = torch.arange(B, device=ids.device).unsqueeze(-1)  # (B, 1)
    for _ in range(max_new_tokens - 1):
        flat = beams.reshape(B * K, -1)  # (B * K, seq_len): every beam is one row
        logits = model(flat[:, -context_length:])[:, -1, :]  # (B * K, V)
        log_probs = torch.log_softmax(logits, dim=-1).reshape(B, K, V)  # (B, K, V)

        # score of every possible continuation of every beam
        total = scores.unsqueeze(-1) + log_probs  # (B, K, V)
        total = total.reshape(B, K * V)  # (B, K * V): all K * V candidates per batch row
        scores, flat_idx = torch.topk(total, K, dim=-1)  # both (B, K)

        beam_idx = flat_idx // V  # (B, K): which beam each winner extends
        token_idx = flat_idx % V  # (B, K): which token it appends
        beams = beams[batch_idx, beam_idx]  # (B, K, seq_len): reorder beams (batch_idx broadcasts)
        beams = torch.cat([beams, token_idx.unsqueeze(-1)], dim=-1)  # (B, K, seq_len + 1)

    return beams[:, 0]  # topk is sorted descending, so beam 0 is the best: (B, T + max_new_tokens)


STRATEGIES = ["greedy", "temperature", "top_k", "top_p", "min_p", "beam"]  # add new technique names here


@torch.no_grad()
def generate(
    model,
    ids,
    max_new_tokens,
    strategy="greedy",
    temperature=1.0,
    top_k=10,
    top_p=0.9,
    min_p=0.1,
    num_beams=4,
    context_length=None,
):
    """Autoregressively extend `ids` (batch, seq_len) by `max_new_tokens` tokens."""
    model.eval()
    context_length = context_length or GPT_CONFIG["context_length"]
    if strategy == "beam":
        if max_new_tokens == 0:
            return ids
        return beam_search(model, ids, max_new_tokens, num_beams, context_length)  # (batch, seq_len + max_new_tokens)
    for _ in range(max_new_tokens):
        # ids: (batch, seq_len), grows by 1 each step
        context = ids[:, -context_length:]  # (batch, min(seq_len, context_length))
        logits = model(context)  # (batch, ctx_len, vocab_size)
        logits = logits[:, -1, :]  # last position only: (batch, vocab_size)
        if strategy == "greedy":
            next_id = greedy(logits)  # (batch, 1)
        elif strategy == "temperature":
            next_id = temperature_sample(logits, temperature)  # (batch, 1)
        elif strategy == "top_k":
            next_id = top_k_sample(logits, top_k, temperature)  # (batch, 1)
        elif strategy == "top_p":
            next_id = top_p_sample(logits, top_p, temperature)  # (batch, 1)
        elif strategy == "min_p":
            next_id = min_p_sample(logits, min_p, temperature)  # (batch, 1)
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        ids = torch.cat([ids, next_id], dim=1)  # (batch, seq_len + 1)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--strategy", choices=STRATEGIES, default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0, help="used by the temperature, top_k, top_p and min_p strategies")
    parser.add_argument("--top_k", type=int, default=10, help="used by the top_k strategy")
    parser.add_argument("--top_p", type=float, default=0.9, help="used by the top_p strategy")
    parser.add_argument("--min_p", type=float, default=0.1, help="used by the min_p strategy")
    parser.add_argument("--num_beams", type=int, default=4, help="used by the beam strategy")
    parser.add_argument("--checkpoint", default=None, help="path to a state_dict saved with torch.save")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CharTokenizer()
    model = GPTModel(GPT_CONFIG).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        print("[warning] no checkpoint given: using random weights, output will be gibberish")

    ids = torch.tensor(tokenizer.encode(args.prompt), device=device)  # (seq_len,)
    ids = ids.unsqueeze(0)  # add batch dim: (1, seq_len)
    out = generate(
        model,
        ids,
        args.max_new_tokens,
        args.strategy,
        args.temperature,
        args.top_k,
        args.top_p,
        args.min_p,
        args.num_beams,
    )  # (1, prompt_len + max_new_tokens)
    out = out.squeeze(0)  # drop batch dim: (prompt_len + max_new_tokens,)
    sys.stdout.reconfigure(encoding="utf-8")  # the UNK char "�" can't be printed by the Windows console codec
    print(tokenizer.decode(out.tolist()))


if __name__ == "__main__":
    main()
