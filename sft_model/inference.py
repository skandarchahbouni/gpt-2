import argparse
import sys

import torch

from data_prep import ROOT, format_chat  # also sets up sys.path for `base_model.xxx`
from base_model.model import GPTModel  # noqa: E402
from base_model.tokenizer import CharTokenizer  # noqa: E402


# --- decoding strategies: each maps next-token logits (batch, vocab) -> ids (batch, 1) ---
def greedy(logits):
    """Pick the token with the highest probability."""
    return torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)


def temperature_sample(logits, temperature=1.0):
    """Sample from softmax(logits / temperature)."""
    assert temperature > 0, "temperature must be > 0 (use greedy for the T -> 0 limit)"
    probs = torch.softmax(logits / temperature, dim=-1)  # (batch, vocab_size)
    return torch.multinomial(probs, num_samples=1)  # (batch, 1)


STRATEGIES = ["greedy", "temperature"]


@torch.no_grad()
def reply(model, tokenizer, user_message, strategy="greedy", temperature=1.0):
    """Feed "<user_message>{" and generate until the model writes "}" (end of answer)."""
    model.eval()
    device = model.tok_emb.weight.device
    context_length = model.pos_emb.num_embeddings
    end_id = tokenizer.stoi["}"]

    ids = tokenizer.encode(format_chat(user_message))[-context_length:]  # prompt "<msg>{"
    answer = []
    while len(ids) < context_length:  # no sliding window: the answer must fit in the context
        logits = model(torch.tensor([ids], device=device))[:, -1, :]  # (1, vocab_size)
        if strategy == "greedy":
            next_id = greedy(logits).item()
        else:
            next_id = temperature_sample(logits, temperature).item()
        if next_id == end_id:
            break
        ids.append(next_id)
        answer.append(next_id)
    return tokenizer.decode(answer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None, help="one user message; omit for an interactive chat")
    parser.add_argument("--strategy", choices=STRATEGIES, default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0, help="used by the temperature strategy")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "sft_epoch_100.pt"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    tokenizer = CharTokenizer(special_tokens=ckpt["special_tokens"])
    model = GPTModel(ckpt["cfg"]).to(device)  # cfg already has the resized vocab_size
    model.load_state_dict(ckpt["model"])

    sys.stdout.reconfigure(encoding="utf-8")  # the UNK char "�" can't be printed by the Windows console codec
    if args.prompt is not None:
        print(reply(model, tokenizer, args.prompt, args.strategy, args.temperature))
        return

    print("chat with the model (empty line to quit)")
    while True:
        message = input("you: ").strip()
        if not message:
            break
        print("bot:", reply(model, tokenizer, message, args.strategy, args.temperature))


if __name__ == "__main__":
    main()
