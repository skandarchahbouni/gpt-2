import argparse
import sys

import torch

from model import ROBERTA_CONFIG, RobertaModel
from tokenizer import CharTokenizer


@torch.no_grad()
def fill_mask(model, ids, mask_id, top_k=1, temperature=None):
    """Predict the tokens hidden behind `mask_id` in `ids` (batch, seq_len), in one forward pass.
    Returns (filled_ids, top_ids): filled_ids is `ids` with every MASK replaced by its best
    prediction (argmax, or a sample if `temperature` is given); top_ids (n_masks, top_k) lists
    the top_k candidates for each mask position, in order of appearance."""
    model.eval()
    logits = model(ids)  # (batch, seq_len, vocab_size); no pad_mask: batch of equal-length prompts
    pos = ids == mask_id  # (batch, seq_len)
    mask_logits = logits[pos]  # (n_masks, vocab_size)
    top_ids = mask_logits.topk(top_k, dim=-1).indices  # (n_masks, top_k)
    if temperature is None:
        pred = mask_logits.argmax(dim=-1)  # (n_masks,)
    else:
        assert temperature > 0, "temperature must be > 0"
        pred = torch.multinomial(torch.softmax(mask_logits / temperature, dim=-1), 1).squeeze(-1)
    filled = ids.clone()
    filled[pos] = pred
    return filled, top_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="The ?orld is big.", help='text with "?" for each token to predict')
    parser.add_argument("--top_k", type=int, default=3, help="candidates to show per masked position")
    parser.add_argument("--temperature", type=float, default=None, help="sample instead of argmax")
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint saved by pre_train.py")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CharTokenizer()
    if args.checkpoint:
        # checkpoints from pre_train.py are dicts: weights under "model", plus the cfg used in training
        ckpt = torch.load(args.checkpoint, map_location=device)
        model = RobertaModel(ckpt["cfg"]).to(device)
        model.load_state_dict(ckpt["model"])
    else:
        print("[warning] no checkpoint given: using random weights, output will be gibberish")
        model = RobertaModel(ROBERTA_CONFIG).to(device)

    # the model was trained on <phrase>: add BOS/EOS unless the prompt already has them
    text = args.prompt
    if not text.startswith(tokenizer.BOS):
        text = tokenizer.BOS + text
    if not text.endswith(tokenizer.EOS):
        text += tokenizer.EOS
    ids = torch.tensor(tokenizer.encode(text), device=device).unsqueeze(0)  # (1, seq_len)
    context_length = model.pos_emb.num_embeddings
    if ids.shape[1] > context_length:
        raise SystemExit(f"prompt too long: {ids.shape[1]} tokens (incl. BOS/EOS), max {context_length}")
    if not (ids == tokenizer.mask_id).any():
        raise SystemExit(f'prompt has no "{tokenizer.MASK}" to fill')

    filled, top_ids = fill_mask(model, ids, tokenizer.mask_id, args.top_k, args.temperature)
    sys.stdout.reconfigure(encoding="utf-8")  # the UNK char "�" can't be printed by the Windows console codec
    print("input :", tokenizer.decode(ids[0].tolist()))
    print("output:", tokenizer.decode(filled[0].tolist()))
    for n, cand in enumerate(top_ids.tolist(), 1):
        print(f"  mask {n}: " + ", ".join(repr(tokenizer.decode([c])) for c in cand))


if __name__ == "__main__":
    main()
