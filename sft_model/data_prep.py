import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent  # repo root
sys.path.insert(0, str(ROOT))  # so `base_model.xxx` can be imported (our own files share its names)
sys.path.append(str(ROOT / "base_model"))  # base_model files import each other as `tokenizer`, ...

from base_model.data_prep import IGNORE_INDEX, make_collate_fn  # noqa: E402
from base_model.tokenizer import CharTokenizer  # noqa: E402

# Chat special tokens, appended AFTER the base vocab so the old token ids don't move:
#   "<" start of user message      ">" end of user message
#   "{" start of assistant answer  "}" end of assistant answer
CHAT_TOKENS = "<>{}"


def format_chat(user, assistant=None):
    """"<user>{assistant}". Without an assistant answer, returns the prompt "<user>{"
    that the model has to complete (used at inference time)."""
    prompt = "<" + user + ">{"
    if assistant is None:
        return prompt
    return prompt + assistant + "}"


class SFTDataset(Dataset):
    """One item per (user, assistant) pair: (x, y) where y is x shifted by one token.
    Targets that belong to the user part are set to IGNORE_INDEX (-100), so the loss only
    teaches the model to write the assistant answer (and to stop with "}")."""

    def __init__(self, pairs, tokenizer, seq_len):
        self.items = []
        skipped = 0
        for pair in pairs:
            ids = tokenizer.encode(format_chat(pair["user"], pair["assistant"]))
            if len(ids) > seq_len + 1:  # doesn't fit in the context window
                skipped += 1
                continue
            t = torch.tensor(ids, dtype=torch.long)
            x, y = t[:-1], t[1:].clone()

            # y[i] is the token that comes after x[i]. The prompt "<user>{" has p tokens,
            # so y[0 .. p-2] are still prompt tokens -> masked. y[p-1] is the first
            # assistant token: from there on, everything (including "}") is learned.
            p = len(tokenizer.encode(format_chat(pair["user"])))
            y[: p - 1] = IGNORE_INDEX
            self.items.append((x, y))
        if skipped:
            print(f"[sft data] skipped {skipped} pairs longer than {seq_len + 1} tokens")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def get_dataloaders(json_path, tokenizer, seq_len=32, batch_size=8, val_frac=0.1):
    """Train / val loaders. The last `val_frac` of the pairs is used for validation."""
    with open(json_path, encoding="utf-8") as f:
        pairs = json.load(f)
    n_val = max(1, int(len(pairs) * val_frac))
    collate = make_collate_fn(tokenizer.pad_id)  # pads x with PAD, y with IGNORE_INDEX
    train = SFTDataset(pairs[:-n_val], tokenizer, seq_len)
    val = SFTDataset(pairs[-n_val:], tokenizer, seq_len)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate),
        DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate),
    )


if __name__ == "__main__":
    tok = CharTokenizer(special_tokens=CHAT_TOKENS)
    train_loader, val_loader = get_dataloaders(ROOT / "data" / "sft.json", tok)
    print(f"train pairs: {len(train_loader.dataset)} | val pairs: {len(val_loader.dataset)}")

    # Show what is learned: "_" = masked target (-100), the model is not trained on it
    x, y = train_loader.dataset[0]
    print("x:", tok.decode(x.tolist()))
    print("y:", "".join("_" if t == IGNORE_INDEX else tok.decode([t]) for t in y.tolist()))
