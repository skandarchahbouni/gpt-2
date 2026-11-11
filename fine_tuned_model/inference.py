import argparse

import torch

from classifier import GPTClassifier, ROOT
from data_prep import LABELS
from model import GPTModel
from tokenizer import CharTokenizer

CKPT = ROOT / "checkpoints" / "classifier_best.pt"


def load(path, device):
    ckpt = torch.load(path, map_location=device)
    tokenizer = CharTokenizer(special_tokens=ckpt["special_tokens"])
    clf = GPTClassifier(GPTModel(ckpt["cfg"]), len(ckpt["labels"]))
    clf.load_state_dict(ckpt["model"])
    return clf.to(device).eval(), tokenizer, ckpt["cfg"], ckpt["labels"]


@torch.no_grad()
def predict(clf, tokenizer, text, context_length, device):
    ids = torch.tensor([tokenizer.encode(text)[:context_length]], device=device)  # (1, T)
    mask = torch.ones_like(ids, dtype=torch.bool)
    return torch.softmax(clf(ids, mask), dim=-1)[0]  # (num_classes,)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="short text (max 32 chars; letters , . and spaces only)")
    ap.add_argument("--checkpoint", default=str(CKPT))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf, tok, cfg, labels = load(args.checkpoint, device)
    probs = predict(clf, tok, args.text, cfg["context_length"], device)
    print(f"{args.text!r} -> {labels[probs.argmax().item()]}")
    print({l: round(p, 3) for l, p in zip(labels, probs.tolist())})
