import argparse

import torch
import torch.nn.functional as F

from classifier import DEFAULT_CHECKPOINT, ROOT, build_classifier
from data_prep import DATA_DIR, LABELS, get_dataloader

OUT_PATH = ROOT / "checkpoints" / "classifier_best.pt"


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            logits = model(ids, mask)  # (B, num_classes)
            loss = F.cross_entropy(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="pretrained checkpoint from base_model/pre_train.py")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--unfreeze_last_block", action="store_true", help="also train the last transformer block")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, cfg = build_classifier(args.checkpoint, len(LABELS), device, args.unfreeze_last_block)
    trainable, total = model.param_counts()
    print(f"device: {device} | trainable params {trainable} / {total}")

    seq_len = cfg["context_length"]
    loaders = {
        s: get_dataloader(DATA_DIR / f"{s}.csv", tokenizer, seq_len, args.batch_size, shuffle=(s == "train"))
        for s in ("train", "val")
    }
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    best_val = -1.0
    OUT_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], device)
        print(
            f"epoch {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
            f" | val loss {va_loss:.4f} acc {va_acc:.3f}"
        )
        if va_acc > best_val:
            best_val = va_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "special_tokens": tokenizer.special_tokens,
                    "labels": LABELS,
                    "val_acc": va_acc,
                },
                OUT_PATH,
            )

    print(f"best val acc {best_val:.3f} | saved {OUT_PATH}")


if __name__ == "__main__":
    main()
