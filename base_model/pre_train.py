from pathlib import Path

import torch
import torch.nn.functional as F

from data_prep import IGNORE_INDEX, get_dataloader
from model import GPT_CONFIG, GPTModel
from tokenizer import CharTokenizer

# Override whatever you need from the default model config
cfg = {
    **GPT_CONFIG,
    # "vocab_size": tokenizer.vocab_size,  # set below, from the tokenizer actually used
    # "emb_dim": 128,
    # "n_layers": 4,
}

ROOT = Path(__file__).resolve().parent.parent  # repo root (data/ and checkpoints/ live here)

TRAIN_CFG = {
    "train_path": str(ROOT / "data" / "train.txt"),
    "val_path": str(ROOT / "data" / "val.txt"),
    "special_tokens": "",  # extra single-char tokens beyond the built-in PAD ("#"), e.g. "@"
    "batch_size": 16,
    "epochs": 5,
    "lr": 3e-4,
    "weight_decay": 0.01,
    "log_every": 100,  # steps
    "save_every": 2,  # epochs
    "checkpoint_dir": str(ROOT / "checkpoints"),  # already in .gitignore
}


def run_epoch(model, loader, device, optimizer=None, log_every=0):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(training):
        for step, (x, y, pad_mask) in enumerate(loader, 1):
            x, y, pad_mask = x.to(device), y.to(device), pad_mask.to(device)  # (batch, seq_len)
            logits = model(x, pad_mask)  # (batch, seq_len, vocab_size)
            # padded targets are IGNORE_INDEX: skipped by the loss (mean over real tokens only)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if log_every and step % log_every == 0:
                    print(f"  step {step}/{len(loader)} | loss {loss.item():.4f}")

            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    tokenizer = CharTokenizer(special_tokens=TRAIN_CFG["special_tokens"])
    cfg["vocab_size"] = tokenizer.vocab_size  # keep the model in sync with the tokenizer

    loader_args = dict(
        tokenizer=tokenizer,
        seq_len=cfg["context_length"],
        batch_size=TRAIN_CFG["batch_size"],
    )
    train_loader = get_dataloader(TRAIN_CFG["train_path"], shuffle=True, **loader_args)
    val_loader = get_dataloader(TRAIN_CFG["val_path"], shuffle=False, **loader_args)
    print(f"train phrases: {len(train_loader.dataset)} | val phrases: {len(val_loader.dataset)}")

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])

    ckpt_dir = Path(TRAIN_CFG["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer, TRAIN_CFG["log_every"])
        val_loss = run_epoch(model, val_loader, device)
        print(f"epoch {epoch}/{TRAIN_CFG['epochs']} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        # Save every `save_every` epochs, and always after the last one
        if epoch % TRAIN_CFG["save_every"] == 0 or epoch == TRAIN_CFG["epochs"]:
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "cfg": cfg,
                "special_tokens": TRAIN_CFG["special_tokens"],
            }
            path = ckpt_dir / f"epoch_{epoch:03d}.pt"
            torch.save(checkpoint, path)
            print("  saved to", path)


if __name__ == "__main__":
    main()
