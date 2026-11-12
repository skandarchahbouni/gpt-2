from pathlib import Path

import torch
import torch.nn.functional as F

from data_prep import IGNORE_INDEX, ROOT, get_dataloaders
from model import load_base_for_sft

TRAIN_CFG = {
    "base_checkpoint": str(ROOT / "checkpoints" / "epoch_005.pt"),  # saved by base_model/pre_train.py
    "data_path": str(ROOT / "data" / "sft.json"),
    "batch_size": 8,
    "epochs": 100,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "save_every": 25,  # epochs
    "checkpoint_dir": str(ROOT / "checkpoints"),
}


def run_epoch(model, loader, device, optimizer=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates.
    Same loop as pre-training: the masking is already in the targets (-100)."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y, pad_mask in loader:
            x, y, pad_mask = x.to(device), y.to(device), pad_mask.to(device)  # (batch, seq_len)
            logits = model(x, pad_mask)  # (batch, seq_len, vocab_size)
            # user-part and padded targets are IGNORE_INDEX: loss = mean over assistant tokens only
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # Pre-trained base model + chat tokens + resized embedding / output head
    model, tokenizer, cfg, special_tokens = load_base_for_sft(TRAIN_CFG["base_checkpoint"], device)

    # Data: "<user>{assistant}" with the user part masked (-100) in the targets
    train_loader, val_loader = get_dataloaders(
        TRAIN_CFG["data_path"], tokenizer, seq_len=cfg["context_length"], batch_size=TRAIN_CFG["batch_size"]
    )
    print(f"train pairs: {len(train_loader.dataset)} | val pairs: {len(val_loader.dataset)}")

    # Fine-tune all weights
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    ckpt_dir = Path(TRAIN_CFG["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        print(f"epoch {epoch}/{TRAIN_CFG['epochs']} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        if epoch % TRAIN_CFG["save_every"] == 0 or epoch == TRAIN_CFG["epochs"]:
            # same layout as base checkpoints -> base_model/inference.py can load it too
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "cfg": cfg,
                "special_tokens": special_tokens,
            }
            path = ckpt_dir / f"sft_epoch_{epoch:03d}.pt"
            torch.save(checkpoint, path)
            print("  saved to", path)


if __name__ == "__main__":
    main()
