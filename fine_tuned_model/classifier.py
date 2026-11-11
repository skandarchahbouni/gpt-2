import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "base_model"))  # reuse tokenizer/model; appended so local data_prep/inference win

from model import GPTModel  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "epoch_005.pt"


class GPTClassifier(nn.Module):
    """Pretrained GPT backbone + new classification head.
    The backbone returns hidden states (its LM head is replaced by Identity); we take
    the hidden state of the LAST REAL token of each sequence (the only position that
    has seen the whole text under the causal mask) and feed it to a Linear head."""

    def __init__(self, backbone, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.backbone.out_head = nn.Identity()  # forward now returns (B, T, emb_dim)
        emb_dim = backbone.final_norm.scale.shape[0]
        self.head = nn.Linear(emb_dim, num_classes)

    def forward(self, ids, pad_mask):
        # ids, pad_mask: (B, T), right-padded
        hidden = self.backbone(ids, pad_mask)  # (B, T, emb_dim)
        last_idx = pad_mask.sum(dim=1) - 1  # (B,) index of the last real token
        last = hidden[torch.arange(ids.size(0), device=ids.device), last_idx]  # (B, emb_dim)
        return self.head(last)  # (B, num_classes)

    def freeze_backbone(self, unfreeze_last_block=False):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_block:
            for p in self.backbone.blocks[-1].parameters():
                p.requires_grad = True
            for p in self.backbone.final_norm.parameters():
                p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        # keep a fully frozen backbone deterministic (no dropout)
        if mode and not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total


def load_pretrained_backbone(checkpoint_path, device="cpu"):
    """Rebuild the pretrained GPTModel (and its tokenizer) from a pre_train.py checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    tokenizer = CharTokenizer(special_tokens=ckpt["special_tokens"])
    tokenizer.special_tokens = ckpt["special_tokens"]
    cfg = dict(ckpt["cfg"])
    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model"])
    return model, tokenizer, cfg


def build_classifier(checkpoint_path=DEFAULT_CHECKPOINT, num_classes=2, device="cpu", unfreeze_last_block=False):
    backbone, tokenizer, cfg = load_pretrained_backbone(checkpoint_path, device)
    clf = GPTClassifier(backbone, num_classes)
    clf.freeze_backbone(unfreeze_last_block)
    return clf.to(device), tokenizer, cfg


if __name__ == "__main__":
    clf, tok, cfg = build_classifier()
    trainable, total = clf.param_counts()
    print(f"trainable {trainable} / total {total}")
    ids = torch.randint(0, tok.vocab_size, (2, 8))
    mask = torch.tensor([[True] * 8, [True] * 5 + [False] * 3])
    print(clf(ids, mask).shape)  # (2, 2)
