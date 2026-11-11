# Fine-tuned sentiment classifier

Pretrained GPT (from `base_model/`) + new 2-way head on the last real token. Run from this folder:

```
python generate_dataset.py                      # writes data/train.csv and data/val.csv (text,label)
python fine_tune.py --checkpoint ../checkpoints/best.pt --lr 3e-3 --epochs 60 --unfreeze_last_block
python inference.py --text "the movie was great."
```

- Backbone frozen; head trained. `--unfreeze_last_block` also trains the last transformer block + final norm.
- Head-only (130 params) is near chance on this tiny backbone; unfreezing the last block gets ~90% val accuracy.
- Texts: max 32 chars, letters / space / `,` / `.` only (anything else becomes UNK).
- Saves `../checkpoints/classifier_best.pt` (gitignored).
- Old checkpoints without the PAD token (e.g. `best.pt`, vocab 57) get their embedding extended automatically.
