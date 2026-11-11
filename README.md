

## Changes: GPT (causal LM) -> RoBERTa-style masked LM

The model is now a bidirectional encoder trained with masked language modelling, instead of a causal next-token predictor.

These changes can be clearly visualized in the branch `appendix/07-Roberta`, commit "Refactor codebase to implement RoBERTa model architecture."

**Special tokens** (all single characters, none appear in the data): PAD `#`, BOS `<`, EOS `>`, MASK `?`. The vocab goes from 58 to 61.

| File | Change |
|---|---|
| `tokenizer.py` | Added BOS / EOS / MASK next to PAD, with `bos_id`, `eos_id` and `mask_id` properties. The `special_tokens` constructor argument is removed. |
| `data_prep.py` | Each phrase is wrapped as `<phrase>` (truncated to `seq_len - 2`). The next-token shift is removed. New `MLMCollator` pads each batch and applies dynamic masking: ~15% of real tokens (never BOS / EOS / PAD) are selected; 80% become `?`, 10% a random character, 10% stay unchanged. Labels are `-100` except at selected positions. A seeded generator plus `reset()` makes validation masks reproducible. |
| `model.py` | Causal mask removed (bidirectional attention); padding mask kept. Renamed `GPTModel` -> `RobertaModel`, `GPT_CONFIG` -> `ROBERTA_CONFIG`, `TransformerDecoderBlock` -> `TransformerEncoderBlock`. `out_head` serves as the MLM head. |
| `pre_train.py` | New `mlm_prob` and `val_seed` settings; validation collator is reset every epoch so val loss is comparable. `special_tokens` removed from config and checkpoint. |
| `inference.py` | Autoregressive `generate` / greedy / temperature replaced by `fill_mask` (one forward pass). BOS / EOS are added to the prompt automatically; it prints the filled text and the top-k candidates per `?`. |

Usage:

```
python pre_train.py
python inference.py --prompt "The ?orld is big." --checkpoint checkpoints/epoch_005.pt
```

**Caveats**
- Checkpoints from the GPT version no longer load (vocab size changed).
- Short phrases can end up with no selected token; if a whole batch has none, the loss is NaN (see the warning in `MLMCollator`).