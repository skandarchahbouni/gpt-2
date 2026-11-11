![Model architecture](diagrams/model-architecture.png)

## Training logs

```
device: cpu
train windows: 4414 | val windows: 469
  step 100/276 | loss 2.8502
  step 200/276 | loss 2.6332
epoch 1/5 | train loss 2.8779 | val loss 2.4771
  step 100/276 | loss 2.5701
  step 200/276 | loss 2.4060
epoch 2/5 | train loss 2.4506 | val loss 2.3800
  saved to checkpoints\epoch_002.pt
  step 100/276 | loss 2.3786
  step 200/276 | loss 2.1475
epoch 3/5 | train loss 2.3339 | val loss 2.2889
  step 100/276 | loss 2.2834
  step 200/276 | loss 2.2005
epoch 4/5 | train loss 2.2421 | val loss 2.2079
  saved to checkpoints\epoch_004.pt
  step 100/276 | loss 2.1014
  step 200/276 | loss 2.0437
epoch 5/5 | train loss 2.1609 | val loss 2.1508
  saved to checkpoints\epoch_005.pt
```

## Changes: phrase-based data loading

> **Where to see these changes on GitHub**
> - Branch: `07-Changing-Data-Loading-Strategy`
> - Commit: `8ffe813` — "Refactor data loading strategy to use phrase-based dataset and update model handling for padding"

### Goal
Replace the sliding-window loader (one long text cut into fixed windows) with **phrase-based loading**:
split the text into phrases, tokenize each one, and pad each batch to its longest sequence.

### Design decisions
- **Splitting:** on `,`, `.` and `\n`. The delimiters stay at the end of each phrase, so the model can learn where phrases end. A run of delimiters (e.g. `.\n`) stays in one phrase.
- **Padding:** `#` is the pad token. There is no end token. Padding is always at the **end** of the sequence.
- **Truncation:** phrases longer than `context_length + 1` tokens are cut after tokenization.
- **Dropped phrases:** phrases with fewer than 2 tokens have no (x, y) pair and are dropped.
- **Mask:** a `pad_mask` (True = real token) is passed through the model.

### Files changed

#### `tokenizer.py`
- Added `PAD = "#"`, always part of the vocab, and a `pad_id` property.
- Vocab size goes from 57 to 58, so **old checkpoints are incompatible**.
- Why: the pad id must come from one place instead of being hardcoded.

#### `data_prep.py` (rewritten)
- `TextDataset` (sliding windows) is replaced by `PhraseDataset`: one item per phrase, truncated to `seq_len + 1` tokens.
- New `split_phrases` (regex) and `make_collate_fn`. The collate function right-pads `x` with `pad_id` and `y` with `-100`, and returns `(x, y, pad_mask)`.
- `stride` is removed, since there are no windows anymore.
- Why: batches now hold variable-length phrases, so padding has to happen per batch.

#### `model.py`
- `pad_mask` is passed through `GPTModel` -> decoder blocks -> `MultiHeadAttention`. Attention masks out padded keys in addition to the causal mask.
- `blocks` changed from `nn.Sequential` to `nn.ModuleList`, since `Sequential` can't pass the extra argument.
- Removed duplicated lines (positional embedding in `forward`, model setup in `__main__`).
- Why: padded tokens should not be attended to.
- Note: with right-padding the causal mask already hides pads from real tokens, so the loss is unchanged by the mask. It becomes essential with left-padding.

#### `pre_train.py`
- The loss uses `ignore_index=-100`, so padded targets don't count (mean over real tokens only).
- The mask is passed to the model; the batch now unpacks as `(x, y, pad_mask)`.
- Removed `stride`; the printout says "phrases" instead of "windows".
- Why: the model must not be trained to predict padding.

#### `inference.py`
- The model is built from `ckpt["cfg"]` and the tokenizer from `ckpt["special_tokens"]`, so vocab size and tokens match training.
- `generate` gets the model's own context length.
- Added a TODO comment: with batch > 1 and prompts of different lengths, a `pad_mask` is needed, and the last-token read (`logits[:, -1, :]`) needs left-padding or per-row indexing.
