![Model architecture](diagrams/model-architecture.png)

## Post-training: SFT (Supervised Fine-Tuning)

After pre-training, the base model can only continue text. SFT turns it into a small **chat model**
by training it on `(user, assistant)` pairs. The code in [sft_model/](sft_model/) mirrors
[base_model/](base_model/) and only imports from it. The base model itself is not changed.

| file | role |
|---|---|
| [sft_model/data_prep.py](sft_model/data_prep.py) | chat template, dataset with masked labels |
| [sft_model/model.py](sft_model/model.py) | loads the pre-trained model, adds the chat tokens, resizes the vocab |
| [sft_model/sft_train.py](sft_model/sft_train.py) | fine-tuning loop |
| [sft_model/inference.py](sft_model/inference.py) | chat with the fine-tuned model |

### 1. Chat data and template
[data/sft.json](data/sft.json) holds short pairs like `{"user": "hi", "assistant": "hello, how are you."}`.
Each pair is turned into one sequence using 4 new special tokens:

```
<hi>{hello, how are you.}
```

| token | meaning |
|---|---|
| `<` / `>` | start / end of the user message |
| `{` / `}` | start / end of the assistant response |

The model's context length is 32, so a formatted pair must be at most 33 characters long.

### 2. Adding special tokens without breaking the old ones
The new tokens are appended **at the end** of the vocabulary (`58 -> 62`), so every old token keeps
its id and its learned embedding.

### 3. Resizing the embedding and the output head
Only two layers depend on the vocabulary size: the token embedding `(vocab, emb_dim)` and the
output head `Linear(emb_dim -> vocab)`. `resize_vocab` creates bigger layers, **copies the old rows**,
and starts the 4 new rows at the mean of the old ones. Everything else (attention, feed-forward, ...)
is loaded unchanged.

### 4. Masking the user message in the labels
The model should learn to **answer**, not to imitate the questions. The targets that belong to the
user part are therefore set to `-100`, which `F.cross_entropy(ignore_index=-100)` skips:

```
x: <hi>{hello, how are you.
y: ____hello, how are you.}      (_ = -100, not learned)
```

The loss covers only the assistant answer and the closing `}`, so the model also learns **when to stop**.

### 5. Training and inference
SFT starts from a pre-trained checkpoint (`checkpoints/epoch_005.pt`). At inference time the prompt is
`<message>{`, and the model generates until it outputs `}`:

```
python sft_model/sft_train.py
python sft_model/inference.py                        # interactive chat
python sft_model/inference.py --prompt "how are you"
```

```
you: hi             bot: hello, how are you.
you: thank you      bot: you are welcome.
you: what is grass  bot: grass is green.
```

With only 50 training pairs the model **memorizes** them: training loss goes down while validation
loss goes up. It answers the questions it has seen well, but new questions poorly. A bigger and more
varied dataset is needed to generalize.
