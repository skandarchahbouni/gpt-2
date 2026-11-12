![Model architecture](diagrams/model-architecture.png)

# GPT-2 from Scratch (Educational)

This repository builds a GPT-2 style language model step by step, with the goal of **explaining the concepts and the architecture**, not of producing a production-grade model. The code is deliberately simple and readable.

Each step of the journey lives in its own branch, so you can check out a branch (or diff two consecutive branches) to see exactly what was added at that stage.

## Branches

| Branch | What it covers |
|---|---|
| `01-Tokenizer` | A **character-level tokenizer**. This is a deliberate simplification to keep things easy to follow. In real LLMs, tokens are *subwords* (chunks of characters, e.g. BPE), not single characters. |
| `02-Preparing-Data` | Preparing the training data: a simple data-loading strategy (fixed-length sequences built from the text), chosen on purpose to keep the pipeline easy to understand. |
| `03-LLM-Skeleton` | The overall skeleton of the model: the main components and how they fit together, before implementing their internals. |
| `04-LLM-Implementation` | The full implementation of the architecture (embeddings, attention, transformer blocks, output head). |
| `05-Pre-Training` | The pre-training loop: next-token prediction on the training data, with validation. |
| `06-Inference` | Text generation from the pre-trained model. |
| `07-Changing-Data-Loading-Strategy` | Switch to a **more realistic data-loading strategy**. Sequences are no longer guaranteed to have the same length, so a **collate function** is needed to pad batches. |
| `08-Post-Training-SFT` | **Supervised fine-tuning (SFT)** on top of the pre-trained model: chat-style model and dataset. |
| `main` | Same as `08-Post-Training-SFT` (the latest, complete state). |

### Appendices

| Branch | What it covers |
|---|---|
| `appendix/07-Fine-Tunning-For-Classification` | Fine-tuning the model for a **classification** task (instead of text generation). |
| `appendix/07-Roberta` | An adaptation towards **RoBERTa**, highlighting what changes compared to this GPT-2 architecture. The branch's own README points to the commit(s) to look at: the diff makes the differences easy to visualize. |

## Repository layout (on `main`)

- `base_model/`: tokenizer, data preparation, model, pre-training and inference.
- `sft_model/`: data preparation, model, SFT training and inference for the chat/SFT stage.
- `data/`: training/validation text (`train.txt`, `val.txt`) and the SFT dataset (`sft.json`).
- `notebooks/`: notebooks that explain the code and some of the **tensor operations** used throughout the codebase (shapes, reshaping, attention maths, etc.).
- `diagrams/`: architecture diagram.

## Suggested way to read it

1. Go through the branches in order (`01` → `08`), looking at the diff between each one and the previous one.
2. Use the notebooks to get intuition about the tensor operations.
3. Check the appendix branches to see how the same building blocks are reused or changed for classification and for RoBERTa.

## Disclaimer

This code is for **educational purposes only**. It favors clarity over performance and realism (e.g. the character-level tokenizer and the small-scale training setup).
