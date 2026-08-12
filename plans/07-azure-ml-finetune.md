# Phase 7 — Azure ML Studio fine-tune + PyTorch / TensorFlow labs

## What we will build

Fine-tune an embedding (or intent-routing) model on synthetic (question, code chunk) pairs from the indexed repo; deploy via **Azure ML**; swap into the embedding client.

## Learning goals

- PyTorch `Dataset` / `DataLoader` + HF Trainer or sentence-transformers training
- TensorFlow `tf.data` parity notebook (lab only)
- Azure ML Studio: job → register model → managed online endpoint

## Implementation plan

1. `scripts/generate_qa_pairs.py` — from chunks, draft questions (LLM or templates)
2. `notebooks/pytorch_finetune.ipynb` — train locally small
3. `notebooks/tf_data_lab.ipynb` — same data with `tf.data`
4. Azure ML job (SDK v2 or Studio UI) to fine-tune and deploy
5. `src/codebase_helper/embeddings/azure_ml.py` — HTTP client for endpoint
6. Config switch: `EMBEDDING_BACKEND=local|azure_ml`

## Done when

Re-index with Azure ML embeddings and show search quality change (manual side-by-side on 5 queries).
