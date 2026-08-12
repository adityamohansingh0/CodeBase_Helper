# Reranker training (Phase 5)

## PyTorch path (implemented)

- `Dataset` / `DataLoader`: `training/reranker/train_local.py` → `RerankExample`
- Model: tiny embedding + mean-pool classifier (`TinyReranker`)
- Local train: `python training/reranker/train_local.py`
- Azure ML: `python training/reranker/azure_ml_submit.py` writes job spec and submits when workspace env vars are set

## TensorFlow note (learning parity only — not production)

Same idea with `tf.data`:

```python
import tensorflow as tf

ds = tf.data.Dataset.from_tensor_slices((queries, chunks, labels))
ds = ds.shuffle(32).batch(8).prefetch(tf.data.AUTOTUNE)
```

Do not maintain a second TF training path for this project.
