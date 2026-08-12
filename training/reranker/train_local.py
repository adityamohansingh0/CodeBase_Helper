from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class RerankExample(Dataset):
    """(query, chunk, label) pairs for a tiny relevance classifier."""

    def __init__(self, path: str | Path) -> None:
        rows = []
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                rows.append(json.loads(line))
        self.rows = rows
        vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
        for row in rows:
            for tok in (row["query"] + " " + row["chunk"]).lower().split():
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.rows)

    def encode(self, text: str, max_len: int = 64) -> torch.Tensor:
        ids = [self.vocab.get(t, 1) for t in text.lower().split()[:max_len]]
        ids += [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        x = torch.cat([self.encode(row["query"]), self.encode(row["chunk"])])
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y


class TinyReranker(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.fc = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # mean pool
        mask = (x != 0).float().unsqueeze(-1)
        e = self.emb(x)
        pooled = (e * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled).squeeze(-1)


def train_reranker(
    data_path: str | Path,
    out_dir: str | Path = "artifacts/reranker",
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-3,
) -> Path:
    ds = RerankExample(data_path)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = TinyReranker(vocab_size=len(ds.vocab))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab": ds.vocab}, out / "model.pt")
    (out / "metrics.json").write_text(
        json.dumps({"examples": len(ds), "epochs": epochs, "vocab_size": len(ds.vocab)}),
        encoding="utf-8",
    )
    return out / "model.pt"


def score_pair(model_path: str | Path, query: str, chunk: str) -> float:
    blob = torch.load(model_path, map_location="cpu", weights_only=False)
    vocab = blob["vocab"]
    model = TinyReranker(vocab_size=len(vocab))
    model.load_state_dict(blob["model"])
    model.eval()

    def encode(text: str, max_len: int = 64) -> torch.Tensor:
        ids = [vocab.get(t, 1) for t in text.lower().split()[:max_len]]
        ids += [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    x = torch.cat([encode(query), encode(chunk)]).unsqueeze(0)
    with torch.no_grad():
        logit = model(x)
        return float(torch.sigmoid(logit).item())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="training/reranker/data/pairs.jsonl")
    parser.add_argument("--out", default="artifacts/reranker")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    saved = train_reranker(args.data, args.out, epochs=args.epochs)
    print(f"Saved {saved}")
