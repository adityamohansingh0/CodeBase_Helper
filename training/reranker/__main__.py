#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from training.reranker.train_local import train_reranker


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="training/reranker/data/pairs.jsonl")
    p.add_argument("--out", default="artifacts/reranker")
    p.add_argument("--epochs", type=int, default=8)
    args = p.parse_args()
    path = train_reranker(args.data, args.out, epochs=args.epochs)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
