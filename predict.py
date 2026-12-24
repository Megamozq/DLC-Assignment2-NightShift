#!/usr/bin/env python3
"""Score URLs or HDFS event sequences with the saved detectors.

    python predict.py input.csv [-o output.csv] [--model deep|baseline]

The CSV needs a column `url` (phishing detector) or `events` (log detector, e.g. "E5 E22 E11").
All input columns are kept; `score` (0..1) and `alert` (0/1) are added.
"""
import argparse, json, re, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):            # must match notebook 02
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.amax(dim=2))).squeeze(1)


class LogGRU(nn.Module):             # must match notebook 04
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, lengths):
        x = x[:, :int(lengths.max())]
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.fc(h[-1]).squeeze(1)


def encode(items, vocab, max_len):
    """Map characters/events to indices (0 = padding, 1 = unknown)."""
    X = np.zeros((len(items), max_len), dtype=np.int64)
    n = np.ones(len(items), dtype=np.int64)
    for i, seq in enumerate(items):
        ids = [vocab.get(t, 1) for t in seq[:max_len]]
        if ids:
            X[i, :len(ids)] = ids
            n[i] = len(ids)
        else:
            X[i, 0] = 1              # an empty input is one unknown token
    return torch.from_numpy(X), torch.from_numpy(n)


def score_urls(urls, kind):
    if kind == "baseline":
        b = joblib.load(MODELS / "url_baseline.joblib")
        return b["model"].predict_proba(b["vectorizer"].transform(urls))[:, 1]
    ck = torch.load(MODELS / "url_cnn.pt", weights_only=True)
    model = CharCNN(len(ck["vocab"]) + 2)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, _ = encode(urls, ck["vocab"], ck["max_len"])
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(X[i:i + 1024])) for i in range(0, len(X), 1024)]).numpy()


def score_events(seqs, kind):
    if kind == "baseline":
        b = joblib.load(MODELS / "hdfs_baseline.joblib")
        X = np.zeros((len(seqs), len(b["vocab"]) + 2), dtype=np.float32)
        for i, s in enumerate(seqs):
            for e in s:
                X[i, b["vocab"].get(e, 1)] += 1
        return b["model"].predict_proba(X)[:, 1]
    ck = torch.load(MODELS / "hdfs_rnn.pt", weights_only=True)
    model = LogGRU(len(ck["vocab"]) + 2)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, n = encode(seqs, ck["vocab"], ck["max_len"])
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(X[i:i + 1024], n[i:i + 1024]))
                          for i in range(0, len(X), 1024)]).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--model", choices=["deep", "baseline"], default="deep")
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    thresholds = json.loads((MODELS / "thresholds.json").read_text())
    if df.empty:
        sys.exit("The input CSV has no rows.")
    if "url" in df.columns:
        scores = score_urls(df["url"].tolist(), args.model)
        key = "url_cnn" if args.model == "deep" else "url_baseline"
    elif "events" in df.columns:
        scores = score_events([re.findall(r"E\d+", s) for s in df["events"]], args.model)
        key = "hdfs_rnn" if args.model == "deep" else "hdfs_baseline"
    else:
        sys.exit("The CSV must contain a column named 'url' or 'events'.")

    df["score"] = np.round(scores.astype(float), 6)
    df["alert"] = (scores >= thresholds[key]).astype(int)
    out = args.output or str(Path(args.input).with_suffix("")) + "_scored.csv"
    df.to_csv(out, index=False)
    print(f"model={key}  threshold={thresholds[key]:.4f}  rows={len(df)}  alerts={int(df['alert'].sum())}  -> {out}")


if __name__ == "__main__":
    main()
