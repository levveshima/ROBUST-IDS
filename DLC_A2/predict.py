"""Score new URLs or HDFS event sequences with the saved detectors.

    python predict.py input.csv output.csv

The input CSV must have a column `url` or a column `events` ("E5 E22 E5 ..." or "[E5,E22,E5]").
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1, validation threshold).
URLs are handled as plain strings; nothing is opened or resolved.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"
UNK = 1  # 0 = padding, 1 = unknown


class CharCNN(nn.Module):                        # same class as in part1_phishing.ipynb
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):
        h = self.emb(x).transpose(1, 2)
        h = torch.relu(self.conv(h))
        h = h.max(dim=2).values
        return self.fc(self.drop(h)).squeeze(1)


class LogRNN(nn.Module):                         # same class as in part2_logs.ipynb
    def __init__(self, n_events, emb=16, hidden=64, cell="lstm"):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=0)
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell](emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h
        return self.fc(h[-1]).squeeze(1)


def encode(items, stoi, L):
    """List of strings (characters) or lists (events) -> padded index matrix and true lengths."""
    X = np.zeros((len(items), L), dtype=np.int64)
    n = np.zeros(len(items), dtype=np.int64)
    for i, item in enumerate(items):
        ids = [stoi.get(t, UNK) for t in item[:L]] or [UNK]
        X[i, :len(ids)] = ids
        n[i] = len(ids)
    return torch.from_numpy(X), torch.from_numpy(n)


@torch.no_grad()
def score_urls(urls, batch=2048):
    ck = torch.load(MODELS / "cnn_url.pt", weights_only=True)
    model = CharCNN(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, _ = encode([str(u).strip() for u in urls], ck["stoi"], ck["L"])
    logits = torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)])
    return torch.sigmoid(logits.double()).numpy(), ck["threshold"]


@torch.no_grad()
def score_events(events, batch=2048):
    ck = torch.load(MODELS / "rnn_logs.pt", weights_only=True)
    model = LogRNN(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    X, n = encode([re.findall(r"E\d+", str(e)) for e in events], ck["stoi"], ck["L"])
    logits = torch.cat([model(X[i:i + batch], n[i:i + batch]) for i in range(0, len(X), batch)])
    return torch.sigmoid(logits.double()).numpy(), ck["threshold"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    args = ap.parse_args()

    df = pd.read_csv(args.input, keep_default_na=False)
    if df.empty:
        raise SystemExit("the input file has no rows")
    if "url" in df.columns:
        kind, (score, threshold) = "url", score_urls(df["url"])
    elif "events" in df.columns:
        kind, (score, threshold) = "events", score_events(df["events"])
    else:
        raise SystemExit("the input CSV needs a column 'url' or a column 'events'")

    df["score"] = score.round(6)
    df["alert"] = (score >= threshold).astype(int)
    df.to_csv(args.output, index=False)
    print(f"{kind}: {len(df)} rows, {df['alert'].sum()} alerts, threshold {threshold:.4f} -> {args.output}")


if __name__ == "__main__":
    main()
