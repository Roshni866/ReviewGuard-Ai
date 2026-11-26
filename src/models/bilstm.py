"""Bidirectional LSTM text classifier (PyTorch)."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.features.text_features import PAD_ID, Vocabulary, pad_batch
from utils.helpers import get_logger, load_json, save_json, set_seed

log = get_logger()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return logits. Packing and masking keep padding out of the representation."""
        emb = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=ids.size(1))
        mask = (torch.arange(ids.size(1), device=ids.device)[None, :] < lengths.to(ids.device)[:, None]).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, torch.finfo(out.dtype).min).max(1).values
        return self.head(self.dropout(torch.cat([mean, mx], dim=1))).squeeze(-1)


def _batches(lengths: np.ndarray, batch_size: int, rng=None) -> list[np.ndarray]:
    """Length-bucketed batches (shuffled for training) to limit padding on CPU."""
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    order = rng.permutation(len(lengths))
    pool = batch_size * 50
    out = []
    for i in range(0, len(order), pool):
        chunk = order[i:i + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(out)
    return out


def _tensors(seqs, idx, device):
    ids, lengths = pad_batch([seqs[i] for i in idx])
    return torch.from_numpy(ids).to(device), torch.from_numpy(lengths)


@torch.no_grad()
def predict_logits(model, seqs: list[np.ndarray], batch_size=256, device=None) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = np.zeros(len(seqs), dtype=np.float64)
    if not seqs:
        return out
    for idx in _batches(np.array([len(s) for s in seqs]), batch_size):
        out[idx] = model(*_tensors(seqs, idx, device)).cpu().numpy()
    return out


def predict_proba(model, seqs, batch_size=256) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-predict_logits(model, seqs, batch_size)))


def train_bilstm(texts_fit, y_fit, texts_stop, y_stop, cfg, tag=""):
    """Train with class weighting and early stopping on weighted holdout loss.

    The vocabulary is built from ``texts_fit`` only. Returns (model, vocab, info).
    """
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    y_fit, y_stop = np.asarray(y_fit, np.float32), np.asarray(y_stop, np.float32)
    texts_fit = list(texts_fit)
    if cfg.max_train_rows and len(texts_fit) > cfg.max_train_rows:
        keep = rng.choice(len(texts_fit), cfg.max_train_rows, replace=False)
        texts_fit, y_fit = [texts_fit[i] for i in keep], y_fit[keep]
    vocab = Vocabulary.build(texts_fit, cfg.max_vocab, cfg.min_freq, cfg.max_len)
    fit, stop = vocab.encode(texts_fit), vocab.encode(texts_stop)
    lengths = np.array([len(s) for s in fit])
    device = get_device()
    model = BiLSTMClassifier(len(vocab), cfg.embed_dim, cfg.hidden_dim, cfg.dropout).to(device)
    pos_weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    targets = torch.from_numpy(y_fit).to(device)
    history, best, bad = [], None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        started, total = time.time(), 0.0
        for idx in _batches(lengths, cfg.batch_size, rng):
            opt.zero_grad()
            loss = loss_fn(model(*_tensors(fit, idx, device)), targets[torch.from_numpy(idx).to(device)])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(idx)
        logits = predict_logits(model, stop)
        with torch.no_grad():
            val_loss = float(loss_fn(torch.tensor(logits, dtype=torch.float32, device=device),
                                     torch.from_numpy(y_stop).to(device)))
        p = 1 / (1 + np.exp(-logits))
        history.append({"epoch": epoch, "train_loss": total / len(fit), "val_loss": val_loss,
                        "val_roc_auc": float(roc_auc_score(y_stop, p)),
                        "val_pr_auc": float(average_precision_score(y_stop, p)),
                        "val_macro_f1_at_0.5": float(f1_score(y_stop, p >= .5, average="macro")),
                        "seconds": round(time.time() - started, 1)})
        log.info("BiLSTM%s epoch %d train %.4f holdout %.4f auc %.4f (%.0fs)", tag, epoch,
                 history[-1]["train_loss"], val_loss, history[-1]["val_roc_auc"], history[-1]["seconds"])
        if best is None or val_loss < best[0] - 1e-4:
            best, bad = (val_loss, epoch, copy.deepcopy(model.state_dict())), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best[2])
    model.eval()
    info = {"vocab_size": len(vocab), "embed_dim": cfg.embed_dim, "hidden_dim": cfg.hidden_dim,
            "dropout": cfg.dropout, "max_len": cfg.max_len, "pos_weight": pos_weight, "seed": cfg.seed,
            "best_epoch": best[1], "fit_rows": len(fit), "stop_rows": len(stop),
            "device": str(device), "history": history}
    return model, vocab, info


def save_model(model, vocab: Vocabulary, info: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, directory / "model.pt")
    vocab.save(directory / "vocab.json")
    save_json(info, directory / "config.json")


def load_model(directory: Path, device=None):
    info = load_json(directory / "config.json")
    vocab = Vocabulary.load(directory / "vocab.json")
    model = BiLSTMClassifier(len(vocab), info["embed_dim"], info["hidden_dim"], info["dropout"])
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device or get_device()).eval(), vocab, info
