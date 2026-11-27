"""Train a two-block 1D CNN for seven-class EMG gesture recognition.

Input is an NPZ archive with X_train/y_train, X_test1/y_test1, X_test2/y_test2.
Each X array has shape (samples, time_steps, channels); labels are 0..6 or
gesture names. Samples must already be cut into gesture trials and assigned to
their adhesion/session split. See README_gesture_cnn.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


GESTURES = ["Relax", "Thumb", "Index finger", "Middle finger", "Ring finger", "Little finger", "Clench fist"]


class GestureCNN(nn.Module):
    def __init__(self, channels: int, classes: int = 7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(16), nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Linear(32 * 16, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def encode_labels(values, names=None):
    values = np.asarray(values).reshape(-1)
    if names is None:
        names = GESTURES
    names = [str(n) for n in names]
    mapping = {name: i for i, name in enumerate(names)}
    out = []
    for value in values:
        if isinstance(value, (str, np.str_)):
            key = str(value).strip()
            if key not in mapping:
                raise ValueError(f"Unknown gesture label {key!r}; expected one of {names}")
            out.append(mapping[key])
        else:
            idx = int(value)
            if idx < 0 or idx >= len(names):
                raise ValueError(f"Numeric labels must be 0..{len(names)-1}; got {idx}")
            out.append(idx)
    return np.asarray(out, dtype=np.int64), names


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        required = ["X_train", "y_train", "X_test1", "y_test1", "X_test2", "y_test2"]
        missing = [k for k in required if k not in z]
        if missing:
            raise ValueError(f"NPZ is missing arrays: {', '.join(missing)}")
        data = {k: np.asarray(z[k]) for k in required}
        names = z["class_names"].astype(str).tolist() if "class_names" in z else GESTURES
    if len(names) != 7:
        raise ValueError("Exactly seven class_names are required")
    X_train = np.asarray(data["X_train"], dtype=np.float32)
    if X_train.ndim != 3 or X_train.shape[1] < 4:
        raise ValueError("X arrays must have shape (samples, time_steps>=4, channels)")
    channel_count = X_train.shape[2]
    result = {}
    for split in ("train", "test1", "test2"):
        X = np.asarray(data[f"X_{split}"], dtype=np.float32)
        y, _ = encode_labels(data[f"y_{split}"], names)
        if X.ndim != 3 or X.shape[1] != X_train.shape[1] or X.shape[2] != channel_count:
            raise ValueError(f"X_{split} must match training time_steps and channel count")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError(f"X_{split}/y_{split} have mismatched or empty samples")
        if not np.isfinite(X).all():
            raise ValueError(f"X_{split} contains NaN or infinite values")
        result[split] = (X, y)
    return result, names


def confusion(y_true, y_pred, classes):
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for a, b in zip(y_true, y_pred):
        matrix[int(a), int(b)] += 1
    return matrix


def evaluate(model, loader, device):
    model.eval()
    ys, preds, losses = [], [], []
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(loss_fn(logits, y).item())
            preds.extend(logits.argmax(1).cpu().numpy())
            ys.extend(y.cpu().numpy())
    return np.asarray(ys), np.asarray(preds), float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Prepared NPZ data archive")
    parser.add_argument("--out", type=Path, default=Path("gesture_cnn_output"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, names = load_npz(args.data)
    xtr, ytr = splits["train"]
    # Fit standardization on training data only to avoid test leakage.
    mean = xtr.mean(axis=(0, 1), keepdims=True)
    std = xtr.std(axis=(0, 1), keepdims=True)
    std[std < 1e-8] = 1.0

    def loader(X, y, shuffle=False):
        X = (X - mean) / std
        tensor = torch.from_numpy(np.transpose(X, (0, 2, 1)).copy())
        ds = TensorDataset(tensor, torch.from_numpy(y.copy()))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    # Use all 80 training segments per class. Test 1 is monitored each epoch;
    # test 2 is held until final evaluation.
    train_loader = loader(xtr, ytr, True)
    tests = {s: loader(*splits[s]) for s in ("test1", "test2")}
    model = GestureCNN(xtr.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = total_correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            total_correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        row = {"epoch": epoch, "train_loss": total_loss / total, "train_accuracy": total_correct / total}
        yt, yp, vl = evaluate(model, tests["test1"], device)
        row["test1_loss"] = vl
        row["test1_accuracy"] = float((yt == yp).mean())
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {row['train_loss']:.4f} | "
              f"test1 acc {row['test1_accuracy']:.4%}")

    torch.save({"model_state": model.state_dict(), "channels": xtr.shape[2], "class_names": names,
                "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}, args.out / "gesture_cnn.pt")
    (args.out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {}
    for split, ld in tests.items():
        yt, yp, loss = evaluate(model, ld, device)
        cm = confusion(yt, yp, len(names))
        np.savetxt(args.out / f"confusion_{split}.csv", cm, delimiter=",", fmt="%d",
                   header=",".join(names), comments="")
        report[split] = {"loss": loss, "accuracy": float((yt == yp).mean()),
                         "confusion_matrix": cm.tolist()}
    (args.out / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved model, epoch history and both confusion matrices to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
