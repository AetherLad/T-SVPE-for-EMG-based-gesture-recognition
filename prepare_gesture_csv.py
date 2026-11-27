"""Prepare the user's wide EMG CSV: time + seven gesture-specific signal columns.

CSV layout: first header row has One..Seven over the signal columns; second
header row identifies Channel 1; subsequent rows have time and seven signals.
Each contiguous 1665-point block is one 3.33-second segment. Each class must
contain 120 blocks, randomly assigned 80/20/20 using a reproducible seed.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

GESTURES = ["One", "Two", "Three", "Four", "Five", "Six", "Seven"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv_file", type=Path)
    p.add_argument("--out", type=Path, default=Path("emg_gestures.npz"))
    p.add_argument("--points-per-segment", type=int, default=1665)
    p.add_argument("--segments-per-class", type=int, default=120)
    p.add_argument("--train-per-class", type=int, default=80)
    p.add_argument("--test1-per-class", type=int, default=20)
    p.add_argument("--test2-per-class", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.points_per_segment < 4:
        p.error("--points-per-segment must be at least 4")
    if args.train_per_class + args.test1_per_class + args.test2_per_class != args.segments_per_class:
        p.error("train + test1 + test2 counts must equal segments-per-class")

    with args.csv_file.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        p.error("CSV must have two header rows followed by signal data")
    header = [cell.strip() for cell in rows[0]]
    # The first cell is the time column; the next seven headers name classes.
    found = [cell.casefold() for cell in header[1:8]]
    if found != [g.casefold() for g in GESTURES]:
        p.error(f"Expected gesture headers {GESTURES} in columns 2..8; found {header}")

    signal_rows = []
    for line_no, row in enumerate(rows[2:], start=3):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) < 8:
            raise ValueError(f"CSV line {line_no} has fewer than 8 columns")
        try:
            signal_rows.append([float(row[i]) for i in range(1, 8)])
        except ValueError as exc:
            raise ValueError(f"Non-numeric signal value at CSV line {line_no}") from exc
    signals = np.asarray(signal_rows, dtype=np.float32)
    expected_points = args.points_per_segment * args.segments_per_class
    if len(signals) != expected_points:
        raise ValueError(f"Expected {expected_points:,} signal rows ({args.segments_per_class} x "
                         f"{args.points_per_segment:,}), found {len(signals):,}")
    if not np.isfinite(signals).all():
        raise ValueError("Signal data contains NaN or infinite values")

    per_split_x = {"train": [], "test1": [], "test2": []}
    per_split_y = {"train": [], "test1": [], "test2": []}
    counts = {"train": args.train_per_class, "test1": args.test1_per_class, "test2": args.test2_per_class}
    rng = np.random.default_rng(args.seed)
    for class_idx in range(7):
        class_signal = signals[:, class_idx].reshape(args.segments_per_class, args.points_per_segment)
        segment_order = rng.permutation(args.segments_per_class)
        cursor = 0
        for split in ("train", "test1", "test2"):
            n = counts[split]
            selected = class_signal[segment_order[cursor:cursor + n]]
            cursor += n
            per_split_x[split].extend(selected[:, :, None])
            per_split_y[split].extend([class_idx] * n)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out,
        X_train=np.asarray(per_split_x["train"], dtype=np.float32), y_train=np.asarray(per_split_y["train"], dtype=np.int64),
        X_test1=np.asarray(per_split_x["test1"], dtype=np.float32), y_test1=np.asarray(per_split_y["test1"], dtype=np.int64),
        X_test2=np.asarray(per_split_x["test2"], dtype=np.float32), y_test2=np.asarray(per_split_y["test2"], dtype=np.int64),
        class_names=np.asarray(GESTURES))
    print(f"Saved {args.out}: train {len(per_split_y['train'])}, test1 {len(per_split_y['test1'])}, "
          f"test2 {len(per_split_y['test2'])}; each sample has {args.points_per_segment} points and 1 channel.")


if __name__ == "__main__":
    main()
