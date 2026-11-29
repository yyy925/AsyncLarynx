"""Patient-level split-file helpers."""

from __future__ import annotations

import random
from pathlib import Path


def parse_split_line(line: str) -> tuple[str, int]:
    relative_path, label = line.rstrip().rsplit(maxsplit=1)
    return relative_path, int(label)


def stratified_split(lines, labels, val_ratio: float, seed: int):
    rng = random.Random(seed)
    by_label = {}
    for line, label in zip(lines, labels):
        by_label.setdefault(label, []).append(line)

    train_lines = []
    val_lines = []
    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        if len(group) <= 1:
            val_count = 0
        else:
            val_count = max(1, int(round(len(group) * val_ratio)))
            val_count = min(val_count, len(group) - 1)
        val_lines.extend(group[:val_count])
        train_lines.extend(group[val_count:])

    rng.shuffle(train_lines)
    rng.shuffle(val_lines)
    return train_lines, val_lines


def prepare_split_files(split_file, output_dir, val_ratio=0.2, seed=42):
    split_file = Path(split_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    labels = [parse_split_line(line)[1] for line in lines]
    train_lines, val_lines = stratified_split(lines, labels, val_ratio, seed)
    train_path = output_dir / "train_internal.txt"
    val_path = output_dir / "val_internal.txt"
    train_path.write_text("\n".join(train_lines), encoding="utf-8")
    val_path.write_text("\n".join(val_lines), encoding="utf-8")
    train_labels = [parse_split_line(line)[1] for line in train_lines]
    print(f"Split ready: train={len(train_lines)}, val={len(val_lines)}")
    return str(train_path), str(val_path), train_labels



