"""Patient-token datasets, collation, metrics, and synthetic smoke-test data."""

from __future__ import annotations

import csv
import os
import random
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, WeightedRandomSampler


CLASS_NAMES = ["high-risk", "low-risk", "no-lesion"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_or_load_token_cache(*args, **kwargs):
    raise RuntimeError(
        "Use paired_av.data.cache_builder to construct token caches from the paired data."
    )


class SemanticTokenDataset(Dataset):
    def __init__(self, records, paired_only=False):
        self.records = [
            record
            for record in records
            if not paired_only or float(torch.as_tensor(record["has_audio"]).item()) > 0.5
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def collate_token_records(records):
    result = {
        "video_tokens": pad_sequence(
            [record["video_tokens"].float() for record in records], batch_first=True
        ),
        "video_valid": pad_sequence(
            [record["video_valid"].bool() for record in records],
            batch_first=True,
            padding_value=False,
        ),
        "audio_tokens": pad_sequence(
            [record["audio_tokens"].float() for record in records], batch_first=True
        ),
        "audio_valid": pad_sequence(
            [record["audio_valid"].bool() for record in records],
            batch_first=True,
            padding_value=False,
        ),
    }
    tensor_keys = (
        "video_base_logits",
        "audio_base_logits",
        "audio_quality",
        "has_video",
        "has_audio",
        "label",
        "num_video_windows",
    )
    for key in tensor_keys:
        result[key] = torch.stack([torch.as_tensor(record[key]) for record in records])
    result["label"] = result["label"].long().view(-1)
    for key in ("audio_quality", "has_video", "has_audio"):
        result[key] = result[key].float().view(-1)
    for key in ("patient", "video_path", "audio_path"):
        result[key] = [record[key] for record in records]
    return result


def move_token_batch(batch, device):
    moved = dict(batch)
    tensor_keys = (
        "video_tokens",
        "video_valid",
        "audio_tokens",
        "audio_valid",
        "video_base_logits",
        "audio_base_logits",
        "audio_quality",
        "has_video",
        "has_audio",
        "label",
        "num_video_windows",
    )
    for key in tensor_keys:
        moved[key] = batch[key].to(device, non_blocking=True)
    return moved


def balanced_sampler(dataset):
    labels = [int(torch.as_tensor(record["label"]).item()) for record in dataset.records]
    counts = Counter(labels)
    weights = [1.0 / counts[label] for label in labels]
    print(f"Patient-balanced sampler: {dict(counts)}")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def class_weights(records, num_classes, power=0.0):
    labels = [int(torch.as_tensor(record["label"]).item()) for record in records]
    counts = Counter(labels)
    if power <= 0:
        return torch.ones(num_classes)
    total = len(labels)
    values = [
        (total / max(1, num_classes * counts.get(label, 0))) ** power
        for label in range(num_classes)
    ]
    return torch.tensor(values, dtype=torch.float32)


def classification_metrics(labels, predictions, num_classes=3):
    classes = list(range(num_classes))
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=classes, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, labels=classes, average=None, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes),
    }


def soft_macro_f1_loss(logits, labels, num_classes=3, eps=1e-6):
    probability = torch.softmax(logits.float(), dim=1)
    target = torch.nn.functional.one_hot(labels, num_classes).float()
    true_positive = (probability * target).sum(dim=0)
    false_positive = (probability * (1.0 - target)).sum(dim=0)
    false_negative = ((1.0 - probability) * target).sum(dim=0)
    f1 = (2.0 * true_positive + eps) / (
        2.0 * true_positive + false_positive + false_negative + eps
    )
    return 1.0 - f1.mean()


def synthetic_token_records(count=18, seed=42, video_dim=521, audio_dim=192):
    generator = torch.Generator().manual_seed(seed)
    video_centers = torch.randn(3, video_dim, generator=generator)
    audio_centers = torch.randn(3, audio_dim, generator=generator)
    records = []
    for index in range(count):
        label = index % 3
        video_count = 3 + index % 4
        audio_count = 6
        video_tokens = video_centers[label] + 0.25 * torch.randn(
            video_count, video_dim, generator=generator
        )
        audio_tokens = audio_centers[label] + 0.25 * torch.randn(
            audio_count, audio_dim, generator=generator
        )
        base = torch.full((3,), -1.0)
        base[label] = 1.5
        records.append(
            {
                "video_tokens": video_tokens,
                "video_valid": torch.ones(video_count, dtype=torch.bool),
                "video_base_logits": base + 0.1 * torch.randn(3, generator=generator),
                "audio_tokens": audio_tokens,
                "audio_valid": torch.ones(audio_count, dtype=torch.bool),
                "audio_base_logits": base + 0.2 * torch.randn(3, generator=generator),
                "audio_quality": torch.tensor(0.8),
                "has_video": torch.tensor(1.0),
                "has_audio": torch.tensor(1.0),
                "label": torch.tensor(label),
                "patient": f"synthetic_{index:03d}",
                "video_path": "",
                "audio_path": "",
                "num_video_windows": torch.tensor(video_count),
            }
        )
    return records


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



