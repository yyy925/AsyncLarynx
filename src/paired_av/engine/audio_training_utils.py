"""Shared utilities for pathology-aware audio training."""

from __future__ import annotations

import os
import random
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from paired_av.data.audio_dataset import (
    PAEFAudioDataset,
    PhraseAudioProcessor,
    collect_audio_samples,
    patient_keys_from_split,
    stratified_patient_audio_split,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(labels, num_classes, device, power=0.0):
    counts = Counter(labels)
    values = [max(1, counts.get(label, 0)) ** (-float(power)) for label in range(num_classes)]
    weights = torch.tensor(values, dtype=torch.float32, device=device)
    return weights / weights.mean()


def build_loader(dataset, batch_size, num_workers, train):
    sampler = None
    shuffle = train
    if train:
        labels = [sample["label"] for sample in dataset.samples]
        counts = Counter(labels)
        weights = [1.0 / counts[label] for label in labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False
        print(f"Audio patient-balanced sampler: {dict(counts)}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train and len(dataset) >= batch_size,
        persistent_workers=num_workers > 0,
    )


def move_batch(batch, device):
    names = (
        "phrase_mel",
        "waveform_chunks",
        "chunk_lengths",
        "chunk_valid",
        "audio_quality",
        "clinical_features",
        "label",
    )
    return {name: batch[name].to(device, non_blocking=True) for name in names}


def forward_audio(model, batch):
    return model(
        phrase_mel=batch["phrase_mel"],
        waveform_chunks=batch["waveform_chunks"],
        chunk_lengths=batch["chunk_lengths"],
        chunk_valid=batch["chunk_valid"],
        audio_quality=batch["audio_quality"],
        clinical_features=batch["clinical_features"],
    )


def soft_macro_f1_loss(logits, labels, num_classes=3):
    probability = torch.softmax(logits.float(), dim=1)
    target = F.one_hot(labels, num_classes=num_classes).float()
    true_positive = (probability * target).sum(dim=0)
    false_positive = (probability * (1.0 - target)).sum(dim=0)
    false_negative = ((1.0 - probability) * target).sum(dim=0)
    f1 = 2.0 * true_positive / (
        2.0 * true_positive + false_positive + false_negative + 1e-6
    )
    return 1.0 - f1.mean()


def supervised_contrastive_loss(embedding, labels, temperature=0.12):
    if embedding.size(0) < 2:
        return embedding.new_zeros(())
    embedding = F.normalize(embedding.float(), dim=1)
    similarity = embedding @ embedding.t() / max(float(temperature), 1e-6)
    identity = torch.eye(embedding.size(0), dtype=torch.bool, device=embedding.device)
    positive = labels.view(-1, 1).eq(labels.view(1, -1)) & ~identity
    valid = positive.any(dim=1)
    if not bool(valid.any()):
        return embedding.new_zeros(())
    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity) * (~identity).float()
    log_probability = similarity - exp_similarity.sum(dim=1, keepdim=True).clamp_min(1e-8).log()
    mean_positive = (log_probability * positive.float()).sum(dim=1)
    mean_positive = mean_positive / positive.sum(dim=1).clamp_min(1)
    return -mean_positive[valid].mean()


def compute_loss(outputs, labels, criterion, args):
    classification = criterion(outputs["logits"], labels)
    macro = soft_macro_f1_loss(outputs["logits"], labels, args.num_classes)
    contrastive = supervised_contrastive_loss(
        outputs["embedding"], labels, temperature=args.contrastive_temperature
    )
    loss = classification + args.lambda_macro_f1 * macro + args.lambda_supcon * contrastive
    return loss, classification.detach(), macro.detach(), contrastive.detach()


def metrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, labels=[0, 1, 2], average=None, zero_division=0),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, args, device, amp_enabled):
    model.eval()
    totals = {"loss": 0.0, "classification": 0.0, "macro_loss": 0.0, "supcon": 0.0}
    labels_all = []
    predictions = []
    samples = 0
    for raw_batch in tqdm(loader, desc="Audio validation", leave=False):
        batch = move_batch(raw_batch, device)
        with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
            outputs = forward_audio(model, batch)
            loss_values = compute_loss(outputs, batch["label"], criterion, args)
        batch_size = batch["label"].size(0)
        for key, value in zip(totals, loss_values):
            totals[key] += float(value.item()) * batch_size
        samples += batch_size
        labels_all.extend(batch["label"].cpu().tolist())
        predictions.extend(outputs["logits"].argmax(dim=1).cpu().tolist())
    averaged = {key: value / max(1, samples) for key, value in totals.items()}
    return averaged, metrics(labels_all, predictions), labels_all, predictions


def prepare_samples(args):
    samples = collect_audio_samples(args.audio_root)
    test_keys = patient_keys_from_split(args.test_split_file)
    if test_keys:
        before = len(samples)
        samples = [
            sample
            for sample in samples
            if (sample["class_name"], sample["patient"]) not in test_keys
        ]
        print(f"Excluded test patients from audio training: {before - len(samples)} recordings")

    if args.val_split_file and os.path.isfile(args.val_split_file):
        train_keys = patient_keys_from_split(args.train_split_file)
        val_keys = patient_keys_from_split(args.val_split_file)
        overlap = train_keys & val_keys
        if overlap:
            raise RuntimeError(f"Patient overlap between audio train and validation: {len(overlap)}")
        train_samples = [
            sample for sample in samples
            if (sample["class_name"], sample["patient"]) in train_keys
        ]
        val_samples = [
            sample for sample in samples
            if (sample["class_name"], sample["patient"]) in val_keys
        ]
    else:
        if args.paired_only:
            allowed = patient_keys_from_split(args.train_split_file)
            samples = [
                sample for sample in samples
                if (sample["class_name"], sample["patient"]) in allowed
            ]
        train_samples, val_samples = stratified_patient_audio_split(
            samples, val_ratio=args.val_ratio, seed=args.seed
        )

    if args.max_train_samples > 0:
        train_samples = train_samples[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_samples = val_samples[: args.max_val_samples]
    print(
        f"Audio split: train={len(train_samples)} {dict(Counter(x['label'] for x in train_samples))}, "
        f"val={len(val_samples)} {dict(Counter(x['label'] for x in val_samples))}"
    )
    return train_samples, val_samples



