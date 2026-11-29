import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from paired_av.models.padsnet_adapter import LaryngealRecognitionModel
from paired_av.data.video_dataset import FramesDataset
from paired_av.data.multimodal_dataset import normalize_patient_name
from paired_av.models.audio_encoder import load_pathology_audio_checkpoint
from paired_av.data.audio_dataset import PAEFPatientDataset, PhraseAudioProcessor


VIDEO_SCOPE_PREFIXES = {
    "none": (),
    "heads": (
        "distance_lstm.",
        "temporal_align.",
        "wca.",
        "physics_extractor.",
        "fusion.",
        "classifier.",
    ),
}

AUDIO_SCOPE_PREFIXES = {
    "none": (),
    "heads": (
        "encoder.temporal_position.",
        "encoder.token_type",
        "encoder.phrase_queries",
        "encoder.phrase_attention.",
        "encoder.query_pool.",
        "encoder.output.",
        "classifier.",
        "logit_scale",
    ),
    "encoder_top": (
        "encoder.mel_encoder.",
        "encoder.acoustic_encoder.",
        "encoder.clinical_encoder.",
        "encoder.acoustic_fusion.",
        "encoder.temporal_position.",
        "encoder.token_type",
        "encoder.phrase_queries",
        "encoder.phrase_attention.",
        "encoder.query_pool.",
        "encoder.output.",
        "classifier.",
        "logit_scale",
    ),
}


def _matches_prefix(name, prefixes):
    return any(name == prefix.rstrip(".") or name.startswith(prefix) for prefix in prefixes)


def _module_by_name(root, name):
    module = root
    for part in name.split("."):
        module = getattr(module, part)
    return module


def _selected_module_names(model, parameter_prefixes):
    names = set()
    for parameter_name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parts = parameter_name.split(".")[:-1]
            while parts:
                module_name = ".".join(parts)
                if _matches_prefix(module_name, parameter_prefixes):
                    names.add(module_name)
                    break
                parts.pop()
    return sorted(names, key=lambda value: value.count("."))


def _scope_root_modules(model, prefixes):
    available = dict(model.named_modules())
    roots = []
    for prefix in prefixes:
        candidate = prefix.rstrip(".")
        if candidate in available:
            roots.append(candidate)
    return sorted(set(roots), key=lambda value: value.count("."))


class PADSNetTokenEncoder(nn.Module):
    """PADSNet feature extractor with a small, explicitly selected trainable tail."""

    def __init__(self, checkpoint_path, scope="none", num_classes=3):
        super().__init__()
        self.video_model = LaryngealRecognitionModel(num_classes=num_classes)
        self.token_dim = int(self.video_model.classifier[0].in_features)
        self.scope = "none"
        self._prefixes = ()
        self._train_module_names = []
        self.load_checkpoint(checkpoint_path)
        self.configure(scope)

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        target = self.video_model.state_dict()
        matched = {}
        for key, value in state.items():
            clean = key.replace("module.", "")
            if clean.startswith("video_model."):
                clean = clean[len("video_model.") :]
            if clean in target and target[clean].shape == value.shape:
                matched[clean] = value
        missing, unexpected = self.video_model.load_state_dict(matched, strict=False)
        if not matched:
            raise RuntimeError(f"No PADSNet tensors matched checkpoint: {checkpoint_path}")
        print(
            f"PADSNet loaded: matched={len(matched)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    def configure(self, scope):
        if scope not in ("none", "heads", "last_stage"):
            raise ValueError(f"Unsupported video unfreeze scope: {scope}")
        prefixes = list(VIDEO_SCOPE_PREFIXES["heads"] if scope != "none" else ())
        if scope == "last_stage":
            last_index = len(self.video_model.backbone.layers) - 1
            prefixes.extend([f"backbone.layers.{last_index}.", "backbone.norm."])
        for parameter in self.video_model.parameters():
            parameter.requires_grad = False
        for name, parameter in self.video_model.named_parameters():
            if _matches_prefix(name, prefixes):
                parameter.requires_grad = True
        self.scope = scope
        self._prefixes = tuple(prefixes)
        self._train_module_names = _scope_root_modules(self.video_model, prefixes)
        return self.trainable_parameters()

    def trainable_parameters(self):
        return [parameter for parameter in self.video_model.parameters() if parameter.requires_grad]

    def compact_state_dict(self):
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.video_model.state_dict().items()
            if _matches_prefix(name, self._prefixes)
        }

    def load_compact_state_dict(self, state_dict):
        target = self.video_model.state_dict()
        unexpected = [name for name in state_dict if name not in target]
        if unexpected:
            raise RuntimeError(f"Unexpected video tensors: {unexpected[:10]}")
        self.video_model.load_state_dict(state_dict, strict=False)

    def train(self, mode=True):
        self.training = bool(mode)
        self.video_model.eval()
        if mode:
            for name in self._train_module_names:
                _module_by_name(self.video_model, name).train(True)
            # Patient bags can contain one clip; keep pretrained BN statistics fixed.
            for module in self.video_model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def _forward_features(self, images, masks, distance_seq):
        mask_input = masks.unsqueeze(1).float() / 255.0
        x = self.video_model.backbone(torch.cat([images, mask_input], dim=1))
        lstm_out, _ = self.video_model.distance_lstm(distance_seq)
        distance_aligned = self.video_model.temporal_align(
            lstm_out.transpose(1, 2)
        ).transpose(1, 2)
        visual_enhanced, distance_enhanced = self.video_model.wca(x, distance_aligned)
        visual_vector = visual_enhanced.mean(dim=1)
        distance_vector = distance_enhanced.mean(dim=1)
        physics = self.video_model.physics_extractor(distance_seq)
        token = self.video_model.fusion(visual_vector, distance_vector, physics)
        logits = self.video_model.classifier(token)
        return token, logits

    def forward(self, images, masks, distance_seq, mini_batch_size=2):
        tokens = []
        logits = []
        grad_enabled = bool(self.trainable_parameters()) and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad_enabled):
            for start in range(0, images.size(0), mini_batch_size):
                end = min(images.size(0), start + mini_batch_size)
                feature, score = self._forward_features(
                    images[start:end].float(),
                    masks[start:end],
                    distance_seq[start:end].float(),
                )
                tokens.append(feature.float())
                logits.append(score.float())
        return torch.cat(tokens, dim=0), torch.cat(logits, dim=0)


class AudioCheckpointEncoder(nn.Module):
    """PAEF audio expert with WavLM frozen and a selectable task-specific head."""

    def __init__(
        self, checkpoint_path, scope="heads", device="cpu", local_files_only=None
    ):
        super().__init__()
        model, checkpoint = load_pathology_audio_checkpoint(
            checkpoint_path,
            device=device,
            local_files_only=local_files_only,
        )
        self.audio_model = model
        self.checkpoint = checkpoint
        self.scope = "none"
        self._prefixes = ()
        self._train_module_names = []
        self.configure(scope)

    @property
    def token_dim(self):
        return int(self.audio_model.config.get("token_dim", 192))

    def configure(self, scope):
        if scope not in AUDIO_SCOPE_PREFIXES:
            raise ValueError(f"Unsupported audio unfreeze scope: {scope}")
        prefixes = AUDIO_SCOPE_PREFIXES[scope]
        for parameter in self.audio_model.parameters():
            parameter.requires_grad = False
        for name, parameter in self.audio_model.named_parameters():
            if _matches_prefix(name, prefixes):
                parameter.requires_grad = True
        self.scope = scope
        self._prefixes = prefixes
        self._train_module_names = _scope_root_modules(self.audio_model, prefixes)
        return self.trainable_parameters()

    def trainable_parameters(self):
        return [parameter for parameter in self.audio_model.parameters() if parameter.requires_grad]

    def compact_state_dict(self):
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.audio_model.state_dict().items()
            if _matches_prefix(name, self._prefixes)
        }

    def load_compact_state_dict(self, state_dict):
        target = self.audio_model.state_dict()
        unexpected = [name for name in state_dict if name not in target]
        if unexpected:
            raise RuntimeError(f"Unexpected audio tensors: {unexpected[:10]}")
        self.audio_model.load_state_dict(state_dict, strict=False)

    def train(self, mode=True):
        self.training = bool(mode)
        self.audio_model.eval()
        if mode:
            for name in self._train_module_names:
                _module_by_name(self.audio_model, name).train(True)
            for module in self.audio_model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def forward(self, **kwargs):
        grad_enabled = bool(self.trainable_parameters()) and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad_enabled):
            return self.audio_model(**kwargs)


def audio_processor_from_checkpoint(args, checkpoint):
    saved = checkpoint.get("args", {})
    return PhraseAudioProcessor(
        sample_rate=int(saved.get("sample_rate", args.sample_rate)),
        n_mels=int(saved.get("n_mels", args.n_mels)),
        phrase_frames=int(saved.get("phrase_frames", args.phrase_frames)),
        chunk_seconds=float(saved.get("chunk_seconds", args.chunk_seconds)),
        num_chunks=int(saved.get("num_chunks", args.num_chunks)),
        cache_dir=args.audio_cache_dir,
        name_mask_start=float(saved.get("name_mask_start", 0.10)),
        name_mask_end=float(saved.get("name_mask_end", 0.42)),
        name_mask_probability=float(saved.get("name_mask_probability", 0.75)),
        mask_name_at_inference=bool(saved.get("mask_name_at_inference", True)),
    )


class PatientWindowBagDataset(PAEFPatientDataset):
    """Patient-level dataset that samples a bounded video-window bag during training."""

    def __init__(self, *args, train=False, max_windows=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.bag_training = bool(train)
        self.max_windows = int(max_windows)

    def __getitem__(self, index):
        video_path, label = self.raw_data_list[index]
        total_frames = len(os.listdir(video_path))
        indices = self._sample_frames_3d_32_dense(total_frames)
        if self.bag_training and self.max_windows > 0 and len(indices) > self.max_windows:
            indices = sorted(random.sample(indices, self.max_windows), key=lambda item: item[0])
        clips = [
            FramesDataset._process_single_clip(self, video_path, label, window)
            for window in indices
        ]
        return {
            "input_3d_32": torch.stack([item["input_3d_32"] for item in clips]),
            "mask_3d_32": torch.stack([item["mask_3d_32"] for item in clips]),
            "distance_features": torch.stack([item["distance_features"] for item in clips]),
            "label": torch.tensor(label, dtype=torch.long),
            "video_path": video_path,
            "patient": normalize_patient_name(os.path.basename(video_path)),
            "audio_paths": self._find_audio_paths(video_path),
            "num_video_windows": torch.tensor(len(indices), dtype=torch.long),
        }


def _uniform_subsample(tokens, maximum):
    if maximum <= 0 or tokens.size(0) <= maximum:
        return tokens
    indices = torch.linspace(0, tokens.size(0) - 1, maximum, device=tokens.device)
    return tokens.index_select(0, indices.round().long())


def encode_audio_paths(
    audio_paths,
    audio_encoder,
    processor,
    device,
    train=False,
    max_recordings=3,
    max_tokens=18,
):
    paths = list(audio_paths)
    if not paths:
        uniform = torch.full((3,), 1.0 / 3.0, device=device)
        return {
            "tokens": torch.zeros(1, audio_encoder.token_dim, device=device),
            "valid": torch.zeros(1, dtype=torch.bool, device=device),
            "base_logits": uniform.log(),
            "quality": torch.tensor(0.0, device=device),
            "has_audio": torch.tensor(0.0, device=device),
            "audio_path": "",
        }
    if train:
        paths = [random.choice(paths)]
    else:
        paths = paths[:max_recordings]
    processed = [processor.process(path, train=train) for path in paths]
    batch = {
        key: torch.stack([item[key] for item in processed]).to(device)
        for key in (
            "phrase_mel",
            "waveform_chunks",
            "chunk_lengths",
            "chunk_valid",
            "audio_quality",
            "clinical_features",
        )
    }
    output = audio_encoder(
        phrase_mel=batch["phrase_mel"],
        waveform_chunks=batch["waveform_chunks"],
        chunk_lengths=batch["chunk_lengths"],
        chunk_valid=batch["chunk_valid"],
        audio_quality=batch["audio_quality"],
        clinical_features=batch["clinical_features"],
    )
    tokens = _uniform_subsample(output["phrase_tokens"].flatten(0, 1).float(), max_tokens)
    probability = output["probability"].float().mean(dim=0)
    return {
        "tokens": tokens,
        "valid": torch.ones(tokens.size(0), dtype=torch.bool, device=device),
        "base_logits": probability.clamp_min(1e-8).log(),
        "quality": batch["audio_quality"].float().mean(),
        "has_audio": torch.tensor(1.0, device=device),
        "audio_path": "|".join(paths),
    }


def encode_online_patient(
    sample,
    video_encoder,
    audio_encoder,
    audio_processor,
    device,
    train=False,
    video_mini_batch_size=1,
    max_video_tokens=64,
    max_audio_recordings=3,
    max_audio_tokens=18,
):
    video_tokens, clip_logits = video_encoder(
        sample["input_3d_32"].to(device),
        sample["mask_3d_32"].to(device),
        sample["distance_features"].to(device),
        mini_batch_size=video_mini_batch_size,
    )
    video_tokens = _uniform_subsample(video_tokens.float(), max_video_tokens)
    video_probability = torch.softmax(clip_logits.float(), dim=1).mean(dim=0)
    audio = encode_audio_paths(
        sample["audio_paths"],
        audio_encoder,
        audio_processor,
        device,
        train=train,
        max_recordings=max_audio_recordings,
        max_tokens=max_audio_tokens,
    )
    return {
        "video_tokens": video_tokens.unsqueeze(0),
        "video_valid": torch.ones(1, video_tokens.size(0), dtype=torch.bool, device=device),
        "audio_tokens": audio["tokens"].unsqueeze(0),
        "audio_valid": audio["valid"].unsqueeze(0),
        "video_base_logits": video_probability.clamp_min(1e-8).log().unsqueeze(0),
        "audio_base_logits": audio["base_logits"].unsqueeze(0),
        "audio_quality": audio["quality"].view(1),
        "has_video": torch.ones(1, device=device),
        "has_audio": audio["has_audio"].view(1),
        "label": sample["label"].to(device).long().view(1),
        "num_video_windows": sample["num_video_windows"].to(device).long().view(1),
        "patient": [sample["patient"]],
        "video_path": [sample["video_path"]],
        "audio_path": [audio["audio_path"]],
    }


@torch.no_grad()
def extract_patient_records(
    dataset,
    video_encoder,
    audio_encoder,
    audio_processor,
    device,
    video_mini_batch_size=1,
    max_video_tokens=64,
    max_audio_recordings=3,
    max_audio_tokens=18,
):
    video_encoder.eval()
    audio_encoder.eval()
    records = []
    for index in tqdm(range(len(dataset)), desc="Extracting patient tokens"):
        sample = dataset[index]
        batch = encode_online_patient(
            sample,
            video_encoder,
            audio_encoder,
            audio_processor,
            device,
            train=False,
            video_mini_batch_size=video_mini_batch_size,
            max_video_tokens=max_video_tokens,
            max_audio_recordings=max_audio_recordings,
            max_audio_tokens=max_audio_tokens,
        )
        records.append(
            {
                key: value.squeeze(0).cpu()
                for key, value in batch.items()
                if torch.is_tensor(value)
            }
        )
        records[-1].update(
            {
                "patient": batch["patient"][0],
                "video_path": batch["video_path"][0],
                "audio_path": batch["audio_path"][0],
            }
        )
    return records


@torch.no_grad()
def refresh_audio_records(
    records,
    audio_encoder,
    audio_processor,
    device,
    max_audio_recordings=3,
    max_audio_tokens=18,
):
    """Reuse cached video tokens while regenerating audio tokens with a tuned PAEF head."""

    audio_encoder.eval()
    refreshed = []
    for record in tqdm(records, desc="Refreshing audio tokens"):
        paths = [path for path in str(record.get("audio_path", "")).split("|") if path]
        audio = encode_audio_paths(
            paths,
            audio_encoder,
            audio_processor,
            device,
            train=False,
            max_recordings=max_audio_recordings,
            max_tokens=max_audio_tokens,
        )
        updated = dict(record)
        updated.update(
            {
                "audio_tokens": audio["tokens"].cpu(),
                "audio_valid": audio["valid"].cpu(),
                "audio_base_logits": audio["base_logits"].cpu(),
                "audio_quality": audio["quality"].cpu(),
                "has_audio": audio["has_audio"].cpu(),
                "audio_path": audio["audio_path"],
            }
        )
        refreshed.append(updated)
    return refreshed


def stochastic_valid_mask(valid, maximum):
    """Sample a different token bag without changing patient-level batch size."""

    if maximum <= 0:
        return valid
    sampled = torch.zeros_like(valid)
    for row in range(valid.size(0)):
        indices = torch.nonzero(valid[row], as_tuple=False).view(-1)
        if indices.numel() <= maximum:
            sampled[row, indices] = True
        else:
            choice = indices[torch.randperm(indices.numel(), device=valid.device)[:maximum]]
            sampled[row, choice] = True
    return sampled


def symmetric_kl_from_logits(current_logits, reference_logits):
    current_log = F.log_softmax(current_logits.float(), dim=1)
    reference_log = F.log_softmax(reference_logits.float(), dim=1)
    current = current_log.exp()
    reference = reference_log.exp()
    return 0.5 * (
        F.kl_div(current_log, reference, reduction="batchmean")
        + F.kl_div(reference_log, current, reduction="batchmean")
    )


def js_consistency(first_logits, second_logits):
    first_log = F.log_softmax(first_logits.float(), dim=1)
    second_log = F.log_softmax(second_logits.float(), dim=1)
    first = first_log.exp()
    second = second_log.exp()
    middle = 0.5 * (first + second)
    middle_log = middle.clamp_min(1e-8).log()
    return 0.5 * (
        F.kl_div(middle_log, first, reduction="batchmean")
        + F.kl_div(middle_log, second, reduction="batchmean")
    )







