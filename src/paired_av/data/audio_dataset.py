import math
import os
import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from paired_av.data.video_dataset import FramesDataset
from paired_av.data.multimodal_dataset import (
    AudioMelExtractor,
    MultimodalFramesDataset,
    normalize_patient_name,
)


CLASS_TO_LABEL = {"class_1": 0, "class_2": 1, "class_3": 2}


def collect_audio_samples(audio_root):
    samples = []
    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = os.path.join(audio_root, class_name)
        if not os.path.isdir(class_dir):
            continue
        for filename in sorted(os.listdir(class_dir)):
            if not filename.lower().endswith(".mp3"):
                continue
            path = os.path.join(class_dir, filename)
            samples.append(
                {
                    "audio_path": path,
                    "patient": normalize_patient_name(filename),
                    "label": label,
                    "class_name": class_name,
                }
            )
    return samples


def patient_keys_from_split(split_file):
    keys = set()
    if not split_file or not os.path.isfile(split_file):
        return keys
    with open(split_file, "r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            relative_path, _ = line.rsplit(maxsplit=1)
            class_name = os.path.basename(os.path.dirname(relative_path))
            patient = normalize_patient_name(os.path.basename(relative_path))
            keys.add((class_name, patient))
    return keys


def stratified_patient_audio_split(samples, val_ratio=0.2, seed=42):
    by_class = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        by_class[sample["label"]][sample["patient"]].append(sample)

    rng = random.Random(seed)
    train_samples = []
    val_samples = []
    for label in sorted(by_class):
        patients = list(by_class[label])
        rng.shuffle(patients)
        if len(patients) <= 1:
            val_count = 0
        else:
            val_count = max(1, int(round(len(patients) * val_ratio)))
            val_count = min(val_count, len(patients) - 1)
        val_patients = set(patients[:val_count])
        for patient, patient_samples in by_class[label].items():
            target = val_samples if patient in val_patients else train_samples
            target.extend(patient_samples)

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


class PhraseAudioProcessor:
    """Create a normalized whole-phrase mel view and long waveform chunks."""

    def __init__(
        self,
        sample_rate=16000,
        n_mels=80,
        phrase_frames=800,
        chunk_seconds=6.0,
        num_chunks=3,
        cache_dir=None,
        name_mask_start=0.10,
        name_mask_end=0.42,
        name_mask_probability=0.75,
        mask_name_at_inference=True,
    ):
        self.sample_rate = int(sample_rate)
        self.n_mels = int(n_mels)
        self.phrase_frames = int(phrase_frames)
        self.chunk_samples = int(round(float(chunk_seconds) * sample_rate))
        self.num_chunks = int(num_chunks)
        self.name_mask_start = float(name_mask_start)
        self.name_mask_end = float(name_mask_end)
        self.name_mask_probability = float(name_mask_probability)
        self.mask_name_at_inference = bool(mask_name_at_inference)
        self._clinical_feature_cache = {}
        self.extractor = AudioMelExtractor(
            sample_rate=sample_rate,
            n_mels=n_mels,
            target_frames=phrase_frames,
            cache_dir=cache_dir,
        )

    @staticmethod
    def _smooth_energy(energy, kernel=11):
        if energy.numel() < kernel:
            return energy
        return F.avg_pool1d(
            energy.view(1, 1, -1), kernel_size=kernel, stride=1, padding=kernel // 2
        ).view(-1)

    def _active_bounds(self, mel):
        frame_energy = self._smooth_energy(mel.squeeze(0).mean(dim=0))
        low = torch.quantile(frame_energy, 0.20)
        high = torch.quantile(frame_energy, 0.90)
        threshold = low + 0.22 * (high - low)
        active = torch.nonzero(frame_energy >= threshold, as_tuple=False).view(-1)
        if active.numel() < 10:
            return 0, mel.size(-1)
        padding = max(10, int(round(0.20 * self.sample_rate / self.extractor.hop_length)))
        start = max(0, int(active[0].item()) - padding)
        end = min(mel.size(-1), int(active[-1].item()) + padding + 1)
        if end - start < 80:
            return 0, mel.size(-1)
        return start, end

    def _phrase_mel(self, mel, start, end, train):
        active = mel[..., start:end]
        phrase = F.interpolate(
            active.unsqueeze(0),
            size=(self.n_mels, self.phrase_frames),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        if train or self.mask_name_at_inference:
            phrase = phrase.clone()
            should_mask_name = not train or random.random() < self.name_mask_probability
            if should_mask_name:
                name_start = int(round(self.name_mask_start * self.phrase_frames))
                name_end = int(round(self.name_mask_end * self.phrase_frames))
                name_start = max(0, min(name_start, self.phrase_frames - 1))
                name_end = max(name_start + 1, min(name_end, self.phrase_frames))
                phrase[..., name_start:name_end] = 0.0
            if train and random.random() < 0.5:
                width = random.randint(8, max(8, self.phrase_frames // 16))
                offset = random.randint(0, max(0, self.phrase_frames - width))
                phrase[..., offset : offset + width] = 0.0
            if train and random.random() < 0.35:
                width = random.randint(2, max(2, self.n_mels // 10))
                offset = random.randint(0, max(0, self.n_mels - width))
                phrase[:, offset : offset + width, :] = 0.0
        return phrase

    def _mask_name_waveform(self, waveform, train):
        should_mask_name = (
            self.mask_name_at_inference if not train else random.random() < self.name_mask_probability
        )
        if not should_mask_name:
            return waveform
        waveform = waveform.clone()
        total = waveform.size(-1)
        start = max(0, min(total - 1, int(round(self.name_mask_start * total))))
        end = max(start + 1, min(total, int(round(self.name_mask_end * total))))
        if train:
            local_scale = waveform.std(unbiased=False).clamp_min(1e-4) * 0.01
            waveform[..., start:end] = local_scale * torch.randn_like(waveform[..., start:end])
        else:
            waveform[..., start:end] = 0.0
        return waveform

    @staticmethod
    def _mean_std(values):
        if values.numel() == 0:
            zero = values.new_zeros(())
            return zero, zero
        return values.mean(), values.std(unbiased=False)

    def _clinical_acoustic_features(self, waveform):
        waveform = waveform.float().squeeze(0)
        frame_length = int(round(0.025 * self.sample_rate))
        frame_hop = int(round(0.010 * self.sample_rate))
        if waveform.numel() < frame_length:
            waveform = F.pad(waveform, (0, frame_length - waveform.numel()))
        frames = waveform.unfold(0, frame_length, frame_hop)
        window = torch.hann_window(frame_length, dtype=frames.dtype, device=frames.device)
        windowed = frames * window
        eps = frames.new_tensor(1e-7)
        rms = frames.pow(2).mean(dim=1).add(eps).sqrt()
        zcr = (frames[:, 1:] * frames[:, :-1] < 0).float().mean(dim=1)

        n_fft = 1024
        spectrum = torch.fft.rfft(windowed, n=n_fft, dim=1).abs().clamp_min(eps)
        power = spectrum.pow(2)
        autocorrelation = torch.fft.irfft(power, n=n_fft, dim=1)[:, :frame_length]
        autocorrelation = autocorrelation / autocorrelation[:, :1].clamp_min(eps)
        min_lag = max(1, int(self.sample_rate / 400.0))
        max_lag = min(frame_length - 1, int(self.sample_rate / 60.0))
        periodicity, lag_index = autocorrelation[:, min_lag : max_lag + 1].max(dim=1)
        pitch_lag = lag_index + min_lag
        energy_threshold = torch.quantile(rms, 0.25)
        voiced = (periodicity > 0.25) & (rms > energy_threshold)
        voiced_f0 = self.sample_rate / pitch_lag[voiced].float().clamp_min(1.0)
        voiced_period = pitch_lag[voiced].float()
        voiced_amplitude = rms[voiced]

        hnr = 10.0 * torch.log10(
            periodicity.clamp(1e-4, 0.9999) / (1.0 - periodicity.clamp(1e-4, 0.9999))
        )
        hnr = hnr[voiced]
        cepstrum = torch.fft.irfft(spectrum.log(), n=n_fft, dim=1)
        cepstral_band = cepstrum[:, min_lag : max_lag + 1]
        cpp = cepstral_band.max(dim=1).values - cepstral_band.mean(dim=1)
        cpp = cpp[voiced]

        frequencies = torch.linspace(
            0.0,
            self.sample_rate / 2.0,
            spectrum.size(1),
            dtype=spectrum.dtype,
            device=spectrum.device,
        )
        magnitude_sum = spectrum.sum(dim=1).clamp_min(eps)
        centroid = (spectrum * frequencies.unsqueeze(0)).sum(dim=1) / magnitude_sum
        flatness = spectrum.log().mean(dim=1).exp() / spectrum.mean(dim=1).clamp_min(eps)
        x = torch.linspace(-1.0, 1.0, spectrum.size(1), device=spectrum.device, dtype=spectrum.dtype)
        log_spectrum = spectrum.log()
        tilt = ((log_spectrum - log_spectrum.mean(dim=1, keepdim=True)) * x).mean(dim=1)
        tilt = tilt / x.pow(2).mean().clamp_min(eps)

        f0_mean, f0_std = self._mean_std(voiced_f0)
        if voiced_f0.numel() > 0:
            f0_median = voiced_f0.median()
            f0_iqr = torch.quantile(voiced_f0, 0.75) - torch.quantile(voiced_f0, 0.25)
        else:
            f0_median = f0_iqr = waveform.new_zeros(())
        if voiced_period.numel() > 1:
            jitter = (voiced_period[1:] - voiced_period[:-1]).abs().mean() / voiced_period.mean().clamp_min(eps)
            shimmer = (
                (voiced_amplitude[1:] - voiced_amplitude[:-1]).abs().mean()
                / voiced_amplitude.mean().clamp_min(eps)
            )
        else:
            jitter = shimmer = waveform.new_zeros(())

        hnr_mean, hnr_std = self._mean_std(hnr)
        cpp_mean, cpp_std = self._mean_std(cpp)
        rms_mean, rms_std = self._mean_std(rms)
        zcr_mean, zcr_std = self._mean_std(zcr)
        centroid_mean, centroid_std = self._mean_std(centroid)
        flatness_mean, flatness_std = self._mean_std(flatness)
        tilt_mean, tilt_std = self._mean_std(tilt)
        duration = waveform.numel() / float(self.sample_rate)

        features = torch.stack(
            [
                waveform.new_tensor(duration / 20.0),
                voiced.float().mean(),
                f0_mean / 500.0,
                f0_std / 250.0,
                f0_median / 500.0,
                f0_iqr / 250.0,
                jitter.clamp(0.0, 1.0),
                shimmer.clamp(0.0, 1.0),
                hnr_mean / 40.0,
                hnr_std / 20.0,
                cpp_mean / 20.0,
                cpp_std / 10.0,
                rms_mean,
                rms_std,
                zcr_mean,
                zcr_std,
                centroid_mean / (self.sample_rate / 2.0),
                centroid_std / (self.sample_rate / 2.0),
                flatness_mean,
                flatness_std,
                tilt_mean / 10.0,
                tilt_std / 10.0,
            ]
        )
        return torch.nan_to_num(features, nan=0.0, posinf=3.0, neginf=-3.0).clamp(-3.0, 3.0)

    def _waveform_chunks(self, waveform, train):
        total = waveform.size(-1)
        target = self.chunk_samples
        if total <= target:
            starts = [0]
        else:
            max_start = total - target
            if self.num_chunks == 1:
                starts = [max_start // 2]
            else:
                starts = [
                    int(round(index * max_start / (self.num_chunks - 1)))
                    for index in range(self.num_chunks)
                ]
                if train and max_start > 0:
                    jitter = max(1, target // 20)
                    starts = [
                        min(max(0, start + random.randint(-jitter, jitter)), max_start)
                        for start in starts
                    ]

        chunks = []
        lengths = []
        valid = []
        for start in starts[: self.num_chunks]:
            chunk = waveform[..., start : start + target]
            length = chunk.size(-1)
            if length < target:
                chunk = F.pad(chunk, (0, target - length))
            if train and random.random() < 0.35:
                noise_scale = random.uniform(0.001, 0.006)
                chunk = chunk + noise_scale * torch.randn_like(chunk)
            chunks.append(chunk[..., :target])
            lengths.append(length)
            valid.append(True)

        while len(chunks) < self.num_chunks:
            chunks.append(torch.zeros(1, target, dtype=waveform.dtype))
            lengths.append(0)
            valid.append(False)

        return (
            torch.stack(chunks),
            torch.tensor(lengths, dtype=torch.long),
            torch.tensor(valid, dtype=torch.bool),
        )

    def process(self, audio_path, train=False):
        full_mel = self.extractor.load_full_mel(audio_path)
        full_waveform = self.extractor.load_full_waveform(audio_path)
        start, end = self._active_bounds(full_mel)
        phrase_mel = self._phrase_mel(full_mel, start, end, train)

        sample_start = start * self.extractor.hop_length
        sample_end = min(full_waveform.size(-1), end * self.extractor.hop_length)
        active_waveform = full_waveform[..., sample_start:sample_end]
        if active_waveform.size(-1) < self.sample_rate:
            active_waveform = full_waveform
        cache_key = os.path.abspath(audio_path)
        if cache_key not in self._clinical_feature_cache:
            self._clinical_feature_cache[cache_key] = self._clinical_acoustic_features(active_waveform).cpu()
        clinical_features = self._clinical_feature_cache[cache_key]
        model_waveform = self._mask_name_waveform(active_waveform, train)
        chunks, lengths, valid = self._waveform_chunks(model_waveform, train)

        active_ratio = (end - start) / max(1, full_mel.size(-1))
        duration_score = min(1.0, active_waveform.size(-1) / max(1, 4 * self.sample_rate))
        quality = max(0.05, min(1.0, 0.45 * active_ratio + 0.55 * duration_score))
        return {
            "phrase_mel": phrase_mel,
            "waveform_chunks": chunks,
            "chunk_lengths": lengths,
            "chunk_valid": valid,
            "audio_quality": torch.tensor(quality, dtype=torch.float32),
            "clinical_features": clinical_features.clone(),
            "active_frames": torch.tensor(end - start, dtype=torch.long),
            "total_frames": torch.tensor(full_mel.size(-1), dtype=torch.long),
        }


class PAEFAudioDataset(Dataset):
    def __init__(self, samples, processor, train=False):
        self.samples = list(samples)
        self.processor = processor
        self.train = bool(train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        item = self.processor.process(sample["audio_path"], train=self.train)
        item.update(
            {
                "label": torch.tensor(sample["label"], dtype=torch.long),
                "patient": sample["patient"],
                "audio_path": sample["audio_path"],
            }
        )
        return item


class PAEFPatientDataset(MultimodalFramesDataset):
    """Return every dense video window and the matching full-utterance paths."""

    def __init__(self, *args, require_audio=False, **kwargs):
        kwargs["mode"] = "test"
        kwargs["audio_dropout"] = 0.0
        super().__init__(*args, **kwargs)
        self.require_audio = bool(require_audio)
        if self.require_audio:
            self.raw_data_list = [
                (path, label) for path, label in self.raw_data_list if self._find_audio_paths(path)
            ]

    def __getitem__(self, index):
        video_path, label = self.raw_data_list[index]
        total_frames = len(os.listdir(video_path))
        all_indices = self._sample_frames_3d_32_dense(total_frames)
        clips = [
            FramesDataset._process_single_clip(self, video_path, label, indices)
            for indices in all_indices
        ]
        return {
            "input_3d_32": torch.stack([item["input_3d_32"] for item in clips]),
            "mask_3d_32": torch.stack([item["mask_3d_32"] for item in clips]),
            "distance_features": torch.stack([item["distance_features"] for item in clips]),
            "label": torch.tensor(label, dtype=torch.long),
            "video_path": video_path,
            "patient": normalize_patient_name(os.path.basename(video_path)),
            "audio_paths": self._find_audio_paths(video_path),
        }






