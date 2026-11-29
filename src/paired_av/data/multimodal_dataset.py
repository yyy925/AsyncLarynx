import hashlib
import os
import random
import re
import shutil
import subprocess
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from paired_av.data.video_dataset import FramesDataset


_DATE_SUFFIX_RE = re.compile(
    r"[\s_]*(?:20\d{2})[-./\u5e74]?\d{1,2}[-./\u6708]?\d{1,2}\u65e5?$",
    flags=re.IGNORECASE,
)


def normalize_patient_name(name):
    name = os.path.splitext(os.path.basename(name))[0]
    name = _DATE_SUFFIX_RE.sub("", name)
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(r"\s+", "", name)
    return name.strip()


def class_name_from_path(path):
    return os.path.basename(os.path.dirname(path))


class AudioMelExtractor:
    def __init__(
        self,
        sample_rate=16000,
        n_fft=400,
        hop_length=160,
        n_mels=80,
        target_frames=400,
        cache_dir=None,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.target_frames = target_frames
        self.waveform_target_samples = target_frames * hop_length
        self.cache_dir = cache_dir
        self._memory_cache = {}
        self._waveform_memory_cache = {}
        self._mel_transform = None
        self._resamplers = {}
        self._mel_filter = None
        self._stft_window = None

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, audio_path):
        key = "|".join(
            [
                os.path.abspath(audio_path),
                str(self.sample_rate),
                str(self.n_fft),
                str(self.hop_length),
                str(self.n_mels),
            ]
        )
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{digest}.pt")

    def _load_waveform(self, audio_path):
        torchaudio_error = None
        try:
            import torchaudio

            waveform, sr = torchaudio.load(audio_path)
            waveform = waveform.float()
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if sr != self.sample_rate:
                key = (sr, self.sample_rate)
                if key not in self._resamplers:
                    self._resamplers[key] = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = self._resamplers[key](waveform)
            return waveform.mean(dim=0, keepdim=True)
        except Exception as exc:
            # Exception target names are cleared after an ``except`` block in Python.
            # Preserve the backend error explicitly for the final diagnostic.
            torchaudio_error = exc

        ffmpeg_error = None
        try:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError("ffmpeg executable not found in PATH")
            cmd = [
                ffmpeg,
                "-v",
                "error",
                "-i",
                audio_path,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "-",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if wav.size == 0:
                raise RuntimeError("ffmpeg decoded zero samples")
            return torch.from_numpy(wav).float().unsqueeze(0)
        except Exception as exc:
            ffmpeg_error = exc

        librosa_error = None
        try:
            import librosa

            wav, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            return torch.from_numpy(wav).float().unsqueeze(0)
        except Exception as exc:
            librosa_error = exc

        raise RuntimeError(
            "Failed to load audio. Install torchaudio with MP3 support, "
            "install librosa/audioread, or make ffmpeg available in PATH. "
            f"torchaudio error: {torchaudio_error}; "
            f"ffmpeg error: {ffmpeg_error}; "
            f"librosa error: {librosa_error}"
        )

    def _build_mel_transform(self):
        if self._mel_transform is False:
            return None
        if self._mel_transform is not None:
            return self._mel_transform
        try:
            import torchaudio

            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                power=2.0,
            )
            return self._mel_transform
        except Exception:
            self._mel_transform = False
            return None

    @staticmethod
    def _hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _build_torch_mel_filter(self):
        if self._mel_filter is not None:
            return self._mel_filter

        n_freqs = self.n_fft // 2 + 1
        f_min = 0.0
        f_max = self.sample_rate / 2.0
        mel_min = self._hz_to_mel(f_min)
        mel_max = self._hz_to_mel(f_max)
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = self._mel_to_hz(mel_points)
        bins = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)
        bins = np.clip(bins, 0, n_freqs - 1)

        fb = np.zeros((self.n_mels, n_freqs), dtype=np.float32)
        for i in range(self.n_mels):
            left, center, right = bins[i], bins[i + 1], bins[i + 2]
            if center > left:
                fb[i, left:center] = (np.arange(left, center) - left) / (center - left)
            if right > center:
                fb[i, center:right] = (right - np.arange(center, right)) / (right - center)

        self._mel_filter = torch.from_numpy(fb)
        return self._mel_filter

    def _compute_mel_with_torch(self, waveform):
        waveform = waveform.squeeze(0)
        if self._stft_window is None:
            self._stft_window = torch.hann_window(self.n_fft)
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self._stft_window,
            center=True,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)
        mel_filter = self._build_torch_mel_filter().to(power.device)
        mel = torch.matmul(mel_filter, power)
        return torch.log(mel.clamp_min(1e-6)).unsqueeze(0)

    def _compute_full_mel(self, audio_path):
        waveform = self._load_waveform(audio_path)
        mel_transform = self._build_mel_transform()

        if mel_transform is not None:
            mel = mel_transform(waveform)
            mel = torch.log(mel.clamp_min(1e-6))
        else:
            mel = self._compute_mel_with_torch(waveform)

        mean = mel.mean()
        std = mel.std().clamp_min(1e-6)
        return (mel - mean) / std

    def load_full_mel(self, audio_path):
        audio_path = os.path.abspath(audio_path)
        if audio_path in self._memory_cache:
            return self._memory_cache[audio_path]

        if self.cache_dir:
            cache_path = self._cache_path(audio_path)
            if os.path.exists(cache_path):
                mel = torch.load(cache_path, map_location="cpu", weights_only=True)
                self._memory_cache[audio_path] = mel
                return mel

        mel = self._compute_full_mel(audio_path)
        self._memory_cache[audio_path] = mel

        if self.cache_dir:
            cache_path = self._cache_path(audio_path)
            try:
                torch.save(mel, cache_path)
            except Exception:
                pass

        return mel

    def load_full_waveform(self, audio_path):
        audio_path = os.path.abspath(audio_path)
        if audio_path not in self._waveform_memory_cache:
            waveform = self._load_waveform(audio_path)
            mean = waveform.mean()
            std = waveform.std().clamp_min(1e-6)
            self._waveform_memory_cache[audio_path] = (waveform - mean) / std
        return self._waveform_memory_cache[audio_path]

    def crop_or_pad(self, mel, train=True):
        total_frames = mel.shape[-1]
        target = self.target_frames

        if total_frames >= target:
            if train:
                start = random.randint(0, total_frames - target)
            else:
                start = (total_frames - target) // 2
            return mel[..., start : start + target]

        pad = target - total_frames
        return F.pad(mel, (0, pad))

    def crop_or_pad_waveform(self, waveform, train=True):
        total_samples = waveform.shape[-1]
        target = self.waveform_target_samples

        if total_samples >= target:
            if train:
                start = random.randint(0, total_samples - target)
            else:
                start = (total_samples - target) // 2
            return waveform[..., start : start + target]

        pad = target - total_samples
        return F.pad(waveform, (0, pad))

    def load_fixed_mel(self, audio_path, train=True):
        mel = self.load_full_mel(audio_path)
        return self.crop_or_pad(mel, train=train)

    def load_fixed_waveform(self, audio_path, train=True):
        waveform = self.load_full_waveform(audio_path)
        return self.crop_or_pad_waveform(waveform, train=train)

    def missing_mel(self):
        return torch.zeros(1, self.n_mels, self.target_frames, dtype=torch.float32)

    def missing_waveform(self):
        return torch.zeros(1, self.waveform_target_samples, dtype=torch.float32)


class MultimodalFramesDataset(FramesDataset):
    def __init__(
        self,
        data_root,
        mask_root,
        split_file,
        audio_root,
        mode="train",
        audio_cache_dir=None,
        audio_dropout=0.15,
        sample_rate=16000,
        n_mels=80,
        audio_target_frames=400,
        **kwargs,
    ):
        self.audio_root = audio_root
        self.audio_dropout = audio_dropout
        self.audio_index = self._build_audio_index(audio_root)
        self.audio_extractor = AudioMelExtractor(
            sample_rate=sample_rate,
            n_mels=n_mels,
            target_frames=audio_target_frames,
            cache_dir=audio_cache_dir,
        )
        super().__init__(
            data_root=data_root,
            mask_root=mask_root,
            split_file=split_file,
            mode=mode,
            **kwargs,
        )
        self._print_audio_coverage()

    def _parse_split_file(self, split_file):
        data_list = []
        with open(split_file, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel_path, label = line.rsplit(maxsplit=1)
                video_path = os.path.join(self.data_root, rel_path)
                data_list.append((video_path, int(label)))
        return data_list

    def _build_audio_index(self, audio_root):
        audio_index = {}
        if not audio_root or not os.path.isdir(audio_root):
            return audio_index

        for class_name in os.listdir(audio_root):
            class_dir = os.path.join(audio_root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for filename in os.listdir(class_dir):
                if not filename.lower().endswith(".mp3"):
                    continue
                patient_name = normalize_patient_name(filename)
                # Modality association must not depend on the diagnostic class folder.
                audio_index.setdefault(patient_name, []).append(os.path.join(class_dir, filename))

        for paths in audio_index.values():
            paths.sort()
        return audio_index

    def _find_audio_paths(self, video_path):
        patient_name = normalize_patient_name(os.path.basename(video_path))
        return self.audio_index.get(patient_name, [])

    def _load_audio_for_video(self, video_path):
        paths = self._find_audio_paths(video_path)
        has_audio = bool(paths)

        if self.mode == "train" and has_audio and random.random() < self.audio_dropout:
            has_audio = False

        if not has_audio:
            return (
                self.audio_extractor.missing_mel(),
                self.audio_extractor.missing_waveform(),
                torch.tensor([0.0], dtype=torch.float32),
                "",
            )

        if self.mode == "train":
            audio_path = random.choice(paths)
            mel = self.audio_extractor.load_fixed_mel(audio_path, train=True)
            waveform = self.audio_extractor.load_fixed_waveform(audio_path, train=True)
            return mel, waveform, torch.tensor([1.0], dtype=torch.float32), audio_path

        mels = [self.audio_extractor.load_fixed_mel(path, train=False) for path in paths]
        mel = torch.stack(mels, dim=0).mean(dim=0)
        waveforms = [self.audio_extractor.load_fixed_waveform(path, train=False) for path in paths]
        waveform = torch.stack(waveforms, dim=0).mean(dim=0)
        return mel, waveform, torch.tensor([1.0], dtype=torch.float32), "|".join(paths)

    def _print_audio_coverage(self):
        matched = 0
        class_counts = {}
        for video_path, label in self.raw_data_list:
            class_name = class_name_from_path(video_path)
            has_audio = bool(self._find_audio_paths(video_path))
            matched += int(has_audio)
            class_counts.setdefault(class_name, [0, 0])
            class_counts[class_name][0] += 1
            class_counts[class_name][1] += int(has_audio)

        total = len(self.raw_data_list)
        print(f"Audio coverage: {matched}/{total} videos matched.")
        for class_name in sorted(class_counts):
            total_cls, matched_cls = class_counts[class_name]
            print(f"  {class_name}: {matched_cls}/{total_cls}")

    def _process_single_clip(self, frames_path, label, frame_indices_3d_32):
        item = super()._process_single_clip(frames_path, label, frame_indices_3d_32)
        audio_mel, audio_waveform, has_audio, audio_path = self._load_audio_for_video(frames_path)
        item["audio_mel"] = audio_mel
        item["audio_waveform"] = audio_waveform
        item["has_audio"] = has_audio
        item["audio_path"] = audio_path
        return item

    def __getitem__(self, idx):
        if self.mode == "train" or self.mode == "val":
            return super().__getitem__(idx)

        frames_path, label = self.raw_data_list[idx]
        frames_list = os.listdir(frames_path)
        total_frames = len(frames_list)
        all_indices = self._sample_frames_3d_32_dense(total_frames)

        all_input_3d = []
        all_mask_3d = []
        all_dist_feats = []

        for indices in all_indices:
            clip_data = super()._process_single_clip(frames_path, label, indices)
            all_input_3d.append(clip_data["input_3d_32"])
            all_mask_3d.append(clip_data["mask_3d_32"])
            all_dist_feats.append(clip_data["distance_features"])

        audio_mel, audio_waveform, has_audio, audio_path = self._load_audio_for_video(frames_path)
        n_clips = len(all_indices)

        return {
            "input_3d_32": torch.stack(all_input_3d),
            "mask_3d_32": torch.stack(all_mask_3d),
            "distance_features": torch.stack(all_dist_feats),
            "audio_mel": audio_mel.unsqueeze(0).repeat(n_clips, 1, 1, 1),
            "audio_waveform": audio_waveform.unsqueeze(0).repeat(n_clips, 1, 1),
            "has_audio": has_audio.unsqueeze(0).repeat(n_clips, 1),
            "label": torch.tensor(label, dtype=torch.long),
            "video_path": frames_path,
            "audio_path": audio_path,
        }






