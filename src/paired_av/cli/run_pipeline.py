"""Run audio training, fusion training, and optional evaluation in sequence."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _run(module: str, arguments: list[str]) -> None:
    command = [sys.executable, "-m", module, *arguments]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main(args) -> None:
    audio_dir = Path(args.audio_output).resolve()
    fusion_dir = Path(args.fusion_output).resolve()
    amp = ["--amp"] if args.amp else ["--no-amp"]
    audio_local = ["--local-files-only"] if args.local_files_only else []
    fusion_local = (
        ["--audio-local-files-only", "--decoder-local-files-only"]
        if args.local_files_only
        else []
    )

    _run(
        "paired_av.cli.train_audio",
        [
            "--save-dir", str(audio_dir),
            "--epochs", str(args.audio_epochs),
            *audio_local,
            *amp,
        ],
    )
    audio_checkpoint = audio_dir / "best_audio_model.pth"
    _run(
        "paired_av.cli.train_fusion",
        [
            "--stage", "all",
            "--audio-checkpoint", str(audio_checkpoint),
            "--save-dir", str(fusion_dir),
            "--feature-cache-dir", str(fusion_dir / "feature_cache"),
            "--epochs", str(args.fusion_epochs),
            "--online-epochs", str(args.online_epochs),
            *fusion_local,
            *amp,
        ],
    )
    if args.evaluate:
        _run(
            "paired_av.cli.evaluate_audio",
            ["--model-path", str(audio_checkpoint), *audio_local, *amp],
        )
        _run(
            "paired_av.cli.evaluate_fusion",
            [
                "--checkpoint-dir", str(fusion_dir),
                "--audio-checkpoint", str(audio_checkpoint),
                *fusion_local,
                *amp,
            ],
        )


def build_argparser():
    parser = argparse.ArgumentParser(description="Run the paired audio-visual training pipeline.")
    parser.add_argument("--audio-output", default=str(PROJECT_ROOT / "outputs" / "audio"))
    parser.add_argument("--fusion-output", default=str(PROJECT_ROOT / "outputs" / "fusion"))
    parser.add_argument("--audio-epochs", type=int, default=40)
    parser.add_argument("--fusion-epochs", type=int, default=60)
    parser.add_argument("--online-epochs", type=int, default=8)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser


if __name__ == "__main__":
    main(build_argparser().parse_args())



