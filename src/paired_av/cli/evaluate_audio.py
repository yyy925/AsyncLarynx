"""Evaluate one or more pathology-aware audio checkpoints."""

from pathlib import Path

from paired_av.engine import audio_evaluation
from paired_av.models.audio_encoder import load_pathology_audio_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[3]
audio_evaluation.load_audio_checkpoint_auto = load_pathology_audio_checkpoint


def build_argparser():
    parser = audio_evaluation.build_argparser()
    parser.description = "Evaluate pathology-aware WavLM-ECAPA audio checkpoints."
    parser.set_defaults(
        audio_root=str(PROJECT_ROOT / "data" / "audio"),
        test_split_file=str(PROJECT_ROOT / "splits" / "test.txt"),
        checkpoint_dir=str(PROJECT_ROOT / "outputs" / "audio"),
        save_dir=str(PROJECT_ROOT / "outputs" / "audio_evaluation"),
    )
    return parser


def main() -> None:
    audio_evaluation.test(build_argparser().parse_args())


if __name__ == "__main__":
    main()



