import tempfile
import unittest
from pathlib import Path

import torch

from paired_av.engine import fusion_evaluation, fusion_training


class CommandLineContractTest(unittest.TestCase):
    def test_fusion_parsers_use_repository_output_directories(self):
        train_args = fusion_training.build_argparser().parse_args([])
        test_args = fusion_evaluation.build_argparser().parse_args([])
        self.assertTrue(Path(train_args.save_dir).as_posix().endswith("outputs/fusion"))
        self.assertTrue(
            Path(test_args.checkpoint_dir).as_posix().endswith("outputs/fusion")
        )
        self.assertTrue(Path(test_args.save_dir).as_posix().endswith("outputs/evaluation"))

    def test_historical_v15_checkpoint_label_is_supported(self):
        payload = {
            "model_variant": "pathology_audio_qwen_fusion_v15",
            "compact_state_dict": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pth"
            torch.save(payload, path)
            loaded_for_training = fusion_training.load_fusion_checkpoint(path)
            loaded_for_evaluation = fusion_evaluation.load_checkpoint(path)
        self.assertEqual(loaded_for_training["model_variant"], payload["model_variant"])
        self.assertEqual(loaded_for_evaluation["model_variant"], payload["model_variant"])


if __name__ == "__main__":
    unittest.main()
