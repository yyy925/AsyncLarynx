import unittest

import torch

from paired_av.models.semantic_fusion import PairedAudioVisualFusion


class FusionSmokeTest(unittest.TestCase):
    def test_forward_and_compact_checkpoint(self):
        model = PairedAudioVisualFusion(
            video_input_dim=521,
            audio_input_dim=192,
            decoder_backend="transformer",
            tiny_hidden_size=64,
            tiny_layers=1,
            resampler_layers=1,
            num_video_queries=6,
            num_audio_queries=6,
        )
        batch_size = 2
        output = model(
            video_tokens=torch.randn(batch_size, 5, 521),
            video_valid=torch.ones(batch_size, 5, dtype=torch.bool),
            audio_tokens=torch.randn(batch_size, 4, 192),
            audio_valid=torch.ones(batch_size, 4, dtype=torch.bool),
            video_base_logits=torch.randn(batch_size, 3),
            audio_base_logits=torch.randn(batch_size, 3),
            has_video=torch.ones(batch_size),
            has_audio=torch.ones(batch_size),
        )
        self.assertEqual(tuple(output["logits"].shape), (batch_size, 3))
        self.assertEqual(output["video_resampled_tokens"].shape[1], 6)
        self.assertEqual(output["audio_resampled_tokens"].shape[1], 6)
        self.assertTrue(model.compact_state_dict())


if __name__ == "__main__":
    unittest.main()

