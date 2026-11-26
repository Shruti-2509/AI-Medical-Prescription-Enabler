"""
Unit and integration tests for the Synthetic Handwriting DCGAN Architecture,
Training Pipeline, Metrics Evaluator, and Artifact Generation.
"""

import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch

from models.handwriting_gan import (
    Generator,
    Discriminator,
    RxHandwrittenDataset,
    compute_bounded_diversity_loss,
    total_variation_loss,
    smoke_test_gan,
    load_handwriting_gan,
    generate_handwriting_samples,
    export_gan_artifacts,
    weights_init,
    CHECKPOINT_PATH,
    GRID_OUTPUT_DIR,
    DEFAULT_LATENT_DIM,
)
from models.metrics_evaluator import (
    compute_generative_diversity,
    compute_pairwise_ssim,
    compute_fid,
    compute_sharpness,
    compute_contrast,
    compute_foreground_coverage,
    compute_nearest_neighbor_distance,
    evaluate_pixel_intensity_distribution,
    evaluate_generative_handwriting_benchmark,
    detect_generation_failure,
    METRIC_LIMITATIONS,
)


class TestHandwritingGAN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")

    def test_01_smoke_test(self):
        """Verifies forward, loss and backward passes."""
        self.assertTrue(smoke_test_gan())

    def test_02_generator_spatial_consistency_and_dimensions(self):
        """Tests that Generator outputs correct shape [-1, 1] for 64x64 and 128x128."""
        g64 = Generator(latent_dim=100, image_size=64).to(self.device)
        noise = torch.randn(2, 100, 1, 1, device=self.device)
        out64 = g64(noise)
        self.assertEqual(out64.shape, (2, 1, 64, 64))
        self.assertGreaterEqual(float(out64.min().item()), -1.0)
        self.assertLessEqual(float(out64.max().item()), 1.0)

        g128 = Generator(latent_dim=100, image_size=128).to(self.device)
        noise128 = torch.randn(2, 100, 1, 1, device=self.device)
        out128 = g128(noise128)
        self.assertEqual(out128.shape, (2, 1, 128, 128))

    def test_03_discriminator_scoring(self):
        """Tests that Discriminator returns score [B] and intermediate features."""
        d = Discriminator(image_size=64).to(self.device)
        img = torch.randn(3, 1, 64, 64, device=self.device)
        score, feat = d(img)
        self.assertEqual(score.shape, (3,))
        self.assertEqual(feat.ndim, 4)

    def test_04_bounded_diversity_loss(self):
        """Verifies that bounded diversity objective activates only when below target."""
        # Case A: Identical images (complete mode collapse) -> penalty > 0
        identical = torch.ones(4, 1, 64, 64)
        pen_collapse = compute_bounded_diversity_loss(identical, target_diversity=0.075)
        self.assertGreater(float(pen_collapse), 0.05)

        # Case B: Highly varied images -> penalty == 0
        varied = torch.randn(4, 1, 64, 64)
        pen_varied = compute_bounded_diversity_loss(varied, target_diversity=0.02)
        self.assertEqual(float(pen_varied), 0.0)

    def test_05_total_variation_loss(self):
        """Verifies TV loss calculation."""
        smooth = torch.zeros(2, 1, 64, 64)
        noisy = torch.randn(2, 1, 64, 64)
        self.assertEqual(float(total_variation_loss(smooth)), 0.0)
        self.assertGreater(float(total_variation_loss(noisy)), 0.0)

    def test_06_checkpoint_loading_and_generation(self):
        """Tests that trained checkpoint loads correctly without retraining."""
        self.assertTrue(CHECKPOINT_PATH.is_file(), f"Missing checkpoint: {CHECKPOINT_PATH}")
        generator, latent_dim = load_handwriting_gan(CHECKPOINT_PATH, device=self.device)
        self.assertIsNotNone(generator)
        self.assertIn(latent_dim, [64, 100])

        samples = generate_handwriting_samples(generator, count=4, seed=42, device=self.device)
        self.assertEqual(len(samples), 4)
        for s in samples:
            self.assertEqual(s.size, (256, 256))

        # Check diversity between different latent vectors
        div = compute_generative_diversity(samples)
        self.assertGreater(div, 0.03, f"Diversity too low: {div}")

    def test_07_latent_vector_variation(self):
        """Verifies that distinct random noise produces distinct images."""
        generator, _ = load_handwriting_gan(CHECKPOINT_PATH, device=self.device)
        s1 = generate_handwriting_samples(generator, count=1, seed=111, device=self.device)[0]
        s2 = generate_handwriting_samples(generator, count=1, seed=222, device=self.device)[0]
        arr1 = np.asarray(s1.convert("L"), dtype=float) / 255.0
        arr2 = np.asarray(s2.convert("L"), dtype=float) / 255.0
        diff = float(np.mean(np.abs(arr1 - arr2)))
        self.assertGreater(diff, 0.020, f"Images from different seeds are too similar: diff={diff}")

    def test_08_metrics_evaluator_functions(self):
        """Tests all metrics evaluator enhancements."""
        # Create 4 synthetic test images
        imgs = [Image.fromarray(np.random.randint(180, 255, (64, 64), dtype=np.uint8)) for _ in range(4)]
        reals = [Image.fromarray(np.random.randint(170, 250, (64, 64), dtype=np.uint8)) for _ in range(4)]

        pw_ssim = compute_pairwise_ssim(imgs)
        self.assertIsInstance(pw_ssim, float)
        self.assertGreaterEqual(pw_ssim, 0.0)
        self.assertLessEqual(pw_ssim, 1.0)

        fid = compute_fid(reals, imgs)
        self.assertIsInstance(fid, float)
        self.assertGreaterEqual(fid, 0.0)

        dist = evaluate_pixel_intensity_distribution(imgs)
        self.assertIn("paper_bg_mean", dist)
        self.assertIn("ink_peak_depth", dist)

        bench = evaluate_generative_handwriting_benchmark(imgs, reals)
        self.assertEqual(bench["sample_count"], 4)
        self.assertIn("metric_limitations", bench)
        for metric_key in ["FID", "Pairwise_SSIM", "L1_Diversity", "Laplacian_Sharpness", "Nearest_Neighbor"]:
            self.assertIn(metric_key, bench["metric_limitations"])

    def test_09_export_artifacts(self):
        """Tests full 16-sample artifact generation, banner presence, and JSON export."""
        res = export_gan_artifacts(count=16, seed=42)
        grid_16 = Path(res["16_sample_grid"])
        self.assertTrue(grid_16.is_file(), f"Missing grid file: {grid_16}")

        with Image.open(grid_16) as img:
            self.assertEqual(img.size, (1024, 1064))

        self.assertEqual(len(res["individual_samples"]), 16)
        for p in res["individual_samples"]:
            self.assertTrue(Path(p).is_file())

        metrics_file = GRID_OUTPUT_DIR / "gan_evaluation_metrics.json"
        self.assertTrue(metrics_file.is_file())
        with open(metrics_file, "r") as f:
            data = json.load(f)
        self.assertEqual(data["sample_count"], 16)
        self.assertFalse(data["is_failure"])


if __name__ == "__main__":
    unittest.main()
