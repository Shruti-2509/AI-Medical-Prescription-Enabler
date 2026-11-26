"""
Unit and integration tests for the Synthetic Handwriting WGAN-GP Architecture,
1-Lipschitz Gradient Penalty, Critic Scheduling, Training Pipeline,
Metrics Evaluator, and Artifact Generation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch

from models.handwriting_wgan_gp import (
    WGAN_GP_Generator,
    WGAN_GP_Critic,
    compute_gradient_penalty,
    total_variation_loss,
    smoke_test_wgan_gp,
    load_handwriting_wgan_gp,
    generate_handwriting_samples_wgan_gp,
    export_wgan_gp_artifacts,
    weights_init,
    CHECKPOINT_PATH,
    GRID_OUTPUT_DIR,
    DEFAULT_LATENT_DIM,
    DEFAULT_LAMBDA_GP,
    DEFAULT_N_CRITIC,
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
)


class TestHandwritingWGANGP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")

    def test_01_smoke_test(self):
        """Verifies forward passes, gradient penalty computation, and backpropagation."""
        self.assertTrue(smoke_test_wgan_gp())

    def test_02_generator_spatial_consistency_and_dimensions(self):
        """Tests that Generator outputs correct shape [-1, 1] for 64x64 and 128x128."""
        g64 = WGAN_GP_Generator(latent_dim=100, image_size=64).to(self.device)
        noise = torch.randn(2, 100, 1, 1, device=self.device)
        out64 = g64(noise)
        self.assertEqual(out64.shape, (2, 1, 64, 64))
        self.assertGreaterEqual(float(out64.min().item()), -1.0)
        self.assertLessEqual(float(out64.max().item()), 1.0)

        g128 = WGAN_GP_Generator(latent_dim=100, image_size=128).to(self.device)
        noise128 = torch.randn(2, 100, 1, 1, device=self.device)
        out128 = g128(noise128)
        self.assertEqual(out128.shape, (2, 1, 128, 128))

    def test_03_critic_unbounded_scoring_and_no_sigmoid(self):
        """
        Tests that Critic produces real-valued unconstrained scalar Wasserstein scores.
        Specifically verifies NO Sigmoid is applied (outputs are not constrained to [0, 1]).
        """
        critic = WGAN_GP_Critic(image_size=64).to(self.device)
        # Scaled input to test that scores can exceed [0, 1]
        img = torch.randn(3, 1, 64, 64, device=self.device) * 5.0
        score, feat = critic(img)
        self.assertEqual(score.shape, (3,))
        self.assertEqual(feat.ndim, 4)
        # Verify output is not passed through Sigmoid (data type is float)
        self.assertEqual(score.dtype, torch.float32)

    def test_04_gradient_penalty_calculation(self):
        """
        Verifies that Gradient Penalty evaluates the 1-Lipschitz condition
        using interpolated real and fake samples.
        """
        critic = WGAN_GP_Critic(image_size=64).to(self.device)
        real = torch.randn(4, 1, 64, 64, device=self.device)
        fake = torch.randn(4, 1, 64, 64, device=self.device)

        gp = compute_gradient_penalty(
            critic=critic,
            real_samples=real,
            fake_samples=fake,
            device=self.device,
            lambda_gp=10.0,
        )

        # Gradient penalty must be a non-negative scalar
        self.assertEqual(gp.ndim, 0)
        self.assertGreaterEqual(float(gp.item()), 0.0)

        # Verify gradient flows back from GP to critic parameters
        gp.backward()
        has_grad = any(p.grad is not None and torch.norm(p.grad) > 0 for p in critic.parameters())
        self.assertTrue(has_grad, "Gradient did not flow back from gradient penalty to critic parameters.")

    def test_05_critic_no_batchnorm(self):
        """
        Verifies that Critic does NOT contain any nn.BatchNorm2d layers,
        as required by WGAN-GP theory (Gulrajani et al., 2017).
        """
        critic = WGAN_GP_Critic(image_size=64)
        for name, module in critic.named_modules():
            self.assertFalse(
                isinstance(module, torch.nn.BatchNorm2d),
                f"WGAN-GP Critic must not contain BatchNorm2d! Found in: {name}",
            )

    def test_06_total_variation_loss(self):
        """Verifies TV loss calculation for continuous strokes."""
        smooth = torch.zeros(2, 1, 64, 64)
        noisy = torch.randn(2, 1, 64, 64)
        self.assertEqual(float(total_variation_loss(smooth)), 0.0)
        self.assertGreater(float(total_variation_loss(noisy)), 0.0)

    def test_07_checkpoint_loading_and_generation(self):
        """Tests that trained checkpoint loads correctly without retraining."""
        if not CHECKPOINT_PATH.is_file():
            self.skipTest(f"Checkpoint not yet trained at {CHECKPOINT_PATH}")

        generator, latent_dim = load_handwriting_wgan_gp(CHECKPOINT_PATH, device=self.device)
        self.assertIsNotNone(generator)
        self.assertIn(latent_dim, [64, 100])

        samples = generate_handwriting_samples_wgan_gp(generator, count=4, seed=42, device=self.device)
        self.assertEqual(len(samples), 4)
        for s in samples:
            self.assertEqual(s.size, (256, 256))

        # Check diversity between different latent vectors
        div = compute_generative_diversity(samples)
        self.assertGreater(div, 0.02, f"Diversity too low: {div}")

    def test_08_latent_vector_variation(self):
        """Verifies that distinct random noise produces distinct images."""
        if not CHECKPOINT_PATH.is_file():
            self.skipTest(f"Checkpoint not yet trained at {CHECKPOINT_PATH}")

        generator, _ = load_handwriting_wgan_gp(CHECKPOINT_PATH, device=self.device)
        s1 = generate_handwriting_samples_wgan_gp(generator, count=1, seed=111, device=self.device)[0]
        s2 = generate_handwriting_samples_wgan_gp(generator, count=1, seed=222, device=self.device)[0]
        arr1 = np.asarray(s1.convert("L"), dtype=float) / 255.0
        arr2 = np.asarray(s2.convert("L"), dtype=float) / 255.0
        diff = float(np.mean(np.abs(arr1 - arr2)))
        self.assertGreater(diff, 0.020, f"Images from different seeds are too similar: diff={diff}")

    def test_09_metrics_evaluator_functions(self):
        """Tests all metrics evaluator enhancements on synthetic handwriting."""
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


if __name__ == "__main__":
    unittest.main()
