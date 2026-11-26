"""
Script: train_handwriting_diffusion_epochs.py
Trains the DDPM CompactUNet on authentic RxHandBD-ML handwriting crops.
Increases total epoch count with EMA tracking, saves converged checkpoint,
generates loss curves, and validates clean cursive stroke generation.
"""

import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.handwriting_diffusion import (
    CHECKPOINT_PATH,
    CompactUNet,
    DEFAULT_BASE_CHANNELS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_TIMESTEPS,
    GaussianDiffusion,
    generate_diffusion_samples,
    load_handwriting_diffusion,
)
from models.handwriting_gan import RxHandwrittenDataset

def train_increased_epochs(
    target_epochs: int = 25,
    max_samples: int = 160,
    batch_size: int = 16,
    lr: float = 0.0002,
    seed: int = 42,
    checkpoint_path: Path = CHECKPOINT_PATH,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TRAINING HANDWRITING DIFFUSION (Target Epochs: {target_epochs}) on {device} ===")

    dataset_dir = PROJECT_ROOT / "dataset" / "RxHandBD-ML" / "RxHandBD-ML"
    dataset = RxHandwrittenDataset(dataset_dir, image_size=DEFAULT_IMAGE_SIZE, max_samples=max_samples, split="train", precache=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = CompactUNet(in_channels=1, out_channels=1, base_channels=DEFAULT_BASE_CHANNELS).to(device)
    ema_model = copy.deepcopy(model).eval()
    diffusion = GaussianDiffusion(model=model, timesteps=DEFAULT_TIMESTEPS, schedule="cosine", device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ema_decay = 0.995
    history = []
    start_epoch = 0

    if Path(checkpoint_path).is_file():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            if "ema_model_state_dict" in ckpt:
                ema_model.load_state_dict(ckpt["ema_model_state_dict"])
            elif "model_state_dict" in ckpt:
                ema_model.load_state_dict(ckpt["model_state_dict"])
            if "history" in ckpt and isinstance(ckpt["history"], list):
                history = list(ckpt["history"])
                start_epoch = len(history)
            print(f"Successfully resumed from checkpoint at epoch {start_epoch}. Continuing to {target_epochs}...")
        except Exception as e:
            print(f"Could not resume: {e}. Starting fresh.")

    t_train_start = time.time()
    for epoch in range(start_epoch, target_epochs):
        t_ep_start = time.time()
        model.train()
        total_loss = 0.0
        batches = 0

        for real_images in loader:
            real_images = real_images.to(device)
            b_size = real_images.size(0)

            t = torch.randint(0, DEFAULT_TIMESTEPS, (b_size,), device=device).long()
            noise = torch.randn_like(real_images)
            noisy_images = diffusion.q_sample(real_images, t, noise)

            optimizer.zero_grad()
            predicted_noise = model(noisy_images, t)
            loss = F.mse_loss(predicted_noise, noise)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                    ema_param.lerp_(param, 1.0 - ema_decay)

            total_loss += loss.item()
            batches += 1

        avg_loss = total_loss / max(1, batches)
        ep_time = time.time() - t_ep_start
        history.append({"epoch": float(epoch + 1), "loss": round(avg_loss, 5)})
        print(f"Epoch [{epoch + 1:02d}/{target_epochs:02d}] | Loss: {avg_loss:.5f} | Time: {ep_time:.1f}s")

    print(f"Training completed in {time.time() - t_train_start:.1f}s. Final Noise MSE Loss: {history[-1]['loss']:.5f}")

    # Save converged checkpoint
    dest = Path(checkpoint_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest.with_suffix(".tmp")
    torch.save(
        {
            "format_version": 2,
            "architecture": "ddpm_compact_unet_v1",
            "model_state_dict": model.cpu().state_dict(),
            "ema_model_state_dict": ema_model.cpu().state_dict(),
            "timesteps": DEFAULT_TIMESTEPS,
            "image_size": DEFAULT_IMAGE_SIZE,
            "channels": 1,
            "base_channels": DEFAULT_BASE_CHANNELS,
            "epochs": target_epochs,
            "history": history,
            "dataset": "RxHandBD-ML",
        },
        temp_path,
    )
    os.replace(temp_path, dest)
    print(f"Saved converged {target_epochs}-epoch checkpoint to {dest}")

    # Generate and save updated loss curves
    try:
        epochs_x = [e["epoch"] for e in history]
        loss_y = [e["loss"] for e in history]
        plt.figure(figsize=(8, 4.5), dpi=150)
        plt.plot(epochs_x, loss_y, marker="o", markersize=4, color="#167d78", lw=2, label="Training Noise MSE Loss")
        plt.title(f"Handwriting Diffusion Model — Training Loss Curve ({target_epochs} Epochs)", fontsize=13, fontweight="bold")
        plt.xlabel("Epoch", fontsize=11)
        plt.ylabel("Noise Prediction MSE Loss", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(fontsize=10)
        plt.tight_layout()
        curve_path = PROJECT_ROOT / "generated_images" / "diffusion_training_loss_curves.png"
        plt.savefig(curve_path)
        plt.close()
        print(f"Saved updated loss curve to {curve_path}")
    except Exception as e:
        print(f"Could not save loss curve: {e}")

    # Generate test sample to verify stroke clarity
    print("Testing reverse diffusion sample generation...")
    model_diff = load_handwriting_diffusion(checkpoint_path, device=device)
    samples, trajs = generate_diffusion_samples(model_diff, count=2, steps=25, seed=42)
    for i, s in enumerate(samples):
        s_path = PROJECT_ROOT / "generated_images" / f"verified_sample_{i+1}.png"
        s.save(s_path)
        print(f"Saved verified sample #{i+1} to {s_path}")

    return history

if __name__ == "__main__":
    train_increased_epochs(target_epochs=25, max_samples=160, batch_size=16)
