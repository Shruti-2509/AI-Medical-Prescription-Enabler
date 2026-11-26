"""
Generate high-resolution, publication-quality architecture diagrams
for all five models and the end-to-end AI Prescription Analyzer system.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle


OUTPUT_DIR = Path("evaluation/diagrams")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, subtext="", bg_color="#e0f2f1", border_color="#00695c", text_color="#004d40", fontsize=9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.2,
        zorder=3
    )
    ax.add_patch(box)
    if subtext:
        ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center", color=text_color, weight="bold", fontsize=fontsize, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtext, ha="center", va="center", color=text_color, fontsize=fontsize * 0.78, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, weight="bold", fontsize=fontsize, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#00695c", width=1.5, label=""):
    ax.annotate(
        "",
        xy=(x2, y2), xycoords="data",
        xytext=(x1, y1), textcoords="data",
        arrowprops=dict(arrowstyle="-|>", color=color, lw=width, mutation_scale=12),
        zorder=2
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="bottom", fontsize=7.5, color=color, weight="bold", zorder=4)


# 1. System Pipeline Architecture
def generate_system_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Module A banner
    mod_a_bg = FancyBboxPatch((0.01, 0.52), 0.98, 0.45, boxstyle="round,pad=0.01", facecolor="#f0fdfa", edgecolor="#99f6e4", lw=1)
    ax.add_patch(mod_a_bg)
    ax.text(0.025, 0.92, "MODULE A: CLINICAL PRESCRIPTION OCR & NLP SAFETY PIPELINE", color="#0f766e", weight="bold", fontsize=8.5)

    boxes_a = [
        (0.025, 0.58, 0.12, 0.26, "Input Scan", "PDF / JPG / PNG"),
        (0.175, 0.58, 0.13, 0.26, "CV Preprocess", "Bilateral + CLAHE"),
        (0.335, 0.58, 0.13, 0.26, "Segmentation", "Lines & Word Crops"),
        (0.495, 0.58, 0.13, 0.26, "TrOCR Vision", "ViT + RoBERTa"),
        (0.655, 0.58, 0.14, 0.26, "Human Gate", "Mandatory Verify"),
        (0.825, 0.58, 0.15, 0.26, "RAG & Safety", "WHO/BNF + DDI Matrix")
    ]
    for x, y, w, h, t, s in boxes_a:
        draw_box(ax, x, y, w, h, t, s, bg_color="#ccfbf1", border_color="#0d9488", text_color="#115e59")

    draw_arrow(ax, 0.145, 0.71, 0.175, 0.71)
    draw_arrow(ax, 0.305, 0.71, 0.335, 0.71)
    draw_arrow(ax, 0.465, 0.71, 0.495, 0.71)
    draw_arrow(ax, 0.625, 0.71, 0.655, 0.71)
    draw_arrow(ax, 0.795, 0.71, 0.825, 0.71)

    # Module B banner
    mod_b_bg = FancyBboxPatch((0.01, 0.03), 0.98, 0.45, boxstyle="round,pad=0.01", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1)
    ax.add_patch(mod_b_bg)
    ax.text(0.025, 0.43, "MODULE B: GENERATIVE AI HANDWRITING STUDIO (RxHandBD-ML 512x512)", color="#334155", weight="bold", fontsize=8.5)

    boxes_b = [
        (0.025, 0.08, 0.18, 0.28, "RxHandBD-ML", "4,463 Train / 1,115 Test"),
        (0.250, 0.08, 0.16, 0.28, "Skip-AE", "Sobel Edge Recovery"),
        (0.440, 0.08, 0.16, 0.28, "Sharper VAE", "EMA Latent Sampling"),
        (0.630, 0.08, 0.16, 0.28, "WGAN-GP", "1-Lipschitz Critic"),
        (0.820, 0.08, 0.16, 0.28, "DDPM Diffusion", "100-Step U-Net Reverse")
    ]
    draw_box(ax, boxes_b[0][0], boxes_b[0][1], boxes_b[0][2], boxes_b[0][3], boxes_b[0][4], boxes_b[0][5], bg_color="#e2e8f0", border_color="#64748b", text_color="#1e293b")
    for x, y, w, h, t, s in boxes_b[1:]:
        draw_box(ax, x, y, w, h, t, s, bg_color="#e0f2fe", border_color="#0284c7", text_color="#0369a1")

    draw_arrow(ax, 0.205, 0.22, 0.250, 0.22)
    draw_arrow(ax, 0.410, 0.22, 0.440, 0.22)
    draw_arrow(ax, 0.600, 0.22, 0.630, 0.22)
    draw_arrow(ax, 0.790, 0.22, 0.820, 0.22)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_system_pipeline.png", bbox_inches="tight")
    plt.close(fig)


# 2. TrOCR Architecture Diagram
def generate_trocr_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.02, 0.35, 0.14, 0.32, "Input Crop", "384x384x3 RGB", bg_color="#f1f5f9", border_color="#475569", text_color="#0f172a")
    draw_box(ax, 0.19, 0.35, 0.16, 0.32, "Patch Projection", "16x16 -> 576 tokens", bg_color="#e0e7ff", border_color="#4f46e5", text_color="#3730a3")
    draw_box(ax, 0.38, 0.25, 0.20, 0.52, "ViT Encoder (12L)", "12 Heads, d=768\nFFN dim=3072, GELU\nLayerNorm + Residuals", bg_color="#ede9fe", border_color="#7c3aed", text_color="#5b21b6")
    draw_box(ax, 0.61, 0.25, 0.21, 0.52, "RoBERTa Dec (12L)", "Masked Self-Attn\nCross-Attn (576x768)\n16 Heads, d=1024", bg_color="#fae8ff", border_color="#c026d3", text_color="#86198f")
    draw_box(ax, 0.85, 0.35, 0.13, 0.32, "Prediction", "Beam Search\nVocab: 50,265", bg_color="#dcfce7", border_color="#16a34a", text_color="#166534")

    draw_arrow(ax, 0.16, 0.51, 0.19, 0.51)
    draw_arrow(ax, 0.35, 0.51, 0.38, 0.51)
    draw_arrow(ax, 0.58, 0.51, 0.61, 0.51, label="Cross-Attn")
    draw_arrow(ax, 0.82, 0.51, 0.85, 0.51)

    ax.text(0.5, 0.88, "TrOCR VisionEncoderDecoder Architecture (ViT Base Encoder + RoBERTa Decoder)", ha="center", weight="bold", color="#1e293b", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_trocr_architecture.png", bbox_inches="tight")
    plt.close(fig)


# 3. Skip-Autoencoder Diagram
def generate_ae_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.02, 0.35, 0.12, 0.32, "Input x", "3 x H x W", bg_color="#f8fafc", border_color="#64748b", text_color="#0f172a")
    draw_box(ax, 0.16, 0.35, 0.11, 0.32, "Enc 1", "Conv 3->64\nstride=2", bg_color="#e0f2fe", border_color="#0284c7", text_color="#0369a1")
    draw_box(ax, 0.29, 0.35, 0.11, 0.32, "Enc 2", "Conv 64->128\nstride=2", bg_color="#bae6fd", border_color="#0284c7", text_color="#0369a1")
    draw_box(ax, 0.42, 0.35, 0.11, 0.32, "Enc 3", "Conv 128->256\nstride=2", bg_color="#7dd3fc", border_color="#0284c7", text_color="#0369a1")
    draw_box(ax, 0.55, 0.28, 0.08, 0.46, "Bottleneck", "1x1 Conv\n64 ch\n(H/8, W/8)", bg_color="#fef08a", border_color="#ca8a04", text_color="#854d0e")
    draw_box(ax, 0.65, 0.35, 0.11, 0.32, "Dec 3", "TransConv\n256->128", bg_color="#fed7aa", border_color="#ea580c", text_color="#9a3412")
    draw_box(ax, 0.78, 0.35, 0.11, 0.32, "Dec 2", "Concat E2\nTransConv->64", bg_color="#ffedd5", border_color="#ea580c", text_color="#9a3412")
    draw_box(ax, 0.91, 0.35, 0.08, 0.32, "Dec 1", "Concat E1\n-> 3 Sigmoid", bg_color="#dcfce7", border_color="#16a34a", text_color="#166534")

    # Flow arrows
    draw_arrow(ax, 0.14, 0.51, 0.16, 0.51)
    draw_arrow(ax, 0.27, 0.51, 0.29, 0.51)
    draw_arrow(ax, 0.40, 0.51, 0.42, 0.51)
    draw_arrow(ax, 0.53, 0.51, 0.55, 0.51)
    draw_arrow(ax, 0.63, 0.51, 0.65, 0.51)
    draw_arrow(ax, 0.76, 0.51, 0.78, 0.51)
    draw_arrow(ax, 0.89, 0.51, 0.91, 0.51)

    # Skip connections curves
    ax.annotate("", xy=(0.835, 0.67), xytext=(0.345, 0.67),
                arrowprops=dict(arrowstyle="-|>", color="#0284c7", lw=1.6, connectionstyle="arc3,rad=-0.38", mutation_scale=12))
    ax.text(0.59, 0.86, "Skip Connection 2 (128 ch)", color="#0284c7", fontsize=7.5, weight="bold", ha="center")

    ax.annotate("", xy=(0.95, 0.67), xytext=(0.215, 0.67),
                arrowprops=dict(arrowstyle="-|>", color="#0369a1", lw=1.6, connectionstyle="arc3,rad=-0.48", mutation_scale=12))
    ax.text(0.58, 0.96, "Skip Connection 1 (64 ch)", color="#0369a1", fontsize=7.5, weight="bold", ha="center")

    ax.text(0.5, 0.10, "Skip-Autoencoder Architecture (Multi-Scale Skips + Sobel Edge Loss: MSE 0.0031, PSNR 25.12 dB)", ha="center", weight="bold", color="#1e293b", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_skip_ae.png", bbox_inches="tight")
    plt.close(fig)


# 4. Sharper VAE Diagram
def generate_vae_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.02, 0.35, 0.12, 0.32, "Input Image", "1x256x256 Gray", bg_color="#f8fafc", border_color="#64748b", text_color="#0f172a")
    draw_box(ax, 0.17, 0.28, 0.18, 0.46, "VAE Encoder", "5x Strided Conv (1->512)\nGroupNorm(8) + LeakyReLU\n2x Residual Blocks (512)", bg_color="#ecfdf5", border_color="#10b981", text_color="#065f46")
    draw_box(ax, 0.38, 0.52, 0.13, 0.26, "Mean μ", "32 x 8 x 8", bg_color="#dbeafe", border_color="#3b82f6", text_color="#1e40af")
    draw_box(ax, 0.38, 0.22, 0.13, 0.26, "Log-Var log(σ²)", "32 x 8 x 8 (clamp)", bg_color="#dbeafe", border_color="#3b82f6", text_color="#1e40af")
    draw_box(ax, 0.54, 0.35, 0.13, 0.32, "Reparameterize", "z = μ + σ ⊙ ε\nε ~ N(0, I)", bg_color="#fef3c7", border_color="#f59e0b", text_color="#92400e")
    draw_box(ax, 0.70, 0.28, 0.18, 0.46, "VAE Decoder (EMA)", "1x1 Conv (32->512)\n5x UpBlocks + Residuals\nGroupNorm + Sigmoid", bg_color="#fdf2f8", border_color="#ec4899", text_color="#9d174d")
    draw_box(ax, 0.90, 0.35, 0.09, 0.32, "Output x_hat", "1x256x256", bg_color="#dcfce7", border_color="#16a34a", text_color="#166534")

    draw_arrow(ax, 0.14, 0.51, 0.17, 0.51)
    draw_arrow(ax, 0.35, 0.55, 0.38, 0.65)
    draw_arrow(ax, 0.35, 0.47, 0.38, 0.35)
    draw_arrow(ax, 0.51, 0.65, 0.54, 0.55)
    draw_arrow(ax, 0.51, 0.35, 0.54, 0.47)
    draw_arrow(ax, 0.67, 0.51, 0.70, 0.51)
    draw_arrow(ax, 0.88, 0.51, 0.90, 0.51)

    ax.text(0.5, 0.88, "Sharper Variational Autoencoder (ELBO = Reconstruction MSE + β KL Divergence)", ha="center", weight="bold", color="#1e293b", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_sharper_vae.png", bbox_inches="tight")
    plt.close(fig)


# 5. WGAN-GP Diagram
def generate_wgan_gp_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.02, 0.55, 0.14, 0.30, "Noise z ~ N(0, I)", "100-dim vector", bg_color="#f1f5f9", border_color="#64748b", text_color="#0f172a")
    draw_box(ax, 0.20, 0.52, 0.22, 0.36, "Generator G(z)", "FC -> 256x4x4\n4x Bilinear Up + Conv\nBatchNorm + Tanh -> 64x64", bg_color="#ecfeff", border_color="#06b6d4", text_color="#0e7490")
    draw_box(ax, 0.46, 0.55, 0.12, 0.30, "Fake G(z)", "64x64 Gray", bg_color="#cffafe", border_color="#06b6d4", text_color="#0e7490")

    draw_box(ax, 0.02, 0.15, 0.14, 0.30, "Real Crop x", "RxHandBD-ML", bg_color="#f1f5f9", border_color="#64748b", text_color="#0f172a")
    draw_box(ax, 0.20, 0.15, 0.22, 0.30, "Random Interp", "x_hat = ε x + (1-ε) G(z)\nε ~ U(0, 1)", bg_color="#fef3c7", border_color="#f59e0b", text_color="#92400e")

    draw_box(ax, 0.62, 0.32, 0.20, 0.42, "1-Lipschitz Critic D", "4x Conv (s=2) + InstanceNorm\nNo Sigmoid (Real-valued score)\nn_critic = 2 updates", bg_color="#fee2e2", border_color="#ef4444", text_color="#b91c1c")
    draw_box(ax, 0.85, 0.32, 0.14, 0.42, "Loss Objectives", "Wasserstein Dist\n+ 10.0 * GP:\n(||grad D||_2 - 1)²", bg_color="#fef2f2", border_color="#b91c1c", text_color="#7f1d1d")

    draw_arrow(ax, 0.16, 0.70, 0.20, 0.70)
    draw_arrow(ax, 0.42, 0.70, 0.46, 0.70)
    draw_arrow(ax, 0.58, 0.70, 0.62, 0.60)
    draw_arrow(ax, 0.16, 0.30, 0.20, 0.30)
    draw_arrow(ax, 0.42, 0.30, 0.62, 0.45)
    draw_arrow(ax, 0.82, 0.53, 0.85, 0.53)

    ax.text(0.5, 0.92, "Wasserstein GAN with Gradient Penalty (WGAN-GP Handwriting Synthesizer)", ha="center", weight="bold", color="#1e293b", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_wgan_gp.png", bbox_inches="tight")
    plt.close(fig)


# 6. DDPM Denoising Diffusion Diagram
def generate_ddpm_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.02, 0.55, 0.13, 0.32, "Clean Crop x_0", "Real Handwriting", bg_color="#f8fafc", border_color="#64748b", text_color="#0f172a")
    draw_box(ax, 0.20, 0.55, 0.18, 0.32, "Forward Diffusion", "q(x_t | x_0) Cosine Sched\nx_t = sqrt(a_bar)x_0 + sqrt(1-a_bar)ε", bg_color="#fef2f2", border_color="#ef4444", text_color="#991b1b")
    draw_box(ax, 0.42, 0.55, 0.14, 0.32, "Noisy x_t", "Timestep t in [1, 100]", bg_color="#fee2e2", border_color="#ef4444", text_color="#991b1b")

    draw_box(ax, 0.42, 0.12, 0.14, 0.30, "Time Embedding", "128-dim Sinusoidal\n+ 2-layer SiLU MLP", bg_color="#e0e7ff", border_color="#4f46e5", text_color="#3730a3")
    draw_box(ax, 0.61, 0.25, 0.22, 0.52, "Compact Residual U-Net", "3x Down (24, 48, 96 ch)\n2x Mid-block Residuals\n3x Up + Skip Concat\nPredicts added noise ε_θ", bg_color="#ede9fe", border_color="#7c3aed", text_color="#5b21b6")
    draw_box(ax, 0.86, 0.35, 0.12, 0.32, "Reverse Step", "x_{t-1} Langevin\nIterative Sampling", bg_color="#dcfce7", border_color="#16a34a", text_color="#166534")

    draw_arrow(ax, 0.15, 0.71, 0.20, 0.71)
    draw_arrow(ax, 0.38, 0.71, 0.42, 0.71)
    draw_arrow(ax, 0.56, 0.71, 0.61, 0.60)
    draw_arrow(ax, 0.56, 0.27, 0.61, 0.42)
    draw_arrow(ax, 0.83, 0.51, 0.86, 0.51)

    ax.text(0.5, 0.92, "Denoising Diffusion Probabilistic Model (DDPM 100-Step Cosine Schedule)", ha="center", weight="bold", color="#1e293b", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "diagram_ddpm_diffusion.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating publication architectural diagrams...")
    generate_system_pipeline()
    generate_trocr_diagram()
    generate_ae_diagram()
    generate_vae_diagram()
    generate_wgan_gp_diagram()
    generate_ddpm_diagram()
    print("All diagrams generated successfully in:", OUTPUT_DIR.resolve())
