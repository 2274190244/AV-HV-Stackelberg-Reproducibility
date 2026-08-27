#!/usr/bin/env python3
"""Deterministically assemble the final two multi-panel manuscript figures."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis" / "publication_figures"
OUT = ROOT / "analysis" / "manuscript_results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("SOURCE_DATE_EPOCH", "1785196800")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assemble_vertical(stem: str, top: str, bottom: str) -> list[dict[str, object]]:
    """Assemble the exact vertical two-panel layout embedded in the manuscript."""

    sources = [SOURCE / f"{top}.png", SOURCE / f"{bottom}.png"]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)

    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"

    target_width = 2200
    top_margin = 50
    panel_gap = 120
    resized = []
    for path in sources:
        image = Image.open(path).convert("RGB")
        target_height = int(image.height * target_width / image.width)
        resized.append(image.resize((target_width, target_height), Image.Resampling.LANCZOS))

    bottom_y = top_margin + resized[0].height + panel_gap
    canvas = Image.new("RGB", (target_width, bottom_y + resized[1].height), "white")
    canvas.paste(resized[0], (0, top_margin))
    canvas.paste(resized[1], (0, bottom_y))

    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSerif-Bold.ttf"
    font = ImageFont.truetype(str(font_path), 34)
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), "(a)", font=font, fill="black")
    draw.text((10, bottom_y - 45), "(b)", font=font, fill="black")
    canvas.save(png, format="PNG", compress_level=6)

    fig = plt.figure(figsize=(target_width / 300.0, canvas.height / 300.0), dpi=300)
    axis = fig.add_axes((0, 0, 1, 1))
    axis.imshow(canvas)
    axis.set_axis_off()
    fig.savefig(pdf, metadata={"Creator": "AV-HV reproducibility release", "CreationDate": None, "ModDate": None})
    plt.close(fig)

    rows = []
    for panel, path in zip(("a", "b"), sources):
        rows.append({
            "figure_stem": stem,
            "panel": panel,
            "source_file": path.relative_to(ROOT).as_posix(),
            "source_sha256": sha256(path),
            "output_png": png.relative_to(ROOT).as_posix(),
            "output_png_sha256": sha256(png),
            "output_pdf": pdf.relative_to(ROOT).as_posix(),
            "output_pdf_sha256": sha256(pdf),
        })
    return rows


def build_figure9() -> list[dict[str, object]]:
    noise_path = SOURCE / "source_data" / "figure_r4_observation_noise.csv"
    mismatch_path = SOURCE / "source_data" / "figure_r5_mismatch_effects.csv"
    noise = pd.read_csv(noise_path)
    mismatch = pd.read_csv(mismatch_path)

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8))
    noise_specs = [
        (axes[0, 0], "completion", "BU completion (%)", 100.0),
        (axes[0, 1], "prediction_error", "BU prediction error (%)", 100.0),
        (axes[1, 0], "learning_joint_gain", "Mean true-state probability gain", 1.0),
        (axes[1, 1], "policy_change", "BU-FB final-action change (%)", 100.0),
    ]
    colours = {0.0: "#1f77b4", 0.25: "#e6862d", 0.5: "#3a9d5d", 1.0: "#d9534f"}
    for ax, metric, title, scale in noise_specs:
        data = noise[noise.metric == metric]
        for sigma in (0.0, 0.25, 0.5, 1.0):
            values = data[data.sigma == sigma].value.to_numpy(dtype=float) * scale
            offsets = np.linspace(-0.025, 0.025, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(np.full(len(values), sigma) + offsets, values, s=18, alpha=0.65, color=colours[sigma])
            median = float(np.median(values))
            q1, q3 = np.quantile(values, [0.25, 0.75])
            ax.errorbar(sigma, median, yerr=[[median - q1], [q3 - median]], fmt="o", capsize=3, color=colours[sigma])
        ax.set_title(title)
        ax.set_xlabel("Observation-noise SD, sigma (m/s²)")
        ax.grid(alpha=0.18)

    variants = [
        ("mismatch_attenuated", "Attenuated\n(vs baseline)"),
        ("mismatch_amplified", "Amplified\n(vs baseline)"),
        ("mismatch_adverse", "Adverse\n(vs baseline)"),
        ("joint_noise050_mismatch_adverse", "Noise + adverse\n(vs adverse)"),
    ]
    for ax, column, title in [
        (axes[0, 2], "completion_delta_pp", "BU completion difference"),
        (axes[1, 2], "margin_violation_delta_pp", "BU rear-margin violation difference"),
    ]:
        ax.axvline(0, color="#555555", linewidth=0.8)
        for i, (variant_id, _) in enumerate(variants):
            values = mismatch[mismatch.variant_id == variant_id][column].to_numpy(dtype=float)
            jitter = np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else np.array([0.0])
            ax.scatter(values, np.full(len(values), i) + jitter, s=18, alpha=0.60, color="#2878b5")
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.hlines(i, q1, q3, linewidth=3, color="#d9534f")
            ax.plot(median, i, marker="o", markersize=5, color="#d9534f")
        ax.set_title(title)
        ax.set_xlabel("Matched-reference difference (percentage points)")
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([label for _, label in variants])
        ax.grid(axis="x", alpha=0.18)
        ax.invert_yaxis()

    fig.text(0.34, 0.985, "(a) Interval-mean observation-noise robustness", ha="center", va="top", fontsize=12, fontweight="bold")
    fig.text(0.835, 0.985, "(b) Planner-execution mismatch with matched references", ha="center", va="top", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.2, h_pad=1.8)

    stem = "figure_9_observation_noise_and_mismatch"
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", metadata={"Software": "matplotlib"})
    fig.savefig(pdf, bbox_inches="tight", metadata={"Creator": "AV-HV reproducibility release", "CreationDate": None, "ModDate": None})
    plt.close(fig)

    rows = []
    for panel, path in (("a", noise_path), ("b", mismatch_path)):
        rows.append({
            "figure_stem": stem,
            "panel": panel,
            "source_file": path.relative_to(ROOT).as_posix(),
            "source_sha256": sha256(path),
            "output_png": png.relative_to(ROOT).as_posix(),
            "output_png_sha256": sha256(png),
            "output_pdf": pdf.relative_to(ROOT).as_posix(),
            "output_pdf_sha256": sha256(pdf),
        })
    return rows


def main() -> None:
    rows = []
    rows.extend(build_figure9())
    rows.extend(assemble_vertical(
        "figure_10_waiting_and_design_robustness",
        "figure_r6_waiting_interaction",
        "figure_r8_design_robustness",
    ))
    pd.DataFrame(rows).to_csv(OUT / "final_figure_assembly_manifest.csv", index=False, lineterminator="\n")
    print(f"Wrote final manuscript figures to {OUT}")


if __name__ == "__main__":
    main()
