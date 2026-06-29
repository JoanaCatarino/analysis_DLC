# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 11:13:45 2026

@author: JoanaCatarino
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

RESULTS_DIR = Path(
    r"L:\dmclab\Joana\PFC-Str_behavior_project\Analysis\out_dlc"
)

OUTDIR = RESULTS_DIR / "dlc_qc"
OUTDIR.mkdir(exist_ok=True)

LIKELIHOOD_CUTOFF = 0.70
JUMP_CUTOFF_PX = 30


# ============================================================
# FUNCTIONS
# ============================================================

def get_animal_day(h5_path):
    """
    Expected structure:
    out_dlc / animal / day / file.h5
    """
    day = h5_path.parent.name
    animal = h5_path.parent.parent.name
    return animal, day


def load_dlc_h5(h5_path):
    df = pd.read_hdf(h5_path)

    scorer = df.columns.get_level_values(0)[0]
    bodyparts = df.columns.get_level_values(1).unique().tolist()

    return df, scorer, bodyparts


def compute_qc_for_video(h5_path):
    df, scorer, bodyparts = load_dlc_h5(h5_path)

    animal, day = get_animal_day(h5_path)

    rows = []

    for bp in bodyparts:
        x = df[scorer][bp]["x"].to_numpy()
        y = df[scorer][bp]["y"].to_numpy()
        likelihood = df[scorer][bp]["likelihood"].to_numpy()

        dx = np.diff(x)
        dy = np.diff(y)
        jump = np.sqrt(dx**2 + dy**2)

        rows.append({
            "animal": animal,
            "day": day,
            "video": h5_path.stem,
            "bodypart": bp,
            "n_frames": len(df),
            "mean_likelihood": np.nanmean(likelihood),
            "median_likelihood": np.nanmedian(likelihood),
            f"percent_likelihood_below_{LIKELIHOOD_CUTOFF}": np.mean(likelihood < LIKELIHOOD_CUTOFF) * 100,
            "max_jump_px": np.nanmax(jump),
            f"percent_jumps_above_{JUMP_CUTOFF_PX}px": np.mean(jump > JUMP_CUTOFF_PX) * 100,
        })

    return pd.DataFrame(rows)


def plot_likelihoods(h5_path):
    df, scorer, bodyparts = load_dlc_h5(h5_path)

    animal, day = get_animal_day(h5_path)

    plt.figure(figsize=(12, 5))

    for bp in bodyparts:
        likelihood = df[scorer][bp]["likelihood"]
        plt.plot(likelihood, label=bp, alpha=0.8)

    plt.axhline(
        LIKELIHOOD_CUTOFF,
        linestyle="--",
        label=f"cutoff = {LIKELIHOOD_CUTOFF}"
    )

    plt.xlabel("Frame")
    plt.ylabel("Likelihood")
    plt.title(f"Likelihood over time\nAnimal {animal}, {day}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    save_name = f"{animal}_{day}_{h5_path.stem}_likelihoods.png"
    plt.savefig(OUTDIR / save_name, dpi=300)
    plt.close()


def plot_jumps(h5_path):
    df, scorer, bodyparts = load_dlc_h5(h5_path)

    animal, day = get_animal_day(h5_path)

    plt.figure(figsize=(12, 5))

    for bp in bodyparts:
        x = df[scorer][bp]["x"].to_numpy()
        y = df[scorer][bp]["y"].to_numpy()

        jump = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
        plt.plot(jump, label=bp, alpha=0.8)

    plt.axhline(
        JUMP_CUTOFF_PX,
        linestyle="--",
        label=f"jump cutoff = {JUMP_CUTOFF_PX}px"
    )

    plt.xlabel("Frame")
    plt.ylabel("Frame-to-frame jump size, pixels")
    plt.title(f"Tracking jumps over time\nAnimal {animal}, {day}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    save_name = f"{animal}_{day}_{h5_path.stem}_jumps.png"
    plt.savefig(OUTDIR / save_name, dpi=300)
    plt.close()


# ============================================================
# RUN QC
# ============================================================

all_h5_files = sorted(RESULTS_DIR.rglob("*.h5"))

print(f"Found {len(all_h5_files)} DLC .h5 files")

if len(all_h5_files) == 0:
    raise FileNotFoundError("No .h5 files found. Check RESULTS_DIR.")

all_qc = []

for h5_path in all_h5_files:
    print(f"Processing: {h5_path}")

    qc = compute_qc_for_video(h5_path)
    all_qc.append(qc)

    plot_likelihoods(h5_path)
    plot_jumps(h5_path)


summary = pd.concat(all_qc, ignore_index=True)

summary_path = OUTDIR / "dlc_qc_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nDone!")
print(f"Saved summary table to:")
print(summary_path)
print(f"\nSaved QC plots to:")
print(OUTDIR)