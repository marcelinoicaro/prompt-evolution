"""Generate publication-ready Phase 2 PNG (300 DPI) and SVG figures from results/summary_v2.json.

Usage:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/generate_charts_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_V1 = REPO_ROOT / "results" / "summary.json"
RESULTS_V2 = REPO_ROOT / "results" / "summary_v2.json"
OUT_DIR = REPO_ROOT / "docs" / "figures"

# Colorblind-safe editorial palette matching Phase 1
SLATE = "#64748B"
DARK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
SKY = "#0284C7"
INDIGO = "#4F46E5"
CORAL = "#DC2626"
CORAL_LIGHT = "#FEE2E2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def save_both(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_data() -> tuple[dict, dict]:
    if not RESULTS_V1.exists():
        raise FileNotFoundError(f"Missing {RESULTS_V1}")
    if not RESULTS_V2.exists():
        raise FileNotFoundError(f"Missing {RESULTS_V2}. Run scripts/export_public_results_v2.py first.")
    return (
        json.loads(RESULTS_V1.read_text(encoding="utf-8")),
        json.loads(RESULTS_V2.read_text(encoding="utf-8")),
    )


def make_fig5_variance_best_of_k(v1: dict, v2: dict) -> None:
    """Figure 5: Exp 2.1 variance decomposition & offline Best-of-K selection."""
    e21 = v2["exp_2_1_variance"]
    fa = e21["factor_a_rewrite_stochasticity"]
    fb = e21["factor_b_error_sampling"]
    base_en = v1["test_1x"]["en"]["baseline"]["metrics"]["accuracy"] * 100

    fa_pts = [r["test_acc"] * 100 for tag, r in fa["runs"].items() if tag != "fixed8_t0"]
    fb_pts = [r["test_acc"] * 100 for r in fb["runs"].values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.22)

    # Left panel: Variance decomposition
    rng = np.random.default_rng(7)
    xs_a = np.zeros(len(fa_pts)) + rng.uniform(-0.11, 0.11, size=len(fa_pts))
    xs_b = np.ones(len(fb_pts)) + rng.uniform(-0.11, 0.11, size=len(fb_pts))

    ax1.axhline(base_en, color=SLATE, linestyle=":", linewidth=1.3, label=f"Baseline A ({base_en:.2f}%)", zorder=1)
    ax1.scatter(xs_a, fa_pts, color=TEAL, edgecolor="white", s=64, linewidth=0.9, alpha=0.9, zorder=4)
    ax1.scatter(xs_b, fb_pts, color=AMBER, edgecolor="white", s=64, linewidth=0.9, alpha=0.9, zorder=4)

    # Mean ± SD error bars
    ax1.errorbar(
        [0, 1],
        [fa["mean_test_acc"] * 100, fb["mean_test_acc"] * 100],
        yerr=[fa["sd_test_acc"] * 100, fb["sd_test_acc"] * 100],
        fmt="D",
        color=DARK,
        ecolor=DARK,
        elinewidth=2.0,
        capsize=7,
        markersize=7,
        zorder=5,
        label="Mean ± 1 SD (N = 10)",
    )

    ax1.text(
        0,
        82.2,
        f"Mean {fa['mean_test_acc']*100:.2f}%\nSD = {fa['sd_test_acc']*100:.2f} pp",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "lw": 0.8},
    )
    ax1.text(
        1,
        82.2,
        f"Mean {fb['mean_test_acc']*100:.2f}%\nSD = {fb['sd_test_acc']*100:.2f} pp",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": AMBER_LIGHT, "edgecolor": AMBER, "lw": 0.8},
    )
    ax1.annotate(
        f"{e21['variance_ratio_b_over_a']:.2f}× larger variance\nfrom error selection",
        xy=(0.95, 76.62),
        xytext=(0.12, 75.85),
        fontsize=8.4,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": CORAL_LIGHT, "edgecolor": CORAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(
        ["Factor A: Rewrite noise\n(fixed 8 errors, temp=0.5)", "Factor B: Error sample\n(resampled 8 errors, temp=0.0)"],
        fontsize=8.8,
    )
    ax1.set_xlim(-0.48, 1.48)
    ax1.set_ylim(74.2, 84.3)
    ax1.set_ylabel("Unseen test.csv Accuracy (%, n = 479)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Variance Decomposition (EN, N = 10 each)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    # Right panel: Best-of-K simulation
    ks = [1, 3, 5]
    bk_a = [e21["best_of_k_factor_a"][f"k={k}"]["mean_test_acc"] * 100 for k in ks]
    bk_a_sd = [e21["best_of_k_factor_a"][f"k={k}"]["std_test_acc"] * 100 for k in ks]
    bk_b = [e21["best_of_k_factor_b"][f"k={k}"]["mean_test_acc"] * 100 for k in ks]
    bk_b_sd = [e21["best_of_k_factor_b"][f"k={k}"]["std_test_acc"] * 100 for k in ks]
    bk_c = [e21["best_of_k_combined"][f"k={k}"]["mean_test_acc"] * 100 for k in ks]

    ax2.plot(ks, bk_a, marker="o", lw=2.4, markersize=7, color=TEAL, label="Factor A (fixed 8 errors)", zorder=4)
    ax2.fill_between(ks, np.array(bk_a) - np.array(bk_a_sd), np.array(bk_a) + np.array(bk_a_sd), color=TEAL, alpha=0.12)

    ax2.plot(ks, bk_c, marker="s", lw=2.0, markersize=6, linestyle="--", color=INDIGO, label="Combined pool (20 runs)", zorder=3)

    ax2.plot(ks, bk_b, marker="^", lw=2.4, markersize=7.5, color=AMBER, label="Factor B (different error subsets)", zorder=4)
    ax2.fill_between(ks, np.array(bk_b) - np.array(bk_b_sd), np.array(bk_b) + np.array(bk_b_sd), color=AMBER, alpha=0.12)

    for k, ya, yb in zip(ks, bk_a, bk_b):
        ax2.text(k, ya + 0.25, f"{ya:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
        ax2.text(k, yb - 0.35, f"{yb:.2f}%", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#92400E")

    ax2.annotate(
        "Validation overfitting:\n120 rows pick outlier\n(90.8% val -> 76.6% test)",
        xy=(5, bk_b[-1]),
        xytext=(3.15, 76.15),
        fontsize=8.2,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": CORAL_LIGHT, "edgecolor": CORAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax2.set_xticks(ks)
    ax2.set_xticklabels(["K = 1\n(random)", "K = 3\n(best on val)", "K = 5\n(best on val)"], fontsize=8.8)
    ax2.set_xlim(0.6, 5.4)
    ax2.set_ylim(75.5, 82.4)
    ax2.set_ylabel("Expected test.csv Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Offline Best-of-K Selection on validation.csv (n = 120)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.1)

    fig.suptitle(
        "Which 8 Errors You Pick Matters 2.5× More Than Rewrite Noise — and Small Validation Sets Can Overfit",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    save_both(fig, "fig5_variance_best_of_k")


def make_fig6_self_reflect_and_portability(v1: dict, v2: dict) -> None:
    """Figure 6: Exp 2.2 self-reflection and Exp 2.3 cross-model portability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3))
    fig.subplots_adjust(wspace=0.18)

    # Panel A: Exp 2.2 Self-Reflection
    langs = ["en", "pt"]
    x = np.arange(len(langs))
    w = 0.25

    base_vals = [v1["test_1x"][lg]["baseline"]["metrics"]["accuracy"] * 100 for lg in langs]
    hd_seeds = [[v1["arm_d_one_shot"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    sr_seeds = [[v2["exp_2_2_self_reflect"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    hd_means = [float(np.mean(s)) for s in hd_seeds]
    sr_means = [float(np.mean(s)) for s in sr_seeds]

    b1 = ax1.bar(x - w, base_vals, width=w, color=SLATE, label="Baseline A (manual)", zorder=3)
    b2 = ax1.bar(x, hd_means, width=w, color=SKY, label="Arm D (gemini-helium optimizer)", zorder=3)
    b3 = ax1.bar(x + w, sr_means, width=w, color=TEAL, label="Arm D Self-Reflect (gemini-3.8-flash)", zorder=3)

    for i in range(2):
        offsets = [-0.06, 0.0, 0.06]
        ax1.scatter([x[i] + o for o in offsets], hd_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)
        ax1.scatter([x[i] + w + o for o in offsets], sr_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)

    for bar, val in zip(b1, base_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    for idx, (bar, val) in enumerate(zip(b2, hd_means)):
        top = max(val, max(hd_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SKY)
    for idx, (bar, val) in enumerate(zip(b3, sr_means)):
        top = max(val, max(sr_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)

    ax1.annotate(
        "+2.23 pp vs Helium\n95% CI [+0.97, +3.55]\n(s43 peak: 82.88%)",
        xy=(0 + w, 82.88),
        xytext=(0.35, 84.3),
        fontsize=8.1,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["English (EN)", "Brazilian Portuguese (PT-BR)"], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Official test.csv Accuracy (%, n = 479)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(70, 87.2)
    ax1.set_title("A. Exp 2.2: Self-Reflection vs. Stronger Optimizer", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    # Panel B: Exp 2.3 Cross-Model Portability
    e23 = v2["exp_2_3_model_swap"]
    groups = ["EN\nFlash", "EN\nHelium*", "PT-BR\nFlash", "PT-BR\nHelium*"]
    xg = np.arange(len(groups))
    wg = 0.34

    g_base = [
        v1["test_1x"]["en"]["baseline"]["metrics"]["accuracy"] * 100,
        e23["en"]["baseline"]["accuracy"] * 100,
        v1["test_1x"]["pt"]["baseline"]["metrics"]["accuracy"] * 100,
        e23["pt"]["baseline"]["accuracy"] * 100,
    ]
    g_d = [
        hd_means[0],
        e23["en"]["summary"]["mean_test_acc"] * 100,
        hd_means[1],
        e23["pt"]["summary"]["mean_test_acc"] * 100,
    ]
    g_d_seeds = [
        hd_seeds[0],
        [e23["en"]["arm_d"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")],
        hd_seeds[1],
        [e23["pt"]["arm_d"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")],
    ]

    ax2.bar(xg - wg / 2, g_base, width=wg, color=SLATE, label="Baseline A", zorder=3)
    ax2.bar(xg + wg / 2, g_d, width=wg, color=INDIGO, label="Flash Arm D prompts (unchanged)", zorder=3)

    for i in range(4):
        offsets = [-0.07, 0.0, 0.07]
        ax2.scatter([xg[i] + wg / 2 + o for o in offsets], g_d_seeds[i], color="white", edgecolor=DARK, s=28, lw=1.0, zorder=5)
        delta = round(g_d[i] - g_base[i], 2)
        top = max(g_d[i], max(g_d_seeds[i]))
        ax2.text(xg[i] - wg / 2, g_base[i] + 0.35, f"{g_base[i]:.2f}%", ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")
        ax2.text(xg[i] + wg / 2, top + 0.45, f"{g_d[i]:.2f}%\n(+{delta:.2f} pp)", ha="center", va="bottom", fontsize=7.8, color=INDIGO, fontweight="bold")

    ax2.axvline(1.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(70, 87.2)
    ax2.set_title("B. Exp 2.3: Portability to gemini-helium (MINIMAL)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    fig.suptitle(
        "No Separate Stronger Optimizer Needed — and Reflected Prompts Transfer Unchanged Across Models",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        "*Helium evaluated with thinking_level=MINIMAL on the exact Arm D prompts originally generated for gemini-3.8-flash. White dots show seeds 42, 43, 44.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
        style="italic",
    )
    save_both(fig, "fig6_self_reflect_and_portability")


def make_fig7_dirty_vs_clean_labels(v1: dict, v2: dict) -> None:
    """Figure 7: Exp 2.4 dirty vs clean labels on untouched official test.csv."""
    e24 = v2["exp_2_4_dirty_labels"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.32)

    # Panel A: Accuracy comparison EN & PT-BR
    langs = ["en", "pt"]
    x = np.arange(len(langs))
    w = 0.25

    base_vals = [v1["test_1x"][lg]["baseline"]["metrics"]["accuracy"] * 100 for lg in langs]
    dirty_seeds = [[e24[lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    clean_seeds = [[v1["arm_d_one_shot"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    dirty_means = [float(np.mean(s)) for s in dirty_seeds]
    clean_means = [float(np.mean(s)) for s in clean_seeds]

    b1 = ax1.bar(x - w, base_vals, width=w, color=SLATE, label="Baseline A (no reflection)", zorder=3)
    b2 = ax1.bar(x, dirty_means, width=w, color=CORAL, label="Arm D on unreviewed draft labels", zorder=3)
    b3 = ax1.bar(x + w, clean_means, width=w, color=TEAL, label="Arm D on cleaned labels (47 swaps)", zorder=3)

    for i in range(2):
        offsets = [-0.06, 0.0, 0.06]
        ax1.scatter([x[i] + o for o in offsets], dirty_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)
        ax1.scatter([x[i] + w + o for o in offsets], clean_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)

    for bar, val in zip(b1, base_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for idx, (bar, val) in enumerate(zip(b2, dirty_means)):
        top = max(val, max(dirty_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.35, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=CORAL)
    for idx, (bar, val) in enumerate(zip(b3, clean_means)):
        top = max(val, max(clean_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.35, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)

    # Significance brackets Clean vs Dirty
    for idx, txt in ((0, "+3.06 pp\n[+1.32, +4.87]"), (1, "+2.85 pp\n[+1.46, +4.31]")):
        y_br = 81.9
        ax1.plot([x[idx], x[idx], x[idx] + w, x[idx] + w], [y_br - 0.35, y_br, y_br, y_br - 0.35], color=DARK, lw=1.1)
        ax1.text(x[idx] + w / 2, y_br + 0.2, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["English (EN)", "Brazilian Portuguese (PT-BR)"], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Official test.csv Accuracy (%, n = 479)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(70, 84.8)
    ax1.set_title("A. Official test.csv Accuracy (Untouched Labels)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    # Panel B: Top EN boundary confusion pairs (Dirty vs Clean)
    dirty_map = {(r["true"], r["pred"]): r["mean_errors_per_seed"] for r in e24["en"]["top_error_pairs_dirty_arm_d"]}
    clean_map = {(r["true"], r["pred"]): r["mean_errors_per_seed"] for r in e24["en"]["top_error_pairs_clean_arm_d"]}

    pairs = [
        ("beneficiary_not_allowed", "failed_transfer", "beneficiary_not_allowed\n→ failed_transfer"),
        ("top_up_reverted", "top_up_failed", "top_up_reverted\n→ top_up_failed"),
        ("reverted_card_payment?", "declined_card_payment", "reverted_card_payment?\n→ declined_card_payment"),
        ("declined_transfer", "declined_card_payment", "declined_transfer\n→ declined_card_payment"),
        ("pending_transfer", "transfer_timing", "pending_transfer\n→ transfer_timing"),
        ("transfer_not_received_by_recipient", "pending_transfer", "transfer_not_received\n→ pending_transfer"),
    ]
    pairs.reverse()
    y = np.arange(len(pairs))
    h = 0.36
    d_vals = [dirty_map.get((t, p), 0.0) for t, p, _ in pairs]
    c_vals = [clean_map.get((t, p), 0.0) for t, p, _ in pairs]

    ax2.barh(y + h / 2, d_vals, height=h, color=CORAL, alpha=0.88, label="Dirty Arm D (mean errors/seed)", zorder=3)
    ax2.barh(y - h / 2, c_vals, height=h, color=TEAL, alpha=0.88, label="Clean Arm D (mean errors/seed)", zorder=3)

    for yi, dv, cv in zip(y, d_vals, c_vals):
        ax2.text(dv + 0.25, yi + h / 2, f"{dv:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=CORAL)
        ax2.text(cv + 0.25, yi - h / 2, f"{cv:.1f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, _, lbl in pairs], fontsize=8.1)
    ax2.set_xlabel("Mean Misclassifications per Seed on EN test.csv", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 18.2)
    ax2.set_title("B. Where Dirty Labels Hurt Most (EN Boundary Pairs)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    fig.suptitle(
        "Garbage In, Zero Gain: Unreviewed Labels Erased Reflection's Lift Even on the Untouched Test Set",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    save_both(fig, "fig7_dirty_vs_clean_labels")


def make_fig8_abstention_routing_cost(v2: dict) -> None:
    """Figure 8: Exp 2.5 selective accuracy vs coverage and operational routing costs."""
    e25 = v2["exp_2_5_abstention"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(wspace=0.22)

    # Panel A: Coverage vs Selective Accuracy (arrow from Baseline -> Arm D)
    pts = [
        ("EN high-conf", e25["en"]["baseline"]["policy_high_conf_only"], e25["en"]["arm_d_mean"]["policy_high_conf_only"], TEAL, "o"),
        ("PT high-conf", e25["pt"]["baseline"]["policy_high_conf_only"], e25["pt"]["arm_d_mean"]["policy_high_conf_only"], INDIGO, "s"),
        ("EN should_esc", e25["en"]["baseline"]["policy_should_escalate"], e25["en"]["arm_d_mean"]["policy_should_escalate"], SKY, "^"),
        ("PT should_esc", e25["pt"]["baseline"]["policy_should_escalate"], e25["pt"]["arm_d_mean"]["policy_should_escalate"], AMBER, "D"),
    ]

    for lbl, b_pol, d_pol, col, mk in pts:
        bx, by = b_pol["coverage"] * 100, b_pol["selective_accuracy"] * 100
        dx, dy = d_pol["coverage"] * 100, d_pol["selective_accuracy"] * 100
        ax1.scatter([bx], [by], color="white", edgecolor=col, s=85, marker=mk, lw=2.0, zorder=4)
        ax1.scatter([dx], [dy], color=col, edgecolor=DARK, s=95, marker=mk, lw=1.0, zorder=5, label=lbl)
        ax1.annotate(
            "",
            xy=(dx, dy),
            xytext=(bx, by),
            arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.3", "color": col, "lw": 1.8},
            zorder=3,
        )

    ax1.text(74.3, 86.30, "EN high-conf\n74.9% cov | 86.0% acc", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)
    ax1.text(81.0, 85.35, "PT high-conf\n79.4% cov | 85.0% acc", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INDIGO)
    ax1.text(83.2, 82.90, "EN should_esc", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=SKY)
    ax1.text(88.2, 82.85, "PT should_esc", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#92400E")

    ax1.text(
        71.2,
        77.6,
        "Hollow = Baseline A\nFilled = Arm D (3-seed mean)\nArrows move UP & RIGHT\n(more coverage AND higher accuracy)",
        fontsize=8.0,
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.9},
    )

    ax1.set_xlim(70.5, 91.5)
    ax1.set_ylim(77.0, 88.2)
    ax1.set_xlabel("Automation Coverage (% Auto-Routed)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Selective Accuracy on Auto-Routed Tickets (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Coverage vs. Selective Accuracy (No Trade-Off)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    # Panel B: Expected Routing Cost per Ticket (3x and 5x error penalty)
    cats = ["EN\n(3× err)", "EN\n(5× err)", "PT-BR\n(3× err)", "PT-BR\n(5× err)"]
    xc = np.arange(len(cats))
    wc = 0.26

    forced_base = [
        e25["en"]["baseline"]["forced_routing_costs"]["cost_err_3x"],
        e25["en"]["baseline"]["forced_routing_costs"]["cost_err_5x"],
        e25["pt"]["baseline"]["forced_routing_costs"]["cost_err_3x"],
        e25["pt"]["baseline"]["forced_routing_costs"]["cost_err_5x"],
    ]
    cal_base = [
        e25["en"]["baseline"]["policy_high_conf_only"]["cost_err_3x"],
        e25["en"]["baseline"]["policy_high_conf_only"]["cost_err_5x"],
        e25["pt"]["baseline"]["policy_high_conf_only"]["cost_err_3x"],
        e25["pt"]["baseline"]["policy_high_conf_only"]["cost_err_5x"],
    ]
    cal_d = [
        e25["en"]["arm_d_mean"]["policy_high_conf_only"]["cost_err_3x"],
        e25["en"]["arm_d_mean"]["policy_high_conf_only"]["cost_err_5x"],
        e25["pt"]["arm_d_mean"]["policy_high_conf_only"]["cost_err_3x"],
        e25["pt"]["arm_d_mean"]["policy_high_conf_only"]["cost_err_5x"],
    ]

    ax2.bar(xc - wc, forced_base, width=wc, color="#94A3B8", label="Baseline A (forced, no abstention)", zorder=3)
    ax2.bar(xc, cal_base, width=wc, color=AMBER, label="Baseline A (high-conf abstention)", zorder=3)
    ax2.bar(xc + wc, cal_d, width=wc, color=TEAL, label="Arm D (high-conf abstention)", zorder=3)

    for i in range(4):
        pct_vs_forced = (1.0 - cal_d[i] / forced_base[i]) * 100
        ax2.text(xc[i] - wc, forced_base[i] + 0.02, f"{forced_base[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")
        ax2.text(xc[i], cal_base[i] + 0.02, f"{cal_base[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#92400E", fontweight="bold")
        ax2.text(xc[i] + wc, cal_d[i] + 0.02, f"{cal_d[i]:.2f}\n(−{pct_vs_forced:.0f}%)", ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold")

    ax2.axvline(1.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Expected Operational Cost per Ticket (lower is better)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 1.62)
    ax2.set_title("B. Expected Cost (Escalation = 1.0, Wrong Route = 3× / 5×)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    fig.suptitle(
        "With Abstention Enabled, Reflection Raises Both Coverage and Accuracy — Cutting Routing Cost by 23–36%",
        fontsize=12.1,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        "Among escalated tickets under high-conf-only, Arm D includes the true intent in top-2 candidates 80.5% (EN) and 79.1% (PT-BR) of the time.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
        style="italic",
    )
    save_both(fig, "fig8_abstention_routing_cost")


def main() -> None:
    v1, v2 = load_data()
    make_fig5_variance_best_of_k(v1, v2)
    make_fig6_self_reflect_and_portability(v1, v2)
    make_fig7_dirty_vs_clean_labels(v1, v2)
    make_fig8_abstention_routing_cost(v2)
    print(f"Generated 4 Phase 2 figures (PNG + SVG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
