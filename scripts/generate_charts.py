"""Generate publication-ready PNG (300 DPI) and SVG figures from results/summary.json.

Usage:
    MPLCONFIGDIR=/tmp/mpl python3 scripts/generate_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = REPO_ROOT / "results" / "summary.json"
OUT_DIR = REPO_ROOT / "docs" / "figures"

# Colorblind-safe editorial palette
SLATE = "#64748B"
DARK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
INDIGO = "#4F46E5"
INDIGO_LIGHT = "#E0E7FF"
CORAL = "#DC2626"
CORAL_LIGHT = "#FEE2E2"
BLUE = "#1D4ED8"
BLUE_LIGHT = "#DBEAFE"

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


def load_summary() -> dict:
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Missing {RESULTS_FILE}. Run scripts/export_public_results.py first.")
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str = "#F8FAFC",
    edgecolor: str = "#94A3B8",
    title_color: str = DARK,
    lw: float = 1.4,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.70,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        body,
        ha="center",
        va="center",
        fontsize=8.6,
        color=MUTED,
        linespacing=1.35,
        zorder=3,
    )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    *,
    color: str = "#475569",
    rad: float = 0.0,
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.35",
            "color": color,
            "lw": 1.5,
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=4,
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=5,
        )


def make_fig1_architecture() -> None:
    """Figure 1: Secure minimal Google Cloud + local evolution loop architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.02,
        0.96,
        "Prompt Evolution Architecture on Google Cloud Vertex AI",
        fontsize=14.5,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="top",
    )
    ax.text(
        0.02,
        0.915,
        "Keyless ADC authentication, strict dataset isolation, and two-layer budget protection (minimal Terraform setup)",
        fontsize=9.6,
        color=MUTED,
        ha="left",
        va="top",
    )

    # Left container: Local Runner
    local_bg = mpatches.FancyBboxPatch(
        (0.02, 0.08),
        0.54,
        0.79,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(local_bg)
    ax.text(
        0.04,
        0.845,
        "Local Python Runner (src/prompt_evolution/)",
        fontsize=9.5,
        fontweight="bold",
        color="#334155",
    )

    # Right container: Google Cloud Project
    gcp_bg = mpatches.FancyBboxPatch(
        (0.61, 0.08),
        0.37,
        0.79,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F0F9FF",
        edgecolor="#7DD3FC",
        linewidth=1.3,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(gcp_bg)
    ax.text(
        0.63,
        0.845,
        "Google Cloud Project (Terraform Managed)",
        fontsize=9.5,
        fontweight="bold",
        color=BLUE,
    )

    # Local boxes
    draw_box(
        ax,
        0.045,
        0.62,
        0.23,
        0.18,
        "1. Prompt Genome",
        "4 blocks: role, instructions,\nexamples, output_format\n(labels injected at runtime)",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        title_color=TEAL,
    )
    draw_box(
        ax,
        0.305,
        0.62,
        0.23,
        0.18,
        "2. Optimization Arms",
        "B: blind GA | C: reflective GA\nD: 1-shot reflection (no GA)\nFitness = acc - 0.025*(chars/1k)",
        facecolor=AMBER_LIGHT,
        edgecolor=AMBER,
        title_color="#92400E",
    )
    draw_box(
        ax,
        0.045,
        0.35,
        0.23,
        0.19,
        "Strict Dataset Splits",
        "evolution.csv (120, 2x60 folds)\nvalidation.csv (120, selection)\ntest.csv (479, --allow-test guard)",
        facecolor="#FFFFFF",
        edgecolor="#64748B",
    )
    draw_box(
        ax,
        0.305,
        0.35,
        0.23,
        0.19,
        "Cache & Hard Cap",
        "eval_cache.jsonl (0 dup spend)\nspend_ledger.jsonl (hard stop)\nApprox. equal budget (B ≈ C)",
        facecolor=CORAL_LIGHT,
        edgecolor=CORAL,
        title_color="#991B1B",
    )
    draw_box(
        ax,
        0.045,
        0.12,
        0.49,
        0.15,
        "Audit Logs & Paired Statistics (runs/*.json)",
        "Exact model version, prompts, diagnoses, tokens (in/out/thoughts),\nWilson 95% CI, exact McNemar p-value & paired bootstrap",
        facecolor="#FFFFFF",
        edgecolor="#94A3B8",
    )

    # GCP boxes
    draw_box(
        ax,
        0.64,
        0.60,
        0.31,
        0.20,
        "Vertex AI (location=global)",
        "Classifier: gemini-3.8-flash\n(temp=0.0, thinking=LOW, JSON enum)\nOptimizer: gemini-helium (JSON blocks)",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        title_color=BLUE,
    )
    draw_box(
        ax,
        0.64,
        0.35,
        0.31,
        0.18,
        "Keyless IAM & ADC Auth",
        "google-genai SDK (vertexai=True)\nLeast-privilege SA: roles/aiplatform.user\nZero API keys • Zero SA JSON keys",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        title_color="#065F46",
    )
    draw_box(
        ax,
        0.64,
        0.12,
        0.31,
        0.16,
        "Cloud Billing Budget Alert",
        "Scoped to Vertex AI API only\nAlerts at 50% / 80% / 100% + forecast\n(Second layer behind local hard cap)",
        facecolor=INDIGO_LIGHT,
        edgecolor=INDIGO,
        title_color="#3730A3",
    )

    # Arrows
    arrow(ax, 0.275, 0.71, 0.305, 0.71)
    arrow(ax, 0.16, 0.54, 0.16, 0.62)
    arrow(ax, 0.42, 0.62, 0.42, 0.54)
    arrow(ax, 0.535, 0.71, 0.64, 0.71, "HTTPS\n(ADC)", color=BLUE, lx=0.585, ly=0.755)
    arrow(ax, 0.64, 0.65, 0.535, 0.46, "tokens +\nlabels", color=TEAL, rad=-0.12, lx=0.585, ly=0.535)
    arrow(ax, 0.795, 0.53, 0.795, 0.60, color="#059669")
    arrow(ax, 0.42, 0.35, 0.42, 0.27, color="#475569")

    ax.text(
        0.02,
        0.03,
        "Security posture: .env, terraform.tfvars, *.tfstate*, and runs/ are gitignored; zero personal project IDs or secrets in committed files.",
        fontsize=8.2,
        color=MUTED,
        style="italic",
    )

    save_both(fig, "fig1_architecture")


def make_fig2_test_comparison(summary: dict) -> None:
    """Figure 2: Official test.csv accuracy across Arms A, B, C, D, cross-language & 5x scale."""
    en = summary["test_1x"]["en"]
    pt = summary["test_1x"]["pt"]
    arm_d = summary["arm_d_one_shot"]
    cross = summary["cross_language_test"]
    s5 = summary["scale_5x_en_s42"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.0, 5.5),
        sharey=True,
        gridspec_kw={"width_ratios": [7, 5]},
    )
    fig.subplots_adjust(wspace=0.09)

    # Panel A: English test.csv
    en_labels = [
        "Baseline\n(manual)",
        "Blind 1×\n(3 seeds)",
        "Refl. GA 1×\n(3 seeds)",
        "Arm D\n1-shot\n(3 seeds)",
        "Blind 5×\n(s42)",
        "Refl. GA 5×\n(s42)",
        "PT→EN\n(from s42)",
    ]
    en_blind_seeds = [en["blind"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    en_refl_seeds = [en["reflective"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    en_d_seeds = [arm_d["en"]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    en_vals = [
        en["baseline"]["metrics"]["accuracy"] * 100,
        float(np.mean(en_blind_seeds)),
        float(np.mean(en_refl_seeds)),
        float(np.mean(en_d_seeds)),
        s5["blind"]["test_metrics"]["accuracy"] * 100,
        s5["reflective"]["test_metrics"]["accuracy"] * 100,
        cross["pt_to_en"]["accuracy"] * 100,
    ]
    en_seed_tops = {1: max(en_blind_seeds), 2: max(en_refl_seeds), 3: max(en_d_seeds)}
    en_colors = [SLATE, AMBER, TEAL, "#0284C7", "#B45309", "#0D9488", INDIGO]
    x1 = np.arange(len(en_labels))
    bars1 = ax1.bar(x1, en_vals, width=0.58, color=en_colors, edgecolor="none", zorder=3)

    for idx, seeds in ((1, en_blind_seeds), (2, en_refl_seeds), (3, en_d_seeds)):
        offsets = [-0.14, 0.0, 0.14]
        ax1.scatter(
            [idx + o for o in offsets],
            seeds,
            color="white",
            edgecolor=DARK,
            s=34,
            linewidth=1.2,
            zorder=5,
            label="Individual seeds (42, 43, 44)" if idx == 1 else None,
        )

    for idx, (bar, val) in enumerate(zip(bars1, en_vals)):
        label_y = max(val, en_seed_tops.get(idx, val)) + 0.55
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
        )

    ax1.plot([4, 4, 5, 5], [81.6, 82.2, 82.2, 81.6], color=DARK, lw=1.1)
    ax1.text(4.5, 82.45, "+4.59 pp (p = 0.0013)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=TEAL)

    ax1.set_title("English — Official test.csv (n = 479)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(en_labels, fontsize=8.3)
    ax1.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(68, 85.2)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.axhline(en_vals[0], color=SLATE, linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.1)

    # Panel B: Portuguese test.csv
    pt_labels = [
        "Baseline\n(manual)",
        "Blind 1×\n(3 seeds)",
        "Refl. GA 1×\n(3 seeds)",
        "Arm D\n1-shot\n(3 seeds)",
        "EN→PT\n(from s42)",
    ]
    pt_blind_seeds = [pt["blind"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    pt_refl_seeds = [pt["reflective"][s]["metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    pt_d_seeds = [arm_d["pt"]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")]
    pt_vals = [
        pt["baseline"]["metrics"]["accuracy"] * 100,
        float(np.mean(pt_blind_seeds)),
        float(np.mean(pt_refl_seeds)),
        float(np.mean(pt_d_seeds)),
        cross["en_to_pt"]["accuracy"] * 100,
    ]
    pt_seed_tops = {1: max(pt_blind_seeds), 2: max(pt_refl_seeds), 3: max(pt_d_seeds)}
    pt_colors = [SLATE, AMBER, TEAL, "#0284C7", INDIGO]
    x2 = np.arange(len(pt_labels))
    bars2 = ax2.bar(x2, pt_vals, width=0.56, color=pt_colors, edgecolor="none", zorder=3)

    for idx, seeds in ((1, pt_blind_seeds), (2, pt_refl_seeds), (3, pt_d_seeds)):
        offsets = [-0.14, 0.0, 0.14]
        ax2.scatter(
            [idx + o for o in offsets],
            seeds,
            color="white",
            edgecolor=DARK,
            s=34,
            linewidth=1.2,
            zorder=5,
        )

    for idx, (bar, val) in enumerate(zip(bars2, pt_vals)):
        label_y = max(val, pt_seed_tops.get(idx, val)) + 0.55
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=DARK,
        )

    ax2.plot([1, 1, 2, 2], [81.6, 82.2, 82.2, 81.6], color=DARK, lw=1.1)
    ax2.text(
        1.5,
        82.45,
        "+4.38 pp (p ≤ 0.0026)",
        ha="center",
        va="bottom",
        fontsize=8.1,
        fontweight="bold",
        color=TEAL,
    )

    ax2.set_title("Brazilian Portuguese — Official test.csv (n = 479)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pt_labels, fontsize=8.3)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.axhline(pt_vals[0], color=SLATE, linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)

    fig.suptitle(
        "Reflection Drives the Gain — and One-Shot Reflection (Arm D) Matches Full Evolution on Average",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        "Classifier: gemini-3.8-flash (temp=0.0, thinking=LOW) | Optimizer: gemini-helium | White dots show seeds 42, 43, 44; Arm D uses 23–30× fewer optimization tokens (20–27× lower cost, excl. val) than Arm C.",
        ha="center",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )

    save_both(fig, "fig2_test_comparison")


def make_fig3_learning_curve_5x(summary: dict) -> None:
    """Figure 3: 5x Scale validation accuracy vs fair tokens spent (EN, seed=42, pop=12)."""
    s5 = summary["scale_5x_en_s42"]
    rb = s5["blind"]
    rc = s5["reflective"]

    b_tok = [pt["fair_total_tokens"] / 1e6 for pt in rb["validation_curve"]]
    b_val = [pt["val_accuracy"] * 100 for pt in rb["validation_curve"]]
    c_tok = [pt["fair_total_tokens"] / 1e6 for pt in rc["validation_curve"]]
    c_val = [pt["val_accuracy"] * 100 for pt in rc["validation_curve"]]
    base_val = summary["baseline_validation"]["en"]["metrics"]["accuracy"] * 100

    fig, ax = plt.subplots(figsize=(10.2, 5.2))

    # Baseline reference line
    ax.axhline(
        base_val,
        color=SLATE,
        linestyle="--",
        linewidth=1.4,
        label=f"Hand-written Baseline ({base_val:.2f}% val | 74.95% test)",
        zorder=2,
    )

    # Shaded ROI sweet spot
    ax.axvspan(0.35, 0.90, color=TEAL_LIGHT, alpha=0.35, zorder=1)
    ax.text(
        0.625,
        90.0,
        "ROI sweet spot\n(Gen 1 jump)",
        ha="center",
        va="center",
        fontsize=8.4,
        color=TEAL,
        fontweight="bold",
    )

    # Blind trajectory
    ax.plot(
        b_tok,
        b_val,
        color=AMBER,
        marker="s",
        markersize=6.5,
        linewidth=2.2,
        label="Arm B: Blind Evolution 5× (11 gens, pop=12 → 74.74% test)",
        zorder=4,
    )
    # Final selected blind prompt (top-3 finalist on val)
    b_sel_val = rb["selected_prompt"]["val_accuracy"] * 100
    ax.scatter([b_tok[-1]], [b_sel_val], color=AMBER, edgecolor=DARK, s=75, marker="D", zorder=6)

    # Reflective trajectory
    ax.plot(
        c_tok,
        c_val,
        color=TEAL,
        marker="o",
        markersize=7.0,
        linewidth=2.5,
        label="Arm C: Reflective Evolution 5× (8 gens, pop=12 → 79.33% test)",
        zorder=5,
    )
    # Final selected reflective prompt (top-3 finalist on val: 95.83%)
    c_sel_val = rc["selected_prompt"]["val_accuracy"] * 100
    ax.scatter([c_tok[-1]], [c_sel_val], color=TEAL, edgecolor=DARK, s=95, marker="*", zorder=6)

    # Annotations
    ax.annotate(
        "Gen 0 shared start\n(85.00% val, 612 chars)",
        xy=(b_tok[0], b_val[0]),
        xytext=(0.48, 82.0),
        fontsize=8.4,
        color=MUTED,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
    )
    ax.annotate(
        "Gen 1 reflective leap:\n94.17% val (100% evo)\nat 0.78M tokens",
        xy=(c_tok[1], c_val[1]),
        xytext=(1.15, 95.4),
        fontsize=8.7,
        fontweight="bold",
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3},
    )
    ax.annotate(
        f"Final selected winner:\n{c_sel_val:.2f}% val → 79.33% test\n(p = 0.0013 vs Blind)",
        xy=(c_tok[-1], c_sel_val),
        xytext=(2.62, 96.4),
        fontsize=8.6,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
    )
    ax.annotate(
        f"Stalled for 11 generations in 612-char local optimum\nFinal winner: {b_sel_val:.2f}% val → 74.74% test",
        xy=(b_tok[6], b_val[6]),
        xytext=(1.55, 81.8),
        fontsize=8.5,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": AMBER_LIGHT, "edgecolor": AMBER, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )

    ax.set_title(
        "5× Scale Stress Test (EN, seed=42): Validation Accuracy vs. Fair Tokens Spent",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Fair Cumulative Budget (Millions of Tokens: Classifier + Optimizer)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Validation Accuracy (%, n = 120)", fontsize=10, fontweight="bold")
    ax.set_xlim(0.15, 4.05)
    ax.set_ylim(80.5, 99.0)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.52), frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.4)

    save_both(fig, "fig3_learning_curve_5x")


def make_fig4_per_class_f1(summary: dict) -> None:
    """Figure 4: Per-class F1 dumbbell chart on unseen EN test.csv (Baseline vs 5x Reflective)."""
    b_pc = summary["test_1x"]["en"]["baseline"]["metrics"]["per_class"]
    r_pc = summary["scale_5x_en_s42"]["reflective"]["test_metrics"]["per_class"]

    rows = []
    for intent in b_pc:
        bf1 = b_pc[intent]["f1"]
        rf1 = r_pc[intent]["f1"]
        rows.append((intent, bf1, rf1, rf1 - bf1))
    rows.sort(key=lambda r: r[3])  # largest gain at top

    labels = [r[0] for r in rows]
    b_vals = [r[1] for r in rows]
    r_vals = [r[2] for r in rows]
    deltas = [r[3] for r in rows]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    for yi, bv, rv, dv in zip(y, b_vals, r_vals, deltas):
        col = TEAL if dv >= 0 else CORAL
        ax.plot([bv, rv], [yi, yi], color=col, linewidth=2.4, zorder=2)

    ax.scatter(b_vals, y, color=SLATE, s=68, label="Arm A: Hand-written Baseline (Macro F1 = 0.747)", zorder=4)
    ax.scatter(r_vals, y, color=TEAL, s=78, label="Arm C: Reflective 5× (Macro F1 = 0.792)", zorder=5)

    for yi, bv, rv, dv in zip(y, b_vals, r_vals, deltas):
        xmax = max(bv, rv)
        sign = "+" if dv >= 0 else ""
        col = TEAL if dv > 0.005 else (CORAL if dv < -0.005 else MUTED)
        ax.text(
            xmax + 0.012,
            yi,
            f"{sign}{dv:.3f}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=col,
        )

    # Callout for declined_transfer persistent confusion
    dt_idx = labels.index("declined_transfer")
    ax.annotate(
        "Persistent Banking77 confusion:\n10–11 declined online purchases labeled\nas declined_transfer across seeds",
        xy=(r_vals[dt_idx], dt_idx),
        xytext=(0.795, dt_idx - 1.55),
        fontsize=8.0,
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": CORAL_LIGHT, "edgecolor": CORAL, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Per-Class F1 Score on Unseen Official test.csv (EN, n = 479)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Where Reflection Actually Helped: Per-Class F1 Shift on Unseen Test Data",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlim(0.60, 0.995)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.6)

    save_both(fig, "fig4_per_class_f1")


def main() -> None:
    summary = load_summary()
    make_fig1_architecture()
    make_fig2_test_comparison(summary)
    make_fig3_learning_curve_5x(summary)
    make_fig4_per_class_f1(summary)
    print(f"Generated 4 figures (PNG + SVG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
