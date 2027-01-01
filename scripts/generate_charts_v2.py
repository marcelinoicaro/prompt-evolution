"""Generate publication-ready Phase 2 PNG (300 DPI) and SVG figures (EN and PT-BR)
from results/summary_v2.json.

Usage:
    MPLCONFIGDIR=/tmp/mpl python3 scripts/generate_charts_v2.py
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
BLUE = "#1D4ED8"
BLUE_LIGHT = "#DBEAFE"
INDIGO_LIGHT = "#E0E7FF"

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


def save_both(fig: plt.Figure, stem: str, lang: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if lang == "en" else ".pt-BR"
    fig.savefig(OUT_DIR / f"{stem}{suffix}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}{suffix}.svg", bbox_inches="tight", facecolor="white")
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


def _fmt(val: float, lang: str, decimals: int = 2) -> str:
    s = f"{val:.{decimals}f}"
    return s.replace(".", ",") if lang == "pt" else s


def make_fig5_variance_best_of_k(v1: dict, v2: dict, lang: str = "en") -> None:
    """Figure 5: Exp 2.1 variance decomposition & offline Best-of-K selection."""
    pt = lang == "pt"
    e21 = v2["exp_2_1_variance"]
    fa = e21["factor_a_rewrite_stochasticity"]
    fb = e21["factor_b_error_sampling"]
    base_en = v1["test_1x"]["en"]["baseline"]["metrics"]["accuracy"] * 100

    fa_pts = [r["test_acc"] * 100 for tag, r in fa["runs"].items() if tag != "fixed8_t0"]
    fb_pts = [r["test_acc"] * 100 for r in fb["runs"].values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.22)

    # Left panel: Variance decomposition
    rng = np.random.default_rng(7)
    xs_a = np.zeros(len(fa_pts)) + rng.uniform(-0.11, 0.11, size=len(fa_pts))
    xs_b = np.ones(len(fb_pts)) + rng.uniform(-0.11, 0.11, size=len(fb_pts))

    base_lbl = (
        f"Prompt base ({_fmt(base_en, lang)}%)" if pt else f"Baseline A ({_fmt(base_en, lang)}%)"
    )
    mean_lbl = "Média ± 1 DP (N = 10)" if pt else "Mean ± 1 SD (N = 10)"

    ax1.axhline(base_en, color=SLATE, linestyle=":", linewidth=1.3, label=base_lbl, zorder=1)
    ax1.scatter(xs_a, fa_pts, color=TEAL, edgecolor="white", s=64, linewidth=0.9, alpha=0.9, zorder=4)
    ax1.scatter(xs_b, fb_pts, color=AMBER, edgecolor="white", s=64, linewidth=0.9, alpha=0.9, zorder=4)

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
        label=mean_lbl,
    )

    fa_box = (
        f"Média {_fmt(fa['mean_test_acc']*100, lang)}%\nDP = {_fmt(fa['sd_test_acc']*100, lang)} pp"
        if pt
        else f"Mean {_fmt(fa['mean_test_acc']*100, lang)}%\nSD = {_fmt(fa['sd_test_acc']*100, lang)} pp"
    )
    fb_box = (
        f"Média {_fmt(fb['mean_test_acc']*100, lang)}%\nDP = {_fmt(fb['sd_test_acc']*100, lang)} pp"
        if pt
        else f"Mean {_fmt(fb['mean_test_acc']*100, lang)}%\nSD = {_fmt(fb['sd_test_acc']*100, lang)} pp"
    )

    ax1.text(
        0,
        82.2,
        fa_box,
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
        fb_box,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": AMBER_LIGHT, "edgecolor": AMBER, "lw": 0.8},
    )

    var_note = (
        "Razão de variância 2,5×\n(N = 10; p ≈ 0,19, não signif.)"
        if pt
        else "2.5× sample variance ratio\n(N = 10; p ≈ 0.19, not signif.)"
    )
    ax1.annotate(
        var_note,
        xy=(0.95, 76.62),
        xytext=(0.04, 75.85),
        fontsize=8.1,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": CORAL_LIGHT, "edgecolor": CORAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(
        [
            "Fator A: Aleatoriedade\n(8 erros fixos, temp=0,5)"
            if pt
            else "Factor A: Rewrite noise\n(fixed 8 errors, temp=0.5)",
            "Fator B: Escolha dos erros\n(8 erros sorteados, temp=0,0)"
            if pt
            else "Factor B: Error sample\n(resampled 8 errors, temp=0.0)",
        ],
        fontsize=8.6,
    )
    ax1.set_xlim(-0.48, 1.48)
    ax1.set_ylim(74.2, 84.3)
    ax1.set_ylabel(
        "Acurácia no test.csv (%, n = 479)" if pt else "Official test.csv Accuracy (%, n = 479)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_title(
        "A. Dispersão por fator (inglês, N = 10 cada)" if pt else "A. Spread by Factor (EN, N = 10 each)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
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

    ax2.plot(
        ks,
        bk_a,
        marker="o",
        lw=2.4,
        markersize=7,
        color=TEAL,
        label="Fator A (8 erros fixos)" if pt else "Factor A (fixed 8 errors)",
        zorder=4,
    )
    ax2.fill_between(ks, np.array(bk_a) - np.array(bk_a_sd), np.array(bk_a) + np.array(bk_a_sd), color=TEAL, alpha=0.12)

    ax2.plot(
        ks,
        bk_c,
        marker="s",
        lw=2.0,
        markersize=6,
        linestyle="--",
        color=INDIGO,
        label="Todos os 20 candidatos" if pt else "Combined pool (20 runs)",
        zorder=3,
    )

    ax2.plot(
        ks,
        bk_b,
        marker="^",
        lw=2.4,
        markersize=7.5,
        color=AMBER,
        label="Fator B (amostras diferentes)" if pt else "Factor B (different error subsets)",
        zorder=4,
    )
    ax2.fill_between(ks, np.array(bk_b) - np.array(bk_b_sd), np.array(bk_b) + np.array(bk_b_sd), color=AMBER, alpha=0.12)

    for k, ya, yb in zip(ks, bk_a, bk_b):
        ax2.text(k, ya + 0.25, f"{_fmt(ya, lang)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
        ax2.text(k, yb - 0.35, f"{_fmt(yb, lang)}%", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#92400E")

    outlier_note = (
        "1 prompt fora da curva puxou K=5\n(90,8% val → 76,6% teste);\nsem ele: 79,1% → 79,6%"
        if pt
        else "1 outlier pulled K=5 down\n(90.8% val → 76.6% test);\nwithout it: 79.1% → 79.6%"
    )
    ax2.annotate(
        outlier_note,
        xy=(5, bk_b[-1]),
        xytext=(2.75, 76.05),
        fontsize=8.0,
        fontweight="bold",
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": CORAL_LIGHT, "edgecolor": CORAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax2.set_xticks(ks)
    ax2.set_xticklabels(
        [
            "K = 1\n(aleatório)" if pt else "K = 1\n(random)",
            "K = 3\n(melhor na val)" if pt else "K = 3\n(best on val)",
            "K = 5\n(melhor na val)" if pt else "K = 5\n(best on val)",
        ],
        fontsize=8.8,
    )
    ax2.set_xlim(0.6, 5.4)
    ax2.set_ylim(75.5, 82.4)
    ax2.set_ylabel(
        "Acurácia esperada no test.csv (%)" if pt else "Expected test.csv Accuracy (%)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax2.set_title(
        "B. Escolha do melhor de K na validação (n = 120)" if pt else "B. Offline Best-of-K on validation.csv (n = 120)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    title = (
        "Escolha dos erros pareceu variar mais que a reescrita — e um ponto fora da curva derrubou o melhor de K"
        if pt
        else "Error Selection Appeared More Variable Than Rewrite Noise — and One Outlier Tripped Best-of-K"
    )
    fig.suptitle(title, fontsize=11.8, fontweight="bold", y=1.02)
    save_both(fig, "fig5_variance_best_of_k", lang)


def make_fig6_self_reflect_and_portability(v1: dict, v2: dict, lang: str = "en") -> None:
    """Figure 6: Exp 2.2 self-reflection and Exp 2.3 cross-model portability."""
    pt = lang == "pt"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3))
    fig.subplots_adjust(wspace=0.18)

    langs = ["en", "pt"]
    x = np.arange(len(langs))
    w = 0.25

    base_vals = [v1["test_1x"][lg]["baseline"]["metrics"]["accuracy"] * 100 for lg in langs]
    hd_seeds = [[v1["arm_d_one_shot"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    sr_seeds = [[v2["exp_2_2_self_reflect"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    hd_means = [float(np.mean(s)) for s in hd_seeds]
    sr_means = [float(np.mean(s)) for s in sr_seeds]

    b1 = ax1.bar(
        x - w,
        base_vals,
        width=w,
        color=SLATE,
        label="Prompt base (à mão)" if pt else "Baseline A (manual)",
        zorder=3,
    )
    b2 = ax1.bar(
        x,
        hd_means,
        width=w,
        color=SKY,
        label="Braço D (otimizador gemini-helium)" if pt else "Arm D (gemini-helium optimizer)",
        zorder=3,
    )
    b3 = ax1.bar(
        x + w,
        sr_means,
        width=w,
        color=TEAL,
        label="Autorreflexão (gemini-3.8-flash)" if pt else "Self-Reflect (gemini-3.8-flash)",
        zorder=3,
    )

    for i in range(2):
        offsets = [-0.06, 0.0, 0.06]
        ax1.scatter([x[i] + o for o in offsets], hd_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)
        ax1.scatter([x[i] + w + o for o in offsets], sr_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)

    for bar, val in zip(b1, base_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    for idx, (bar, val) in enumerate(zip(b2, hd_means)):
        top = max(val, max(hd_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.45, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SKY)
    for idx, (bar, val) in enumerate(zip(b3, sr_means)):
        top = max(val, max(sr_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.45, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)

    peak_note = (
        "Pico na s43: 82,88%\n(na s42, 79,96% igualou a média\nde 10 reescritas do Helium)"
        if pt
        else "s43 peak: 82.88%\n(on s42, 79.96% matched\nHelium's 10-rewrite average)"
    )
    ax1.annotate(
        peak_note,
        xy=(0 + w, 82.88),
        xytext=(0.35, 84.1),
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["Inglês (EN)", "Português (PT-BR)"] if pt else ["English (EN)", "Brazilian Portuguese (PT-BR)"],
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_ylabel(
        "Acurácia oficial no test.csv (%, n = 479)" if pt else "Official test.csv Accuracy (%, n = 479)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_ylim(70, 87.2)
    ax1.set_title(
        "A. Exp 2.2: Autorreflexão vs. otimizador separado" if pt else "A. Exp 2.2: Self-Reflection vs. Separate Optimizer",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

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

    ax2.bar(
        xg - wg / 2,
        g_base,
        width=wg,
        color=SLATE,
        label="Prompt base" if pt else "Baseline A",
        zorder=3,
    )
    ax2.bar(
        xg + wg / 2,
        g_d,
        width=wg,
        color=INDIGO,
        label="Prompts Braço D do Flash (intactos)" if pt else "Flash Arm D prompts (unchanged)",
        zorder=3,
    )

    unit = "pp"
    for i in range(4):
        offsets = [-0.07, 0.0, 0.07]
        ax2.scatter([xg[i] + wg / 2 + o for o in offsets], g_d_seeds[i], color="white", edgecolor=DARK, s=28, lw=1.0, zorder=5)
        delta = round(g_d[i] - g_base[i], 2)
        top = max(g_d[i], max(g_d_seeds[i]))
        ax2.text(xg[i] - wg / 2, g_base[i] + 0.35, f"{_fmt(g_base[i], lang)}%", ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")
        ax2.text(
            xg[i] + wg / 2,
            top + 0.45,
            f"{_fmt(g_d[i], lang)}%\n(+{_fmt(delta, lang)} {unit})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=INDIGO,
            fontweight="bold",
        )

    ax2.axvline(1.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(70, 87.2)
    ax2.set_title(
        "B. Exp 2.3: Mesmos prompts no gemini-helium*" if pt else "B. Exp 2.3: Same Prompts on gemini-helium*",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    title = (
        "Autorreflexão funcionou tão bem quanto um otimizador separado — e o ganho se manteve no gemini-helium"
        if pt
        else "Self-Reflection Worked Just as Well as a Separate Optimizer — and Gains Held on gemini-helium"
    )
    footnote = (
        "*O gemini-helium escreveu originalmente esses prompts do Braço D para o Flash e depois os avaliou sem mudanças (thinking_level=MINIMAL). Pontos brancos: sementes 42, 43, 44."
        if pt
        else "*gemini-helium originally wrote these Arm D prompts for Flash and then evaluated them unchanged (thinking_level=MINIMAL). White dots: seeds 42, 43, 44."
    )
    fig.suptitle(title, fontsize=11.7, fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, footnote, ha="center", fontsize=8.0, color=MUTED, style="italic")
    save_both(fig, "fig6_self_reflect_and_portability", lang)


def make_fig7_dirty_vs_clean_labels(v1: dict, v2: dict, lang: str = "en") -> None:
    """Figure 7: Exp 2.4 dirty vs clean labels on untouched official test.csv."""
    pt = lang == "pt"
    e24 = v2["exp_2_4_dirty_labels"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.32)

    langs = ["en", "pt"]
    x = np.arange(len(langs))
    w = 0.25

    base_vals = [v1["test_1x"][lg]["baseline"]["metrics"]["accuracy"] * 100 for lg in langs]
    dirty_seeds = [[e24[lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    clean_seeds = [[v1["arm_d_one_shot"][lg]["seeds"][s]["test_metrics"]["accuracy"] * 100 for s in ("42", "43", "44")] for lg in langs]
    dirty_means = [float(np.mean(s)) for s in dirty_seeds]
    clean_means = [float(np.mean(s)) for s in clean_seeds]

    b1 = ax1.bar(
        x - w,
        base_vals,
        width=w,
        color=SLATE,
        label="Prompt base (sem reflexão)" if pt else "Baseline A (no reflection)",
        zorder=3,
    )
    b2 = ax1.bar(
        x,
        dirty_means,
        width=w,
        color=CORAL,
        label="Braço D em rótulos sem revisão" if pt else "Arm D on unreviewed draft labels",
        zorder=3,
    )
    b3 = ax1.bar(
        x + w,
        clean_means,
        width=w,
        color=TEAL,
        label="Braço D em evolução limpa (21 trocas)" if pt else "Arm D on cleaned evolution set (21 swaps)",
        zorder=3,
    )

    for i in range(2):
        offsets = [-0.06, 0.0, 0.06]
        ax1.scatter([x[i] + o for o in offsets], dirty_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)
        ax1.scatter([x[i] + w + o for o in offsets], clean_seeds[i], color="white", edgecolor=DARK, s=30, lw=1.1, zorder=5)

    for bar, val in zip(b1, base_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for idx, (bar, val) in enumerate(zip(b2, dirty_means)):
        top = max(val, max(dirty_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.35, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=CORAL)
    for idx, (bar, val) in enumerate(zip(b3, clean_means)):
        top = max(val, max(clean_seeds[idx]))
        ax1.text(bar.get_x() + bar.get_width() / 2, top + 0.35, f"{_fmt(val, lang)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)

    brackets = (
        [(0, "+3,06 pp\n[+1,32; +4,87]"), (1, "+2,85 pp\n[+1,46; +4,31]")]
        if pt
        else [(0, "+3.06 pp\n[+1.32, +4.87]"), (1, "+2.85 pp\n[+1.46, +4.31]")]
    )
    for idx, txt in brackets:
        y_br = 81.9
        ax1.plot([x[idx], x[idx], x[idx] + w, x[idx] + w], [y_br - 0.35, y_br, y_br, y_br - 0.35], color=DARK, lw=1.1)
        ax1.text(x[idx] + w / 2, y_br + 0.2, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["Inglês (EN)", "Português (PT-BR)"] if pt else ["English (EN)", "Brazilian Portuguese (PT-BR)"],
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_ylabel(
        "Acurácia no test.csv intacto (%, n = 479)" if pt else "Official test.csv Accuracy (%, n = 479)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_ylim(70, 84.8)
    ax1.set_title(
        "A. Acurácia no test.csv oficial (rótulos intactos)" if pt else "A. Official test.csv Accuracy (Untouched Labels)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.8)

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

    ax2.barh(
        y + h / 2,
        d_vals,
        height=h,
        color=CORAL,
        alpha=0.88,
        label="Braço D sujo (erros/semente)" if pt else "Dirty Arm D (mean errors/seed)",
        zorder=3,
    )
    ax2.barh(
        y - h / 2,
        c_vals,
        height=h,
        color=TEAL,
        alpha=0.88,
        label="Braço D limpo (erros/semente)" if pt else "Clean Arm D (mean errors/seed)",
        zorder=3,
    )

    for yi, dv, cv in zip(y, d_vals, c_vals):
        ax2.text(dv + 0.25, yi + h / 2, _fmt(dv, lang, 1), va="center", ha="left", fontsize=8.0, fontweight="bold", color=CORAL)
        ax2.text(cv + 0.25, yi - h / 2, _fmt(cv, lang, 1), va="center", ha="left", fontsize=8.0, fontweight="bold", color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, _, lbl in pairs], fontsize=8.1)
    ax2.set_xlabel(
        "Média de erros por semente no test.csv em inglês" if pt else "Mean Misclassifications per Seed on EN test.csv",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.set_xlim(0, 18.2)
    ax2.set_title(
        "B. Principais pares de confusão no teste (inglês)" if pt else "B. Main Confusion Pairs on Test Set (EN)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    title = (
        "Rótulos sem revisão apagaram o ganho da reflexão em inglês — mesmo no conjunto de teste intacto"
        if pt
        else "Unreviewed Labels Erased Reflection's Gain in English — Even on the Untouched Test Set"
    )
    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=1.02)
    save_both(fig, "fig7_dirty_vs_clean_labels", lang)


def make_fig8_abstention_routing_cost(v2: dict, lang: str = "en") -> None:
    """Figure 8: Exp 2.5 selective accuracy vs coverage and operational routing costs."""
    pt = lang == "pt"
    e25 = v2["exp_2_5_abstention"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(wspace=0.22)

    pts = [
        ("EN só high" if pt else "EN high-conf", e25["en"]["baseline"]["policy_high_conf_only"], e25["en"]["arm_d_mean"]["policy_high_conf_only"], TEAL, "o"),
        ("PT só high" if pt else "PT high-conf", e25["pt"]["baseline"]["policy_high_conf_only"], e25["pt"]["arm_d_mean"]["policy_high_conf_only"], INDIGO, "s"),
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

    ax1.text(
        74.3,
        86.30,
        "EN só high\n74,9% cob | 86,0% ac." if pt else "EN high-conf\n74.9% cov | 86.0% acc",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=TEAL,
    )
    ax1.text(
        81.0,
        85.35,
        "PT só high\n79,4% cob | 85,0% ac." if pt else "PT high-conf\n79.4% cov | 85.0% acc",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INDIGO,
    )
    ax1.text(83.2, 82.90, "EN should_esc", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=SKY)
    ax1.text(88.2, 82.85, "PT should_esc", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#92400E")

    legend_box = (
        "Vazado = Prompt base\nPreenchido = Braço D (média)\nSetas sobem e vão à direita\n(mais cobertura E mais acurácia)"
        if pt
        else "Hollow = Baseline A\nFilled = Arm D (3-seed mean)\nArrows move UP & RIGHT\n(more coverage AND higher accuracy)"
    )
    ax1.text(
        71.2,
        77.6,
        legend_box,
        fontsize=8.0,
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.9},
    )

    ax1.set_xlim(70.5, 91.5)
    ax1.set_ylim(77.0, 88.2)
    ax1.set_xlabel(
        "Cobertura automática (% roteados sem humano)" if pt else "Automation Coverage (% Auto-Routed)",
        fontsize=9.6,
        fontweight="bold",
    )
    ax1.set_ylabel(
        "Acurácia seletiva nos chamados automáticos (%)" if pt else "Selective Accuracy on Auto-Routed Tickets (%)",
        fontsize=9.6,
        fontweight="bold",
    )
    ax1.set_title(
        "A. Cobertura vs. acurácia seletiva" if pt else "A. Coverage vs. Selective Accuracy",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.0)

    # Panel B: Expected Routing Cost per Ticket (3x and 5x error penalty)
    cats = (
        ["EN\n(erro 3×)", "EN\n(erro 5×)", "PT-BR\n(erro 3×)", "PT-BR\n(erro 5×)"]
        if pt
        else ["EN\n(3× err)", "EN\n(5× err)", "PT-BR\n(3× err)", "PT-BR\n(5× err)"]
    )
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

    ax2.bar(
        xc - wc,
        forced_base,
        width=wc,
        color="#94A3B8",
        label="Prompt base (forçado, sem encaminhar)" if pt else "Baseline A (forced, no escalation)",
        zorder=3,
    )
    ax2.bar(
        xc,
        cal_base,
        width=wc,
        color=AMBER,
        label="Prompt base (só confiança high)" if pt else "Baseline A (high-conf only)",
        zorder=3,
    )
    ax2.bar(
        xc + wc,
        cal_d,
        width=wc,
        color=TEAL,
        label="Braço D (só confiança high)" if pt else "Arm D (high-conf only)",
        zorder=3,
    )

    for i in range(4):
        pct_vs_forced = (1.0 - cal_d[i] / forced_base[i]) * 100
        ax2.text(xc[i] - wc, forced_base[i] + 0.02, _fmt(forced_base[i], lang), ha="center", va="bottom", fontsize=7.6, color=MUTED, fontweight="bold")
        ax2.text(xc[i], cal_base[i] + 0.02, _fmt(cal_base[i], lang), ha="center", va="bottom", fontsize=7.6, color="#92400E", fontweight="bold")
        ax2.text(xc[i] + wc, cal_d[i] + 0.02, f"{_fmt(cal_d[i], lang)}\n(−{pct_vs_forced:.0f}%)", ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold")

    ax2.axvline(1.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel(
        "Custo esperado por chamado (menor é melhor)" if pt else "Expected Operational Cost per Ticket (lower is better)",
        fontsize=9.4,
        fontweight="bold",
    )
    ax2.set_ylim(0, 1.62)
    ax2.set_title(
        "B. Custo esperado (encaminhar = 1,0; erro = 3× / 5×)" if pt else "B. Expected Cost (Escalation = 1.0, Wrong Route = 3× / 5×)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.9)

    title = (
        "Reflexão e encaminhamento se somam — cortando o custo esperado de roteamento em 23–36%"
        if pt
        else "Reflection and Escalation Add Up — Cutting Expected Routing Cost by 23–36%"
    )
    footnote = (
        "Entre os chamados encaminhados (só high), o Braço D traz a intenção certa entre as 2 candidatas em 80,5% (EN) e 79,1% (PT-BR) dos casos."
        if pt
        else "Among escalated tickets (high-conf only), Arm D includes the true intent in top-2 candidates 80.5% (EN) and 79.1% (PT-BR) of the time."
    )
    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, footnote, ha="center", fontsize=8.0, color=MUTED, style="italic")
    save_both(fig, "fig8_abstention_routing_cost", lang)


def _draw_box(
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
        y + h * 0.72,
        title,
        ha="center",
        va="center",
        fontsize=10.0,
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
        fontsize=8.3,
        color=MUTED,
        linespacing=1.35,
        zorder=3,
        parse_math=False,
    )


def _arrow(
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
            fontsize=7.9,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=5,
        )


def make_fig_v2_architecture(lang: str = "en") -> None:
    """Phase 2 Architecture diagram on Google Cloud Vertex AI (EN and PT-BR)."""
    pt = lang == "pt"
    fig, ax = plt.subplots(figsize=(11.6, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.02,
        0.965,
        "Arquitetura da Fase 2 no Google Cloud Vertex AI"
        if pt
        else "Phase 2 Architecture on Google Cloud Vertex AI",
        fontsize=14.2,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="top",
    )
    ax.text(
        0.02,
        0.918,
        "Autenticação sem chaves via ADC, retomada por prompt, cache local e proteção de orçamento em duas camadas (Terraform mínimo)"
        if pt
        else "Keyless ADC authentication, resumable per-prompt checkpoints, local cache, and two-layer budget protection (minimal Terraform)",
        fontsize=9.2,
        color=MUTED,
        ha="left",
        va="top",
    )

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
        "Executor Python local (scripts/run_v2.py)" if pt else "Local Python Runner (scripts/run_v2.py)",
        fontsize=9.5,
        fontweight="bold",
        color="#334155",
    )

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
        "Projeto Google Cloud (Terraform)" if pt else "Google Cloud Project (Terraform Managed)",
        fontsize=9.5,
        fontweight="bold",
        color=BLUE,
    )

    _draw_box(
        ax,
        0.045,
        0.61,
        0.23,
        0.19,
        "1. Conjuntos de dados" if pt else "1. Dataset Splits",
        "evolution.csv e draft/ (120)\nvalidation.csv (120, Melhor-de-K)\ntest.csv (479, só avaliação)"
        if pt
        else "evolution.csv & draft/ (120)\nvalidation.csv (120, Best-of-K)\ntest.csv (479, eval only)",
        facecolor="#FFFFFF",
        edgecolor="#64748B",
    )
    _draw_box(
        ax,
        0.305,
        0.61,
        0.23,
        0.19,
        "2. Cinco testes de estresse" if pt else "2. Five Stress Tests",
        "2.1 Variância  |  2.2 Autorreflexão\n2.3 Troca de modelo  |  2.4 Rótulos\n2.5 Encaminhamento e confiança"
        if pt
        else "2.1 Variance  |  2.2 Self-Reflect\n2.3 Model Swap  |  2.4 Dirty Labels\n2.5 Calibrated Abstention",
        facecolor=AMBER_LIGHT,
        edgecolor=AMBER,
        title_color="#92400E",
    )
    _draw_box(
        ax,
        0.045,
        0.35,
        0.23,
        0.19,
        "Cache e retomada" if pt else "Cache & Checkpoints",
        "eval_cache*.jsonl (0 custo dup.)\nv2_state.json (salvo por prompt)\nNenhum dado de teste realimenta"
        if pt
        else "eval_cache*.jsonl (0 dup spend)\nv2_state.json (saved per prompt)\nNo test result feeds back",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        title_color=TEAL,
    )
    _draw_box(
        ax,
        0.305,
        0.35,
        0.23,
        0.19,
        "Teto rígido local" if pt else "Local Hard Spend Cap",
        "spend_ledger.jsonl (corte rígido)\nF1: US$ 59,48 | F2: US$ 40,30\nAcumulado: US$ 99,78 / US$ 100"
        if pt
        else "spend_ledger.jsonl (hard stop)\nPhase 1: $59.48 | Phase 2: $40.30\nCumulative: $99.78 / $100",
        facecolor=CORAL_LIGHT,
        edgecolor=CORAL,
        title_color="#991B1B",
    )
    _draw_box(
        ax,
        0.045,
        0.12,
        0.49,
        0.15,
        "Arquivo público sanitizado e estatísticas (results/)"
        if pt
        else "Sanitized Public Archive & Paired Statistics (results/)",
        "summary_v2.json e test_predictions_v2.json (reprodutível offline, US$ 0)\nIC Wilson 95%, McNemar exato, bootstrap pareado e custos 3x / 5x"
        if pt
        else "summary_v2.json & test_predictions_v2.json (offline reproducible at $0)\nWilson 95% CI, exact McNemar p-value, paired bootstrap & 3x / 5x costs",
        facecolor="#FFFFFF",
        edgecolor="#94A3B8",
    )

    _draw_box(
        ax,
        0.64,
        0.59,
        0.31,
        0.21,
        "Vertex AI (location=global)",
        "gemini-3.8-flash: classificador (LOW),\nautorreflexão e JSON calibrado\ngemini-helium: otimizador e troca (MINIMAL)"
        if pt
        else "gemini-3.8-flash: classifier (LOW),\nself-reflection & calibrated JSON\ngemini-helium: optimizer & swap (MINIMAL)",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        title_color=BLUE,
    )
    _draw_box(
        ax,
        0.64,
        0.35,
        0.31,
        0.18,
        "IAM sem chaves e ADC" if pt else "Keyless IAM & ADC Auth",
        "SDK google-genai (vertexai=True)\nSA mínimo privilégio: roles/aiplatform.user\nZero API keys • Zero arquivos JSON de SA"
        if pt
        else "google-genai SDK (vertexai=True)\nLeast-privilege SA: roles/aiplatform.user\nZero API keys • Zero SA JSON keys",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        title_color="#065F46",
    )
    _draw_box(
        ax,
        0.64,
        0.12,
        0.31,
        0.16,
        "Alerta de orçamento (Cloud Billing)" if pt else "Cloud Billing Budget Alert",
        "Restrito à API do Vertex AI\nAlertas em 50% / 80% / 100% + previsão\n(Segunda camada atrás do corte local)"
        if pt
        else "Scoped to Vertex AI API only\nAlerts at 50% / 80% / 100% + forecast\n(Second layer behind local hard cap)",
        facecolor=INDIGO_LIGHT,
        edgecolor=INDIGO,
        title_color="#3730A3",
    )

    _arrow(ax, 0.275, 0.705, 0.305, 0.705)
    _arrow(ax, 0.16, 0.54, 0.16, 0.61)
    _arrow(ax, 0.42, 0.61, 0.42, 0.54)
    _arrow(ax, 0.535, 0.705, 0.64, 0.705, "HTTPS\n(ADC)", color=BLUE, lx=0.585, ly=0.755)
    _arrow(
        ax,
        0.64,
        0.64,
        0.535,
        0.46,
        "tokens +\nJSON",
        color=TEAL,
        rad=-0.12,
        lx=0.585,
        ly=0.535,
    )
    _arrow(ax, 0.795, 0.53, 0.795, 0.59, color="#059669")
    _arrow(ax, 0.29, 0.35, 0.29, 0.27, color="#475569")

    ax.text(
        0.02,
        0.03,
        "Segurança: .env, terraform.tfvars, *.tfstate*, .cache/ e runs/ ficam no .gitignore; zero IDs pessoais ou segredos nos arquivos versionados."
        if pt
        else "Security posture: .env, terraform.tfvars, *.tfstate*, .cache/, and runs/ are gitignored; zero personal project IDs or secrets in committed files.",
        fontsize=8.1,
        color=MUTED,
        style="italic",
    )

    save_both(fig, "fig_v2_architecture", lang)


def main() -> None:
    v1, v2 = load_data()
    for lang in ("en", "pt"):
        make_fig_v2_architecture(lang)
        make_fig5_variance_best_of_k(v1, v2, lang)
        make_fig6_self_reflect_and_portability(v1, v2, lang)
        make_fig7_dirty_vs_clean_labels(v1, v2, lang)
        make_fig8_abstention_routing_cost(v2, lang)
    print(f"Generated 10 Phase 2 figures (5 EN + 5 PT-BR, PNG + SVG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
