"""Generate publication figures from included aggregate results, optionally using official data and private caches."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = REPO / "results"
OUT_PDF = HERE / "output"
PREVIEW = HERE / "preview"

sys.path.insert(0, str(REPO / "src"))
from common import DT, load_heats, workbook_dir  # noqa: E402
from solve_task1 import C as CEIL, flags_from, repair, shoulder, spatial, temporal  # noqa: E402

# User-specified primary palette + low-saturation supporting tones
BLUE = "#728DE8"
CORAL = "#E88A75"
COOL = "#C3D6ED"
WARM = "#F6C6C9"
INK = "#202632"
MUTED = "#505967"
GRID = "#E2E5E9"
SLATE = "#5B6B82"
TEAL = "#6BA39E"
LAV = "#9B89C7"
DEEP_BLUE = "#3E58B5"
DEEP_CORAL = "#B8533E"
LIGHT_BG = "#F7F9FC"

HEATS = [f"h{i:02}" for i in range(1, 11)]
GASES = {"CO": "CO", "CO2": r"CO$_2$"}
MM = 1.0 / 25.4


def setup_rc():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "text.color": INK,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axes(ax, grid_axis: str = "both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.55, alpha=0.85, zorder=0)


# ---------------------------------------------------------------------------
# Figure 1: Causal soft-sensing, reliability gating & control architecture
# ---------------------------------------------------------------------------
def fig1_framework():
    fig, ax = plt.subplots(figsize=(176 * MM, 84 * MM), layout="none")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set(xlim=(0, 108), ylim=(-3.2, 48.0))
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col=INK, lw=1.0):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.32,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h - 1.3,
            title,
            ha="center",
            va="top",
            fontsize=6.9,
            fontweight="bold",
            color=title_col,
            zorder=3,
        )
        if body:
            ax.text(
                x + w / 2,
                y + (h - 3.3) / 2,
                body,
                ha="center",
                va="center",
                fontsize=5.9,
                color=INK,
                linespacing=1.22,
                zorder=3,
            )

    def arrow(x1, y1, x2, y2, col=SLATE, lw=1.05, rad=0.0):
        a = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.0,head_width=2.3",
            color=col,
            linewidth=lw,
            connectionstyle=f"arc3,rad={rad}",
            zorder=4,
        )
        ax.add_patch(a)

    # Concise non-overlapping column headers
    for cx, lbl in (
        (11.5, "1. Plant Telemetry\n(Strictly Causal)"),
        (37.5, "2. Conditioning &\nFeature Extraction"),
        (65.5, "3. Soft-Sensor Tracks\n& Reliability Gate"),
        (94.5, "4. Control &\nMonitoring"),
    ):
        ax.text(cx, 45.2, lbl, ha="center", va="center", fontsize=6.9, fontweight="bold", color=SLATE, linespacing=1.15)

    # Column 1: Telemetry (x=1.5..21.5, w=20.0)
    box(
        1.5,
        29.8,
        20.0,
        11.4,
        "Process Telemetry",
        "Cumulative O$_2$ & flow\nElapsed blow time $t$\n(no future timestamps)",
        COOL,
        DEEP_BLUE,
    )
    box(
        1.5,
        16.2,
        20.0,
        11.4,
        "Flame OES (2047 ch)",
        "Grids A & B (340–1028 nm)\nImpulse & ceiling clips\n$C = 65535$ W/cm$^2$",
        WARM,
        DEEP_CORAL,
    )
    box(
        1.5,
        2.5,
        20.0,
        11.4,
        "Off-Gas Analyzer",
        "Delayed CO & CO$_2$ ($t_s \\leq t$)\nZero/stuck faults & breaks\n(feedback / target only)",
        "#EFF2F6",
        MUTED,
    )

    # Column 2: Conditioning (x=26.5..48.5, w=22.0)
    box(
        26.5,
        29.8,
        22.0,
        11.4,
        "Process Features",
        "Elapsed $t$, $O(t)$,\n10 s & 30 s $\\mathrm{O}_2$ rates\n(4-D; 10-D lags for TDNN)",
        COOL,
        BLUE,
    )
    box(
        26.5,
        16.2,
        22.0,
        11.4,
        "Spectral Conditioning",
        "Dual-axis MAD filter ($c=6$)\nLower-bound $C$ vs. QP\n32-D band, line & trend",
        WARM,
        CORAL,
    )
    box(
        26.5,
        2.5,
        22.0,
        11.4,
        "Clock & Lag Audit",
        "Calibrated nominal lead $L$\n($T_{\\mathrm{O_2}}$ & break truncation\nfor offline kinetics only)",
        "#EFF2F6",
        MUTED,
    )

    # Column 3: Models (x=53.5..77.5, w=24.0)
    box(
        53.5,
        29.8,
        24.0,
        11.4,
        "Process & Optical Models",
        "Direct HGB ($+\\,$spectra ablation)\nJITL, TDNN, Sparse GPR, PLS\n(nested 10-heat LOHO)",
        LIGHT_BG,
        DEEP_BLUE,
        lw=1.15,
    )
    box(
        53.5,
        15.6,
        24.0,
        12.0,
        "Three-Expert MoE + Gate",
        "Joint Fusion ($F$), Spectral ($S$),\nPhase ($P$) ridge experts\n$r=(1+k\\,d)^{-1}$, $w_t(r_P, r_S)$",
        "#EEF6F5",
        TEAL,
        lw=1.15,
    )
    box(
        53.5,
        2.5,
        24.0,
        10.5,
        "Reliability & Guardrails",
        "Availability mask & warmup check\nO$_2$ slope ($r_P$) vs. clip fraction\n($r_S$) down-weights faulty modes",
        "#F5F3FA",
        LAV,
    )

    # Column 4: Downstream (x=83.0..106.0, w=23.0)
    box(
        83.0,
        24.8,
        23.0,
        16.4,
        "Smith Delayed Feedback",
        "Open-loop $\\hat{y}_{t+L|t}$ + bias\nfrom $t_s \\leq t$ (canonical $\\alpha=1$\n& EMA $\\alpha\\!\\in\\!(0,1]$; $P\\leq 120$ s)",
        COOL,
        DEEP_BLUE,
        lw=1.15,
    )
    box(
        83.0,
        2.5,
        23.0,
        19.6,
        "H = 0 s Monitor",
        "Layer 1: HW zero (5 s) /\nfreeze (30 s); FAR $\\leq 2.87\\%$\n\nLayer 2: 10 s signed residual\nsustained 5 s above $q_{95}$",
        WARM,
        DEEP_CORAL,
        lw=1.15,
    )

    # Orthogonal/clean arrows
    arrow(21.8, 35.5, 26.2, 35.5, DEEP_BLUE)
    arrow(21.8, 21.9, 26.2, 21.9, DEEP_CORAL)
    arrow(21.8, 8.2, 26.2, 8.2, MUTED)

    arrow(48.8, 35.5, 53.2, 35.5, DEEP_BLUE)
    arrow(48.8, 33.2, 53.2, 23.8, BLUE, rad=-0.08)
    arrow(48.8, 21.9, 53.2, 32.8, CORAL, rad=0.08)
    arrow(48.8, 21.9, 53.2, 21.5, DEEP_CORAL)
    arrow(48.8, 8.2, 53.2, 18.2, MUTED, rad=-0.08)
    arrow(65.5, 13.3, 65.5, 15.3, LAV)

    arrow(77.8, 35.0, 82.7, 35.0, DEEP_BLUE)
    arrow(77.8, 21.8, 82.7, 29.2, TEAL, rad=-0.08)
    arrow(77.8, 32.0, 82.7, 15.5, BLUE, rad=0.08)
    arrow(77.8, 19.5, 82.7, 12.8, TEAL)

    # Analyzer feedback routed cleanly below bottom boxes (y=-1.4)
    ax.plot([11.5, 11.5, 94.5], [2.2, -1.4, -1.4], color=MUTED, lw=1.0, ls="-", zorder=3)
    arrow(94.5, -1.4, 94.5, 2.2, MUTED, lw=1.0)
    ax.text(53.0, -2.55, "Delayed analyzer sample $y_{t_s}$ ($t_s \\leq t$) to feedback & $H=0\\,\\mathrm{s}$ checks", ha="center", va="center", fontsize=5.8, color=MUTED)

    return fig


# ---------------------------------------------------------------------------
# Figure 2: Causal issue timing & delayed analyzer feedback alignment
# ---------------------------------------------------------------------------
def fig2_forecast_timing():
    fig, ax = plt.subplots(figsize=(152 * MM, 54 * MM), layout="none")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
    ax.set(xlim=(0, 1), ylim=(0, 1.12))
    ax.axis("off")

    ts_prev, ts, issue, target, end = 0.14, 0.36, 0.59, 0.87, 0.97
    y0 = 0.25
    # Left window: solid cool; right window: warm with subtle diagonal hatching for grayscale contrast
    ax.add_patch(plt.Rectangle((0.035, y0), issue - 0.035, 0.135, facecolor=COOL, alpha=0.88, edgecolor="none"))
    ax.add_patch(plt.Rectangle((issue, y0), target - issue, 0.135, facecolor=WARM, alpha=0.92, edgecolor=CORAL, hatch="///", lw=0.4))
    ax.add_patch(plt.Rectangle((ts_prev, y0 - 0.055), ts - ts_prev, 0.055, facecolor="#E8EEF8", edgecolor=BLUE, lw=0.65))

    ax.annotate("", (end, y0), (0.035, y0), arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.9})
    ax.vlines([ts_prev, ts, issue, target], y0 - 0.03, [0.52, 0.52, 0.84, 0.54], ls="--", color=MUTED, lw=0.75)

    ax.scatter(ts_prev, y0, marker="s", s=24, facecolor="white", edgecolor=DEEP_BLUE, lw=0.9, zorder=5)
    ax.scatter(ts, y0, marker="s", s=28, facecolor=TEAL, edgecolor=INK, lw=0.6, zorder=5)
    ax.scatter(issue, y0, marker="o", s=30, facecolor=BLUE, edgecolor=INK, lw=0.6, zorder=6)
    ax.scatter(target, y0, marker="D", s=30, facecolor=CORAL, edgecolor=INK, lw=0.6, zorder=6)

    # Arc placed clearly above labels between ts and issue
    fb = FancyArrowPatch(
        (ts, 0.72),
        (issue - 0.015, 0.76),
        arrowstyle="-|>,head_length=4,head_width=2.3",
        color=TEAL,
        lw=1.15,
        connectionstyle="arc3,rad=-0.26",
        zorder=5,
    )
    ax.add_patch(fb)

    ax.text((ts_prev + ts) / 2, y0 - 0.028, r"Pair $L$", ha="center", va="center", fontsize=6.4, color=DEEP_BLUE)
    ax.text(ts_prev, 0.55, "Prior forecast\n" + r"$\hat{y}_{t_s\mid t_s-L}$", ha="center", va="bottom", fontsize=6.6)
    ax.text(ts, 0.55, "Delayed sample\n" + r"$y_{t_s}$ ($t_s \leq t$)", ha="center", va="bottom", fontsize=6.6, color="#2D5E59", fontweight="bold")
    ax.text(0.455, 0.99, r"Smith residual $e_{t_s} = y_{t_s} - \hat{y}_{t_s\mid t_s-L}$ ($\alpha \in (0,1]$)", ha="center", va="center", fontsize=6.7, color="#2D5E59")
    ax.text(issue + 0.015, 0.87, r"Issue at $t$", ha="left", va="center", fontweight="bold", fontsize=7.5)
    ax.text(target, 0.57, "Target / analyzer\nrecord at $t+L$", ha="center", va="bottom", fontsize=6.6)
    ax.text(
        (ts + issue) / 2 + 0.024,
        0.415,
        r"Causal O$_2$ & flame history ($\leq t$)",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=SLATE,
        bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.5),
    )
    ax.text(
        (issue + target) / 2,
        y0 + 0.068,
        r"Nominal lead $L$",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6),
    )

    ax.text(ts_prev, 0.095, r"$t_s-L$", ha="center", va="center", fontsize=7.4)
    ax.text(ts, 0.095, r"$t_s$", ha="center", va="center", fontsize=7.4)
    ax.text(issue, 0.095, r"$t$", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.text(target, 0.095, r"$t+L$", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.text(end, 0.095, "Time", ha="right", va="center", color=MUTED, fontsize=7.4)
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Real-data spectral anomalies in h06 (2x2)
# ---------------------------------------------------------------------------
def fig3_spectral_anomalies():
    heats = load_heats()
    h6 = heats["h06"]
    lam = h6.lam
    x = h6.spectra

    sp = spatial(x, lam, 2.0)
    tm = temporal(x, 3.0, causal=True)
    pulse = flags_from(sp, tm, 6.0, x)
    pr, pc = np.where(pulse)
    best_score, best_rc = -1.0, (int(pr[0]), int(pc[0]))
    for r, c in zip(pr, pc):
        if 400.0 <= lam[c] <= 950.0 and 5 <= c <= len(lam) - 6 and x[r, c] > 8000:
            nbr = np.median(np.r_[x[r, c - 4 : c], x[r, c + 1 : c + 5]])
            score = abs(x[r, c] - nbr)
            if score > best_score:
                best_score = score
                best_rc = (int(r), int(c))
    p_row, p_col = best_rc
    repaired_p = repair(x, (~np.isfinite(x)) | pulse | (x == CEIL), lam, causal=True, skip_ceiling=True)

    k_win = (lam >= 756.0) & (lam <= 780.0)
    k_peak_idx = int(np.argmin(np.abs(lam - 766.49)))
    best_k_row = (
        int(
            np.argmax(
                [
                    x[r, k_peak_idx]
                    if (np.all(x[r, k_win] < CEIL) and not np.any(pulse[r, k_win]))
                    else -1.0
                    for r in range(120, len(x) - 120)
                ]
            )
        )
        + 120
    )

    n_row = 320
    left_n, end_n = 1208, 1229
    clean_n = (~pulse[n_row]) & (x[n_row] != CEIL) & np.isfinite(x[n_row])
    vals_qp, status_qp, _ = shoulder(lam, x[n_row], clean_n, left_n, end_n, CEIL)
    if status_qp != "shape_supported":
        raise RuntimeError(f"Unexpected QP status on h06 row 321: {status_qp}")
    w_row = 378
    left_w, end_w = 1345, 1391

    fig, axes = plt.subplots(2, 2, figsize=(164 * MM, 114 * MM), layout="none")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.10, hspace=0.40, wspace=0.26)

    # (a) Impulse spike
    ax = axes[0, 0]
    w_a = slice(max(0, p_col - 22), min(len(lam), p_col + 23))
    ax.plot(lam[w_a], x[p_row, w_a] / 1e3, color=CORAL, lw=1.2, ls="--", label="Raw spike")
    ax.plot(lam[w_a], repaired_p[p_row, w_a] / 1e3, color=DEEP_BLUE, lw=1.25, label="MAD repaired")
    ax.scatter([lam[p_col]], [x[p_row, p_col] / 1e3], color=CORAL, edgecolor=INK, s=28, zorder=5)
    ax.set_title(f"(a) Impulse filtered (h06 row {p_row + 1})", loc="left")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"Intensity ($10^3$ W/cm$^2$)")
    style_axes(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=GRID)

    # (b) Persistent K I doublet — place legend upper left + raise ylim headroom
    ax = axes[0, 1]
    yk = x[best_k_row, k_win] / 1e3
    ax.plot(lam[k_win], yk, color=DEEP_BLUE, lw=1.25, label="Retained spectrum")
    ax.axvline(766.49, color=TEAL, ls=":", lw=1.1, label="K I 766.5 / 769.9 nm")
    ax.axvline(769.90, color=TEAL, ls=":", lw=1.1)
    ax.set_ylim(float(np.min(yk)) - 3.0, float(np.max(yk)) + 8.0)
    ax.set_title(f"(b) K I doublet kept (h06 row {best_k_row + 1})", loc="left")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"Intensity ($10^3$ W/cm$^2$)")
    style_axes(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=GRID, fontsize=6.5)

    # (c) Narrow clip <= 8 nm — place legend upper left with generous headroom
    ax = axes[1, 0]
    w_c = slice(left_n - 18, end_n + 19)
    lam_c = lam[w_c]
    raw_c = x[n_row, w_c].copy()
    qp_c = raw_c.copy()
    qp_c[18 : 18 + (end_n - left_n)] = vals_qp
    ax.axvspan(lam[left_n], lam[end_n - 1], color=COOL, alpha=0.60, label=f"Clip ({lam[end_n-1]-lam[left_n]:.2f} nm)")
    ax.plot(lam_c, qp_c / 1e3, color=CORAL, lw=1.4, ls="--", label="Shoulder QP")
    ax.plot(lam_c, raw_c / 1e3, color=DEEP_BLUE, lw=1.3, label="Lower-bound floor")
    ax.axhline(CEIL / 1e3, color=MUTED, ls=":", lw=0.8)
    ax.set_ylim(float(np.min(raw_c)) / 1e3 - 0.8, max(float(np.max(qp_c)) / 1e3, 68.5) + 1.8)
    ax.set_title(r"(c) Narrow clip $\leq 8$ nm (h06 row 321)", loc="left")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"Intensity ($10^3$ W/cm$^2$)")
    style_axes(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=GRID, fontsize=6.4)

    # (d) Wide clip > 8 nm — place legend lower left in empty corner
    ax = axes[1, 1]
    w_d = slice(left_w - 22, end_w + 23)
    yd = x[w_row, w_d] / 1e3
    ax.axvspan(lam[left_w], lam[end_w - 1], color=WARM, alpha=0.68, label=f"Wide ({lam[end_w-1]-lam[left_w]:.2f} nm)")
    ax.plot(lam[w_d], yd, color=DEEP_BLUE, lw=1.35, label=r"Floor ($C=65.5\times10^3$)")
    ax.axhline(CEIL / 1e3, color=MUTED, ls=":", lw=0.8)
    ax.set_ylim(float(np.min(yd)) - 2.0, CEIL / 1e3 + 3.2)
    ax.set_title(r"(d) Wide clip $> 8$ nm (h06 row 379)", loc="left")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"Intensity ($10^3$ W/cm$^2$)")
    style_axes(ax)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=GRID, fontsize=6.4)
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Optical span collapse (T_nom -> T_O2) and post-blow O2 breaks
# ---------------------------------------------------------------------------
def fig4_clock_and_breaks():
    p1_csv = REPO / "results" / "task2_reaudit" / "p1_timebase_independence.csv"
    with p1_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    heats_p1 = [r["heat"] for r in rows]
    dur_nom = [float(r["dur_opt_nom_20_30_s"]) for r in rows]
    dur_o2 = [float(r["dur_opt_o2_20_30_s"]) for r in rows]

    raw_heats = load_heats()
    fig, axes = plt.subplots(1, 2, figsize=(166 * MM, 72 * MM), layout="none")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.19, wspace=0.26)

    # (a) Optical active-blow span T_nom (hatched) vs T_O2 (solid)
    ax = axes[0]
    xi = np.arange(len(heats_p1))
    w = 0.37
    ax.bar(xi - w / 2, dur_nom, width=w, color=CORAL, edgecolor=DEEP_CORAL, hatch="///", lw=0.7, label=r"$T_{\mathrm{nom}}$ (CV = 15.7%)")
    ax.bar(xi + w / 2, dur_o2, width=w, color=DEEP_BLUE, edgecolor=INK, lw=0.55, label=r"$T_{\mathrm{O_2}}$ (CV = 3.5%)")
    ax.set_xticks(xi)
    ax.set_xticklabels(heats_p1)
    ax.set_ylim(0, 880)
    ax.set_ylabel("Optical active-blow span (s)")
    ax.set_xlabel("Heat index")
    ax.set_title("(a) Pure optical blow span across clocks", loc="left")
    style_axes(ax, grid_axis="y")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=GRID)

    # (b) Raw cumulative O2 increments around breaks with headroom and dashed vs solid lines
    ax = axes[1]
    for hn, brk, col, mkr, ls, lbl in (
        ("h05", 752, DEEP_CORAL, "D", "--", r"h05 (row 752, $\Delta O = 54.91\ \mathrm{m}^3$)"),
        ("h07", 1435, DEEP_BLUE, "o", "-", r"h07 (row 1435, $\Delta O = 30.22\ \mathrm{m}^3$)"),
    ):
        o = raw_heats[hn].o
        do = np.diff(o)
        rel = np.arange(-120, min(len(do) - brk + 1, 25))
        idx = (brk - 1) + rel
        ax.plot(rel, do[idx], color=col, lw=1.45, ls=ls, label=lbl, zorder=4)
        ax.scatter([0], [do[brk - 1]], marker=mkr, s=36, color=CORAL if hn == "h05" else BLUE, edgecolor=INK, lw=0.65, zorder=5)
    ax.axvline(0, color=MUTED, ls=":", lw=0.95, label="Post-blow break")
    ax.set_xlim(-122, 30)
    ax.set_ylim(-2, 70)
    ax.set_xlabel("Sample offset relative to post-blow break (rows)")
    ax.set_ylabel(r"Step cumulative $\mathrm{O}_2$ jump $\Delta O$ ($\mathrm{m}^3$/row)")
    ax.set_title(r"(b) Raw cumulative $\mathrm{O}_2$ post-blow breaks", loc="left")
    style_axes(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=GRID, fontsize=6.4)
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Paired per-heat MAE deltas (HGB+spectra & V3 reliability gate)
# ---------------------------------------------------------------------------
def paired_deltas(study: str, treatment: str, control: str) -> dict[str, list[float]]:
    with (RESULTS / f"ablation_{study}_per_heat.csv").open(newline="") as stream:
        rows = {
            (r["species"], r["heat"], r["model"]): (float(r["mae"]), int(r["n"]))
            for r in csv.DictReader(stream)
            if r["domain"] == "matched" and r["model"] in (treatment, control)
        }
    deltas = {}
    for gas in GASES:
        deltas[gas] = []
        for heat in HEATS:
            treated, n_treated = rows[gas, heat, treatment]
            baseline, n_baseline = rows[gas, heat, control]
            if n_treated != n_baseline:
                raise ValueError(f"Mismatched support: {study} {gas} {heat}")
            deltas[gas].append(treated - baseline)
    return deltas


def fig5_paired_effects():
    studies = (
        ("Flame spectra added", paired_deltas("spectral", "process_spectra", "process")),
        ("Reliability gate enabled", paired_deltas("gate", "v3_gate", "v3_no_reliability")),
    )
    fig, axes = plt.subplots(2, 2, figsize=(150 * MM, 134 * MM), layout="none")
    fig.subplots_adjust(left=0.105, right=0.98, top=0.925, bottom=0.185, hspace=0.44, wspace=0.15)
    for i, (label, series) in enumerate(studies):
        all_values = [0.0, *(v for vals in series.values() for v in vals)]
        lower, upper = min(all_values), max(all_values)
        pad = max((upper - lower) * 0.09, 0.1)
        limits = (lower - pad, upper + pad)
        for j, (gas, display) in enumerate(GASES.items()):
            ax = axes[i, j]
            y = list(range(len(HEATS)))
            values = series[gas]
            ax.axhspan(3.52, 4.48, color=WARM, alpha=0.65, lw=0, zorder=0)
            ax.axvline(0, color=MUTED, lw=0.85, ls="--", zorder=2)
            ax.grid(axis="x", color=GRID, lw=0.55)
            ax.hlines(y, 0, values, color=COOL, lw=1.35, zorder=3)
            ax.scatter(
                [v for k, v in enumerate(values) if k != 4],
                [k for k in y if k != 4],
                marker="o",
                s=22,
                facecolor=BLUE,
                edgecolor=INK,
                lw=0.45,
                zorder=4,
            )
            ax.scatter(values[4], 4, marker="D", s=32, facecolor=CORAL, edgecolor=INK, lw=0.55, zorder=5)
            ax.set(xlim=limits, ylim=(9.55, -0.55), yticks=y)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_yticklabels(HEATS if j == 0 else [""] * len(y))
            ax.tick_params(axis="y", length=0, pad=3)
            ax.tick_params(axis="x", length=2, pad=3, color=MUTED)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(MUTED)
            panel = "abcd"[2 * i + j]
            ax.set_title(f"({panel}) {display}: {label}", loc="left", pad=7)
    fig.supxlabel(r"$\Delta$ MAE: treatment minus control (m$^3$/s)", x=0.54, y=0.092, fontsize=8.2)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="none", mfc=BLUE, mec=INK, mew=0.5, markersize=4.5, label="Regular heats (Reg-9)"),
            Line2D([], [], marker="D", ls="none", mfc=CORAL, mec=INK, mew=0.55, markersize=5, label="Atypical heat h05"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.008),
        frameon=False,
        ncol=2,
        handletextpad=0.4,
        columnspacing=1.4,
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Multi-family comparison (Reg-9 vs h05, process vs +spectra)
# ---------------------------------------------------------------------------
def fig6_baseline_comparison():
    by_smh = {}
    with (RESULTS / "extra_baselines_per_heat.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["domain"] == "matched":
                by_smh.setdefault((r["species"], r["model"]), {})[r["heat"]] = float(r["mae"])
    stats = {
        (sp, mod): (float(np.mean([hmap[h] for h in HEATS if h != "h05"])), float(hmap["h05"]))
        for (sp, mod), hmap in by_smh.items()
    }

    v3_ref = {}
    for sp in ("CO", "CO2"):
        with (RESULTS / "ablation_gate_per_heat.csv").open(newline="") as f:
            grows = {
                r["heat"]: float(r["mae"])
                for r in csv.DictReader(f)
                if r["domain"] == "matched" and r["species"] == sp and r["model"] == "v3_gate"
            }
        v3_ref[sp] = (float(np.mean([grows[h] for h in HEATS if h != "h05"])), grows["h05"])

    families = [("HGB", "hgb"), ("JITL", "jitl"), ("TDNN", "tdnn"), ("SGPR", "sgpr"), ("PLS", "pls")]
    fig, axes = plt.subplots(2, 2, figsize=(168 * MM, 118 * MM), layout="none")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.145, hspace=0.38, wspace=0.18)

    caps = {
        ("CO", 0): 11.2,
        ("CO", 1): 23.0,
        ("CO2", 0): 4.2,
        ("CO2", 1): 15.5,
    }

    xi = np.arange(len(families))
    bw = 0.36
    for r_idx, (sp, sp_disp) in enumerate([("CO", "CO"), ("CO2", r"CO$_2$")]):
        for c_idx, scope in enumerate(["Reg-9 mean", "Atypical h05"]):
            ax = axes[r_idx, c_idx]
            cap = caps[sp, c_idx]
            vals_p = [stats[sp, f"{stem}_process"][c_idx] for _, stem in families]
            vals_s = [stats[sp, f"{stem}_process_spectra"][c_idx] for _, stem in families]

            bars_p = ax.bar(
                xi - bw / 2,
                np.minimum(vals_p, cap),
                width=bw,
                color=BLUE,
                edgecolor=DEEP_BLUE,
                lw=0.65,
                zorder=3,
            )
            bars_s = ax.bar(
                xi + bw / 2,
                np.minimum(vals_s, cap),
                width=bw,
                color=CORAL,
                edgecolor=DEEP_CORAL,
                hatch="///",
                lw=0.65,
                zorder=3,
            )

            v3_val = v3_ref[sp][c_idx]
            ax.axhline(v3_val, color=TEAL, lw=1.25, ls="--", zorder=4)

            # Staggered white-halo labels preventing collisions and dashed-line crossings
            for b_p, b_s, rp, rs in zip(bars_p, bars_s, vals_p, vals_s):
                cp, cs = rp > cap, rs > cap
                yp_top, ys_top = min(rp, cap), min(rs, cap)
                dy_p = cap * 0.025
                dy_s = cap * 0.025
                # If both bars are capped (like TDNN CO h05), vertically stagger labels cleanly
                if cp and cs:
                    dy_s = cap * 0.11
                elif abs(yp_top - ys_top) < cap * 0.07:
                    # Slight vertical offset if nearly equal heights so numbers never collide
                    dy_s = cap * 0.055 if ys_top >= yp_top else cap * 0.02
                    dy_p = cap * 0.055 if yp_top > ys_top else cap * 0.02

                for b, rv, dy, col, clipped, x_nudge in (
                    (b_p, rp, dy_p, DEEP_BLUE, cp, -0.025),
                    (b_s, rs, dy_s, DEEP_CORAL, cs, +0.025),
                ):
                    if clipped:
                        b.set_hatch("xxx")
                        b.set_linewidth(1.1)
                    lbl = f"{rv:.1f}*" if clipped else f"{rv:.2f}"
                    ax.text(
                        b.get_x() + b.get_width() / 2 + x_nudge,
                        min(rv, cap) + dy,
                        lbl,
                        ha="center",
                        va="bottom",
                        fontsize=5.5,
                        fontweight="bold" if clipped else "normal",
                        color=col,
                        bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.25),
                        zorder=6,
                    )

            ax.set_xticks(xi)
            ax.set_xticklabels([n for n, _ in families])
            ax.set_ylim(0, cap * 1.24)
            if c_idx == 0:
                ax.set_ylabel(f"{sp_disp} Matched MAE (m$^3$/s)")
            panel = "abcd"[2 * r_idx + c_idx]
            ax.set_title(f"({panel}) {sp_disp}: {scope}", loc="left")
            ax.text(
                0.98,
                0.96,
                f"V3 MoE = {v3_val:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.4,
                fontweight="bold",
                color="#2D5E59",
                bbox=dict(fc="white", ec=TEAL, alpha=0.92, pad=0.35, lw=0.65),
                zorder=6,
            )
            style_axes(ax, grid_axis="y")

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor=DEEP_BLUE, lw=0.7, label="Process only"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CORAL, edgecolor=DEEP_CORAL, hatch="///", lw=0.7, label="Process + spectra (///; xxx if > cap)"),
        Line2D([], [], color=TEAL, ls="--", lw=1.35, label="V3 MoE (gated reference)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.53, 0.032), ncol=3, frameon=False, fontsize=6.9, columnspacing=1.4)
    fig.text(0.53, 0.008, "* Hatched xxx bars exceed panel scale; exact MAE value printed above each bar.", ha="center", va="center", fontsize=6.4, color=MUTED)
    return fig


# ---------------------------------------------------------------------------
# Figure 7: Held-out prediction traces for h04 (regular) and h05 (atypical)
# ---------------------------------------------------------------------------
def fig7_heldout_traces():
    heats = load_heats()
    spec_npz = np.load(RESULTS / "ablation_spectral_predictions.npz")
    gate_npz = np.load(RESULTS / "ablation_gate_predictions.npz")
    leads = {"CO": {"h04": round(36.5 / DT), "h05": round(35.5 / DT)}, "CO2": {"h04": round(31.5 / DT), "h05": round(32.0 / DT)}}

    fig, axes = plt.subplots(2, 2, figsize=(164 * MM, 112 * MM), layout="none")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.145, hspace=0.36, wspace=0.16)

    for r_idx, (sp, sp_disp) in enumerate([("CO", "CO"), ("CO2", r"CO$_2$")]):
        for c_idx, hn in enumerate(["h04", "h05"]):
            ax = axes[r_idx, c_idx]
            lead = leads[sp][hn]
            t_target = heats[hn].t[lead:]
            y_true = heats[hn].gas[sp][lead:]
            y_proc = spec_npz[f"{sp}__{hn}__process"]
            y_spec = spec_npz[f"{sp}__{hn}__process_spectra"]
            y_v3 = gate_npz[f"{sp}__{hn}__v3_gate"]
            ok = spec_npz[f"{sp}__{hn}__matched"].astype(bool)

            if hn == "h05":
                t_break = heats["h05"].t[752]
                ax.axvspan(t_break, t_target[-1], color=WARM, alpha=0.55, zorder=0, label="Post-blow break (row > 752)")
                ax.axvline(t_break, color=DEEP_CORAL, ls=":", lw=0.95, zorder=1)

            ax.plot(t_target, y_true, color=INK, lw=1.35, label="Analyzer target", zorder=3)
            ax.plot(t_target[ok], y_proc[ok], color=DEEP_BLUE, lw=1.15, ls="-", alpha=0.95, label="HGB (process)", zorder=4)
            ax.plot(t_target[ok], y_spec[ok], color=CORAL, lw=1.20, ls="-.", alpha=0.98, label="HGB (+spectra)", zorder=5)
            ax.plot(t_target[ok], y_v3[ok], color=TEAL, lw=1.05, ls="--", alpha=0.95, label="V3 MoE (gated)", zorder=6)

            panel = "abcd"[2 * r_idx + c_idx]
            desc = "Regular heat h04" if hn == "h04" else "Atypical heat h05"
            ax.set_title(f"({panel}) {sp_disp} — {desc} (lead {lead * DT:.1f} s)", loc="left")
            if r_idx == 1:
                ax.set_xlabel("Target blow time (s)")
            if c_idx == 0:
                ax.set_ylabel(f"{sp_disp} rate (m$^3$/s)")
            style_axes(ax)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.012), ncol=5, frameon=False, fontsize=6.8, columnspacing=1.0)
    return fig


# ---------------------------------------------------------------------------
# Figure 8: Smith delayed-feedback Pareto frontier across periods P
# ---------------------------------------------------------------------------
def fig8_smith_frontier():
    sf = json.loads((RESULTS / "smith_and_fault_jpc.json").read_text(encoding="utf-8"))
    periods = ["0", "30", "60", "120"]
    x_pos = np.arange(5)

    fig, axes = plt.subplots(1, 2, figsize=(164 * MM, 74 * MM), layout="none")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.28, wspace=0.28)

    y_limits = {"CO": (2.55, 10.3), "CO2": (0.82, 3.10)}

    for idx, (sp, sp_disp) in enumerate([("CO", "CO"), ("CO2", r"CO$_2$")]):
        ax = axes[idx]
        sr = sf["smith_replay"][sp]
        cont_mae = sr["v3_gate"]["0"]["trimmed_common"]["hold_continuous"]["mae"]
        ax.axhline(cont_mae, color=SLATE, ls=":", lw=1.15, label="Continuous analyzer hold")

        zoh_vals = [sr["v3_gate"][p]["trimmed_common"]["hold_same_period"]["mae"] for p in periods]
        ax.plot(x_pos[:4], zoh_vals, color=MUTED, ls="-.", marker="x", ms=5, lw=1.1, label="Same-period ZOH hold")

        # Staggered vertical offsets at P=0 placed cleanly to the left (x = -0.10)
        p0_offsets = {"hgb_process": 0.0, "hgb_process_spectra": 0.0, "v3_gate": 0.0}
        if sp == "CO":
            p0_offsets = {"hgb_process": -0.05, "hgb_process_spectra": -0.02, "v3_gate": +0.18}
        else:
            p0_offsets = {"hgb_process": -0.02, "hgb_process_spectra": +0.02, "v3_gate": +0.04}

        for mkey, lbl, col, mkr in (
            ("hgb_process", "HGB (process) + Smith", DEEP_BLUE, "o"),
            ("hgb_process_spectra", "HGB (+spectra) + Smith", CORAL, "^"),
            ("v3_gate", "V3 MoE + Smith", TEAL, "s"),
        ):
            vals = [sr[mkey][p]["trimmed_common"]["feedback"]["mae"] for p in periods]
            vals.append(sr[mkey]["0"]["trimmed_common"]["open_loop"]["mae"])
            ax.plot(x_pos, vals, color=col, marker=mkr, ms=4.8, lw=1.45, label=lbl, zorder=4)
            ax.text(
                -0.12,
                vals[0] + p0_offsets[mkey],
                f"{vals[0]:.2f}",
                ha="right",
                va="center",
                fontsize=6.2,
                color=col,
                fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.25),
                zorder=6,
            )

        ax.text(
            0.98,
            0.06,
            f"Cont. hold = {cont_mae:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.3,
            color=SLATE,
            bbox=dict(fc="white", ec=GRID, alpha=0.92, pad=0.35),
        )
        ax.set_xlim(-0.58, 4.30)
        ax.set_ylim(*y_limits[sp])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["0 s", "30 s", "60 s", "120 s", r"Open ($\infty$)"])
        ax.set_xlabel("Analyzer feedback period $P$")
        ax.set_ylabel(f"{sp_disp} MAE on trimmed support (m$^3$/s)")
        ax.set_title(f"({'ab'[idx]}) {sp_disp} delayed-feedback replay", loc="left")
        style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.015), ncol=3, frameon=False, fontsize=6.7, columnspacing=1.2)
    return fig


# ---------------------------------------------------------------------------
# Figure 9: H=0 s Fault Detection Delays & LOHO Healthy FAR Heatmap
# ---------------------------------------------------------------------------
def fig9_fault_monitoring():
    sf = json.loads((RESULTS / "smith_and_fault_jpc.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(172 * MM, 82 * MM), layout="none", gridspec_kw={"width_ratios": [1.0, 1.28]})
    fig.subplots_adjust(left=0.07, right=0.945, top=0.84, bottom=0.25, wspace=0.45)

    # (a) Simulated h01 fault delays across 8 scenarios (CO & CO2)
    ax = axes[0]
    scen = [
        ("Zero", "CO", "zero"), ("Stuck", "CO", "stuck"), ("Drift", "CO", "drift"), ("Half", "CO", "half_after_300s"),
        ("Zero", "CO2", "zero"), ("Stuck", "CO2", "stuck"), ("Drift", "CO2", "drift"), ("Half", "CO2", "half_after_300s"),
    ]
    det_names = [
        ("HW Layer 1", SLATE, ""),
        ("V3 MoE (gated)", TEAL, ".."),
        ("HGB (process)", BLUE, "//"),
        ("HGB (+spectra)", CORAL, "xx"),
    ]
    mat = np.full((len(scen), 4), np.nan)
    hw_h01 = {("CO", "zero"): 34.0, ("CO", "stuck"): 30.0, ("CO2", "zero"): 35.0, ("CO2", "stuck"): 30.0}
    for i, (_, sp, fkey) in enumerate(scen):
        mat[i, 0] = hw_h01.get((sp, fkey), np.nan)
        for m_i, mname in enumerate(("v3_gate", "hgb_process", "hgb_process_spectra"), start=1):
            node = sf["fault_monitoring"][sp]["sequential_models"][mname]["faults"][fkey]["sequential"]
            sub = node["gated"] if "gated" in node else node["ungated"]
            d = sub["detection_delay_s"]
            mat[i, m_i] = np.nan if d is None else float(d)

    xi = np.arange(len(scen))
    bw = 0.2
    for d_i, (dname, col, hatch) in enumerate(det_names):
        offs = (d_i - 1.5) * bw
        vals = mat[:, d_i]
        for x0, v in zip(xi, vals):
            if np.isfinite(v):
                ax.bar(x0 + offs, v, width=bw, color=col, edgecolor=INK, hatch=hatch, lw=0.45, zorder=3)
            else:
                if d_i >= 1 and scen[x0][2] == "stuck" and scen[x0][1] == "CO2":
                    ax.text(x0 + offs, 6.0, "ND", ha="center", va="bottom", fontsize=5.2, rotation=90, color=DEEP_CORAL, fontweight="bold")
    ax.axvline(3.5, color=MUTED, ls="--", lw=0.85)
    ax.text(1.5, 256, "CO faults", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    ax.text(5.5, 256, r"CO$_2$ faults", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    ax.set_xticks(xi)
    ax.set_xticklabels([s[0] for s in scen], fontsize=6.5)
    ax.set_ylim(0, 275)
    ax.set_ylabel("Detection delay after onset (s)")
    ax.set_xlabel("Simulated h01 fault scenario")
    ax.set_title("(a) Simulated fault detection delays\n(ND = undetected)", loc="left", fontsize=7.8)
    style_axes(ax, grid_axis="y")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=INK, hatch=h, lw=0.45, label=n) for n, c, h in det_names]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.015), ncol=4, frameon=False, fontsize=6.6, columnspacing=1.1)

    # (b) Healthy LOHO FAR heatmap (%)
    ax = axes[1]
    heats_val = [f"h{i:02}" for i in range(2, 11)]
    cols_lbl = heats_val + ["Med", "Max"]
    row_specs = [
        ("HW Zero (CO)", "hw", "CO", "zero"),
        (r"HW Zero (CO$_2$)", "hw", "CO2", "zero"),
        ("V3 Gated (CO)", "seq", "CO", "v3_gate"),
        (r"V3 Gated (CO$_2$)", "seq", "CO2", "v3_gate"),
        ("HGB-proc (CO)", "seq", "CO", "hgb_process"),
        (r"HGB-proc (CO$_2$)", "seq", "CO2", "hgb_process"),
    ]
    hmap = np.zeros((len(row_specs), len(cols_lbl)))
    for r_i, (_, kind, sp, key) in enumerate(row_specs):
        if kind == "hw":
            node = sf["fault_monitoring"][sp]["hardware_false_alarm"][key]
        else:
            seq_node = sf["fault_monitoring"][sp]["sequential_models"][key]["healthy_far"]
            sub_node = seq_node["gated"] if "gated" in seq_node else seq_node["ungated"]
            node = sub_node["loho"]
        for c_i, hn in enumerate(heats_val):
            hmap[r_i, c_i] = 100.0 * node["by_heat"][hn]["alarm_fraction"]
        hmap[r_i, len(heats_val)] = 100.0 * node["median"]
        hmap[r_i, len(heats_val) + 1] = 100.0 * node["max"]

    cmap = LinearSegmentedColormap.from_list("far_pal", ["#FFFFFF", COOL, BLUE, CORAL])
    im = ax.imshow(np.clip(hmap, 0, 35), aspect="auto", cmap=cmap, vmin=0, vmax=35)
    ax.set_xticks(np.arange(len(cols_lbl)))
    ax.set_xticklabels(cols_lbl, fontsize=6.2)
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=6.6)
    ax.axvline(len(heats_val) - 0.5, color=INK, lw=0.8)
    for r_i in range(hmap.shape[0]):
        for c_i in range(hmap.shape[1]):
            v = hmap[r_i, c_i]
            txt_col = "white" if v > 22 else INK
            ax.text(c_i, r_i, f"{v:.1f}", ha="center", va="center", fontsize=5.6, color=txt_col, fontweight="bold" if c_i >= len(heats_val) else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Healthy alarm fraction (%)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.3)
    ax.set_title(r"(b) Healthy LOHO false-alarm rate (%)" + "\n" + r"across held-out heats h02–h10", loc="left", fontsize=7.8)
    return fig


def fig10_stress_and_stages():
    with open(RESULTS / "phase3_diagnostics.json", encoding="utf-8") as fh:
        d = json.load(fh)
    st = d["stress_tests"]
    ms = d["metallurgical_stages"]
    sw = d["smith_alpha_sweep"]

    fig, axes = plt.subplots(2, 2, figsize=(172 * MM, 118 * MM), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.08, wspace=0.07, hspace=0.10)

    # (a) Reg-9 clock compression (gamma = 1.0, 1.5, 2.0)
    ax = axes[0, 0]
    gammas = [1.0, 1.5, 2.0]
    sc_keys = ["clean", "clock_1p5x", "clock_2p0x"]
    co_proc = [st["CO"][k]["hgb_spec_vs_proc"]["ctrl_mean"] for k in sc_keys]
    co_spec = [st["CO"][k]["hgb_spec_vs_proc"]["treat_mean"] for k in sc_keys]
    co2_proc = [st["CO2"][k]["hgb_spec_vs_proc"]["ctrl_mean"] for k in sc_keys]
    co2_spec = [st["CO2"][k]["hgb_spec_vs_proc"]["treat_mean"] for k in sc_keys]
    ax.plot(gammas, co_proc, "-o", color=BLUE, lw=1.6, ms=5.0, label="CO HGB (process)")
    ax.plot(gammas, co_spec, "-s", color=CORAL, lw=1.6, ms=5.0, label="CO HGB (+spectra)")
    ax.plot(gammas, co2_proc, "--^", color=DEEP_BLUE, lw=1.4, ms=5.0, label=r"CO$_2$ HGB (process)")
    ax.plot(gammas, co2_spec, "--D", color=DEEP_CORAL, lw=1.4, ms=4.8, label=r"CO$_2$ HGB (+spectra)")
    ax.annotate("8/9 W (p=0.0078)", xy=(2.0, co_spec[-1]), xytext=(1.22, 7.65),
                fontsize=6.2, color=DEEP_CORAL, arrowprops={"arrowstyle": "->", "color": DEEP_CORAL, "lw": 0.8})
    ax.annotate("9/9 W (p=0.0039)", xy=(2.0, co2_spec[-1]), xytext=(1.34, 4.45),
                fontsize=6.2, color=DEEP_CORAL, arrowprops={"arrowstyle": "->", "color": DEEP_CORAL, "lw": 0.8})
    style_axes(ax)
    ax.set_xticks(gammas)
    ax.set_xticklabels([r"1.0$\times$", r"1.5$\times$", r"2.0$\times$"])
    ax.set_xlabel(r"Clock compression factor $\gamma$ across Reg-9")
    ax.set_ylabel(r"Reg-9 matched MAE ($\mathrm{m^3/s}$)")
    ax.set_ylim(1.2, 11.4)
    ax.legend(frameon=False, fontsize=6.0, loc="upper left", ncol=2, handlelength=1.7, columnspacing=0.8)
    ax.set_title(r"(a) Reg-9 clock compression rescue ($N=9$)", loc="left", fontsize=8.0)

    # (b) Reg-9 tail saturation (V3 gated vs V3 neutral on CO2)
    ax = axes[0, 1]
    sat_levels = [0, 30, 60, 100]
    sat_keys = ["clean", "opt_sat_30", "opt_sat_60", "opt_sat_100"]
    v3_g = [st["CO2"][k]["v3_gate_vs_neutral"]["treat_mean"] for k in sat_keys]
    v3_n = [st["CO2"][k]["v3_gate_vs_neutral"]["ctrl_mean"] for k in sat_keys]
    x_pos = np.arange(len(sat_levels))
    w = 0.34
    ax.bar(x_pos - w / 2, v3_g, w, color=BLUE, edgecolor=INK, lw=0.5, label=r"V3 MoE (gated)")
    ax.bar(x_pos + w / 2, v3_n, w, color=CORAL, edgecolor=INK, lw=0.5, hatch="///", label=r"V3 MoE (neutral $r=1$)")
    for xi, (vg, vn) in enumerate(zip(v3_g, v3_n)):
        ax.text(xi - w / 2, vg + 0.6, f"{vg:.2f}", ha="center", va="bottom", fontsize=6.2, color=DEEP_BLUE, fontweight="bold")
        ax.text(xi + w / 2, vn + 0.6, f"{vn:.1f}", ha="center", va="bottom", fontsize=6.2, color=DEEP_CORAL)
    style_axes(ax, "y")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0%", "30%", "60%", "100%"])
    ax.set_xlabel(r"Injected optical saturation over final fraction")
    ax.set_ylabel(r"Reg-9 CO$_2$ matched MAE ($\mathrm{m^3/s}$)")
    ax.set_ylim(0, 36.0)
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax.set_title(r"(b) Reg-9 CO$_2$ tail saturation collapse ($p=0.0039$)", loc="left", fontsize=8.0)

    # (c) Three-stage metallurgical CO2 MAE across Reg-9
    ax = axes[1, 0]
    stages = ["early", "main", "endblow"]
    st_lbls = ["Early ignition", "Main decarb.", "End-blow"]
    models = [
        ("hgb_process", "HGB (proc.)", BLUE, ""),
        ("hgb_process_spectra", "HGB (+spec.)", CORAL, "///"),
        ("jitl_process", "JITL (proc.)", COOL, ".."),
        ("v3_gate", "V3 MoE (gated)", TEAL, "xx"),
    ]
    xs = np.arange(len(stages))
    bw = 0.19
    for idx, (mkey, mlbl, col, hpat) in enumerate(models):
        vals = [ms["CO2"][mkey][sg]["reg9"] for sg in stages]
        bars = ax.bar(xs + (idx - 1.5) * bw, vals, bw, color=col, edgecolor=INK, lw=0.45, hatch=hpat, label=mlbl)
        y_stagger = 0.04 if idx % 2 == 0 else 0.19
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + y_stagger, f"{h:.2f}", ha="center", va="bottom", fontsize=4.9, color=INK)
    style_axes(ax, "y")
    ax.set_xticks(xs)
    ax.set_xticklabels(st_lbls)
    ax.set_ylabel(r"Reg-9 CO$_2$ MAE ($\mathrm{m^3/s}$)")
    ax.set_ylim(0, 3.60)
    ax.legend(frameon=False, fontsize=6.0, loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8)
    ax.set_title(r"(c) Three-stage metallurgical CO$_2$ error (Reg-9)", loc="left", fontsize=8.0)

    # (d) Smith EMA gain alpha sweep for HGB (process) on CO & CO2
    ax = axes[1, 1]
    alphas = ["0.10", "0.25", "0.50", "0.75", "1.00"]
    a_num = [0.10, 0.25, 0.50, 0.75, 1.00]
    ax2 = ax.twinx()
    p_specs = [
        ("30", BLUE, "-o", r"$P=30\ \mathrm{s}$ (CO, left)"),
        ("60", SLATE, "--s", r"$P=60\ \mathrm{s}$ (CO, left)"),
        ("120", CORAL, "-.^", r"$P=120\ \mathrm{s}$ (CO, left)"),
    ]
    for pkey, col, fmt, lbl in p_specs:
        yvals = [sw["CO"]["hgb_process"][al][pkey]["mae"] for al in alphas]
        ax.plot(a_num, yvals, fmt, color=col, lw=1.4, ms=4.5, label=lbl)
    co2_120 = [sw["CO2"]["hgb_process"][al]["120"]["mae"] for al in alphas]
    co2_30 = [sw["CO2"]["hgb_process"][al]["30"]["mae"] for al in alphas]
    ax2.plot(a_num, co2_30, ":D", color=DEEP_BLUE, lw=1.35, ms=4.2, label=r"$P=30\ \mathrm{s}$ (CO$_2$, right)")
    ax2.plot(a_num, co2_120, ":v", color=DEEP_CORAL, lw=1.35, ms=4.4, label=r"$P=120\ \mathrm{s}$ (CO$_2$, right)")
    style_axes(ax)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(MUTED)
    ax2.tick_params(axis="y", labelsize=6.8, colors=MUTED)
    ax.set_xticks(a_num)
    ax.set_xlabel(r"Smith EMA gain $\alpha$ ($\alpha=1.0$: canonical)")
    ax.set_ylabel(r"CO MAE ($\mathrm{m^3/s}$)")
    ax2.set_ylabel(r"CO$_2$ MAE ($\mathrm{m^3/s}$)", color=MUTED)
    ax.set_ylim(2.90, 5.45)
    ax2.set_ylim(0.85, 2.06)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.5, loc="lower left", ncol=2, handlelength=1.6, columnspacing=0.6)
    ax.set_title(r"(d) Smith gain $\alpha$ sweep ($\alpha=1.0$ optimal for $P \leq 60$ s)", loc="left", fontsize=8.0)
    return fig


def fig11_interpretability_gate():
    with open(RESULTS / "phase3_diagnostics.json", encoding="utf-8") as fh:
        d = json.load(fh)
    perm = d["permutation_importance"]
    z = np.load(RESULTS / "phase3_traces.npz")

    fig, axes = plt.subplots(2, 2, figsize=(172 * MM, 114 * MM), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.08, wspace=0.07, hspace=0.10)

    # Top row: V3 gate weights (w_F, w_S, w_P) for h06 & h05 on CO2
    for col_idx, (hid, title) in enumerate([
        ("h06", r"(a) Regular heat h06: V3 CO$_2$ gate weights"),
        ("h05", r"(b) Compressed heat h05: V3 CO$_2$ gate spectral rescue"),
    ]):
        ax = axes[0, col_idx]
        m = z[f"CO2__{hid}__matched"].astype(bool)
        t = z[f"CO2__{hid}__t"][m]
        w = z[f"CO2__{hid}__weights"][m]
        stack = ax.stackplot(
            t,
            w[:, 0],
            w[:, 1],
            w[:, 2],
            labels=[r"Fusion $w_F$", r"Spectral $w_S$", r"Phase $w_P$"],
            colors=[COOL, WARM, "#D6E8E5"],
            edgecolor=[BLUE, CORAL, TEAL],
            linewidth=0.55,
            alpha=0.92,
        )
        for poly, hpat in zip(stack, ["", "///", ".."]):
            if hpat:
                poly.set_hatch(hpat)
        r_p = z[f"CO2__{hid}__r_p"][m]
        ax.plot(t, r_p, color=INK, lw=1.05, ls="--", label=r"Phase rel. $r_P$")
        style_axes(ax, "x")
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(0, 1.24)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xlabel("Blow elapsed time (s)")
        ax.set_ylabel("Gate weight / reliability")
        ax.legend(frameon=False, fontsize=5.7, loc="upper center", ncol=2, handlelength=1.5, columnspacing=0.8)
        ax.set_title(title, loc="left", fontsize=8.0)

    # Bottom row: Permutation feature group importance (Reg-9 vs h05)
    short_labels = [
        "Elapsed time $t$",
        r"Cumulative O$_2$",
        r"O$_2$ rates (10/30 s)",
        "OES band levels (8-D)",
        "OES diffs & shares (16-D)",
        "Color, lines & bri. (8-D)",
    ]
    for col_idx, (sp, title) in enumerate([
        ("CO", r"(c) CO grouped permutation $\Delta$MAE ($\mathrm{m^3/s}$)"),
        ("CO2", r"(d) CO$_2$ grouped permutation $\Delta$MAE ($\mathrm{m^3/s}$)"),
    ]):
        ax = axes[1, col_idx]
        r9_vals = np.array(perm[sp]["reg9_mean_delta_mae"], dtype=float)
        h5_vals = np.array(perm[sp]["h05_delta_mae"], dtype=float)
        y = np.arange(len(short_labels))[::-1]
        h = 0.34
        ax.barh(y + h / 2, r9_vals, h, color=BLUE, edgecolor=INK, lw=0.45, label="Reg-9 mean")
        ax.barh(y - h / 2, h5_vals, h, color=CORAL, edgecolor=INK, lw=0.45, hatch="///", label="Atypical heat h05")
        ax.axvline(0.0, color=MUTED, lw=0.8)
        pad = 0.22 if sp == "CO" else 0.035
        for yi, v9, v5 in zip(y, r9_vals, h5_vals):
            if v9 >= 0:
                ax.text(v9 + pad, yi + h / 2, f"{v9:+.2f}", va="center", ha="left", fontsize=5.7, color=DEEP_BLUE)
            else:
                ax.text(v9 - pad, yi + h / 2, f"{v9:+.2f}", va="center", ha="right", fontsize=5.7, color=DEEP_BLUE)
            if v5 >= 0:
                ax.text(v5 + pad, yi - h / 2, f"{v5:+.2f}", va="center", ha="left", fontsize=5.7, color=DEEP_CORAL)
            else:
                ax.text(v5 - pad, yi - h / 2, f"{v5:+.2f}", va="center", ha="right", fontsize=5.7, color=DEEP_CORAL)
        style_axes(ax, "x")
        ax.set_yticks(y)
        ax.set_yticklabels(short_labels, fontsize=6.5)
        ax.set_xlabel(r"Permutation $\Delta$MAE when group shuffled ($\mathrm{m^3/s}$)")
        xmax = max(r9_vals.max(), h5_vals.max())
        ax.set_xlim(-1.65 if sp == "CO" else -0.34, xmax * 1.25)
        ax.legend(frameon=False, fontsize=6.3, loc="lower right")
        ax.set_title(title, loc="left", fontsize=8.0)
    return fig


def graphical_abstract():
    fig, ax = plt.subplots(figsize=(160 * MM, 64 * MM), layout="none")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def card(x, y, w, h, title, body, fc, ec, title_fc):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=fc, edgecolor=ec, lw=1.1, zorder=2)
        ax.add_patch(patch)
        ax.add_patch(FancyBboxPatch((x + 0.4, y + h - 4.4), w - 0.8, 3.8, boxstyle="round,pad=0.1,rounding_size=0.8", facecolor=title_fc, edgecolor="none", zorder=3))
        ax.text(x + w / 2, y + h - 2.5, title, ha="center", va="center", fontsize=6.0, fontweight="bold", color="white", zorder=4)
        ax.text(x + w / 2, y + (h - 4.4) / 2, body, ha="center", va="center", fontsize=5.65, color=INK, linespacing=1.38, zorder=4)

    def link(x0, y0, x1, y1, col):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=4.5,head_width=2.6", color=col, lw=1.35, zorder=5))

    ax.text(50, 38.4, "BOF Off-Gas Soft Sensing: Reliability Gating & Delayed-Feedback Replay",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)

    card(
        1.5, 4.0, 26.5, 31.2,
        "1. Multimodal Data & Audit",
        "10 BOF heats (12,967 frames, 2 Hz)\n\n"
        r"$\bullet$ 4-D Process: $t, O_2$, 10 s & 30 s rates" + "\n"
        r"$\bullet$ Dual-axis MAD & lower-bound" + "\n"
        r"  censoring of 32 OES channels" + "\n"
        r"$\bullet$ Nominal-clock audit avoids" + "\n"
        "  non-causal break leakage",
        LIGHT_BG, BLUE, DEEP_BLUE,
    )
    card(
        33.0, 19.6, 33.5, 15.6,
        "2a. Regular Heats (Reg-9)",
        "Process-only HGB suffices:\n"
        r"CO 5.090 | CO$_2$ 1.955 $\mathrm{m^3/s}$ (Ablation A null)" + "\n"
        r"Latency 0.50 ms/frame ($<\!1.2$ ms total)",
        COOL, DEEP_BLUE, DEEP_BLUE,
    )
    card(
        33.0, 2.4, 33.5, 15.6,
        "2b. Off-Schedule / Saturation",
        r"HGB (+spectra) rescues $2\times$ clock drift" + "\n"
        r"(8/9 CO $p=0.008$; 9/9 CO$_2$ $p=0.004$; h05 $-1.21$)" + "\n"
        r"V3 gate $r=(1+kd)^{-1}$ avoids 31.2 $\mathrm{m^3/s}$ collapse",
        WARM, DEEP_CORAL, DEEP_CORAL,
    )
    card(
        71.5, 4.0, 27.0, 31.2,
        "3. Smith Replay & Faults",
        r"$\bullet$ Smith feedback ($P = 0$–$120$ s):" + "\n"
        r"  HGB (proc.) cuts CO error $-38.9\%$" + "\n"
        r"  to 3.261 $\mathrm{m^3/s}$ (beats hold on 9/10)" + "\n"
        r"$\bullet$ $H=0$ s 2-layer analyzer monitor:" + "\n"
        r"  L1 HW: 30–35 s (FAR $\leq 2.9\%$)" + "\n" +
        r"  L2: 4.5 s on selected injected faults",
        "#EEF6F5", TEAL, "#2D5E59",
    )

    link(28.3, 25.0, 32.6, 27.4, DEEP_BLUE)
    link(28.3, 14.0, 32.6, 10.2, DEEP_CORAL)
    link(66.8, 27.4, 71.2, 24.5, TEAL)
    link(66.8, 10.2, 71.2, 14.5, CORAL)
    ax.text(50, 0.8, "Strict causal nested 10-heat LOHO validation  |  Total online pipeline < 1.2 ms/frame  |  Zero non-causal look-ahead",
            ha="center", va="center", fontsize=5.4, color=MUTED, style="italic")
    return fig


def fig12_gating_mechanism():
    fig, axes = plt.subplots(1, 2, figsize=(170 * MM, 74 * MM), layout="none")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.175, wspace=0.29)

    # (a) Inverse-linear reliability decay across audited sharpness k_gate
    ax = axes[0]
    d = np.linspace(0.0, 2.5, 400)
    ax.axhspan(0.80, 1.04, color=COOL, alpha=0.26, zorder=0)
    ax.axhspan(0.0, 0.80, color=WARM, alpha=0.14, zorder=0)
    ax.axhline(0.80, color=MUTED, ls=":", lw=0.95, zorder=2)

    specs = (
        (1, SLATE, ":", 1.15, r"$k_{\mathrm{gate}}=1$"),
        (2, TEAL, "-.", 1.25, r"$k_{\mathrm{gate}}=2$"),
        (3, DEEP_BLUE, "-", 2.10, r"$k_{\mathrm{gate}}=3$ (preset)"),
        (5, CORAL, "--", 1.35, r"$k_{\mathrm{gate}}=5$"),
        (10, DEEP_CORAL, (0, (3.2, 1.2, 1.0, 1.2)), 1.30, r"$k_{\mathrm{gate}}=10$"),
    )
    for kg, col, ls, lw, lbl in specs:
        r = 1.0 / (1.0 + kg * d)
        ax.plot(d, r, color=col, ls=ls, lw=lw, label=lbl, zorder=4 if kg == 3 else 3)

    # Mark preset threshold crossing at r=0.8 (d = 1/12)
    d_thr = 0.25 / 3.0
    ax.scatter([d_thr], [0.80], s=32, color=BLUE, edgecolor=INK, lw=0.7, zorder=5)
    ax.text(1.48, 0.85, r"Nominal ($r \geq 0.8$)", fontsize=6.4, color=DEEP_BLUE, fontweight="bold")
    ax.text(1.48, 0.735, r"Low-reliability ($r < 0.8$)", fontsize=6.3, color=DEEP_CORAL)

    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel(r"Normalized excursion distance $d$ ($d_{\mathrm{phase}}$ or $d_{\mathrm{spec}}$)")
    ax.set_ylabel(r"Causal reliability score $r = (1 + k_{\mathrm{gate}} d)^{-1}$")
    ax.set_title("(a) Inverse-linear reliability decay", loc="left")
    style_axes(ax)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.70),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=GRID,
        fontsize=6.3,
        handlelength=2.2,
    )

    # (b) Exact bilinear V3 routing regimes over (r_P, r_S) in [0, 1]^2
    ax = axes[1]
    from matplotlib.patches import Polygon

    # Three exact dominant-weight polygons meeting at (0.5, 0.5)
    poly_f = Polygon([[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]],
                     closed=True, facecolor=COOL, alpha=0.68, edgecolor="none", zorder=1)
    poly_p = Polygon([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]],
                     closed=True, facecolor="#DCEBE8", alpha=0.72, edgecolor="none", hatch="///", zorder=1)
    poly_s = Polygon([[0.0, 0.0], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
                     closed=True, facecolor=WARM, alpha=0.68, edgecolor="none", hatch="...", zorder=1)
    poly_p.set_edgecolor("#9CBAB6")
    poly_p.set_linewidth(0.0)
    poly_s.set_edgecolor("#D49B9F")
    poly_s.set_linewidth(0.0)
    for poly in (poly_f, poly_p, poly_s):
        ax.add_patch(poly)

    # Subtle normalized-weight contours for w_F = r_P*r_S / (r_P + r_S - r_P*r_S)
    gx = np.linspace(0.01, 1.0, 220)
    gy = np.linspace(0.01, 1.0, 220)
    RP, RS = np.meshgrid(gx, gy)
    WF = (RP * RS) / np.maximum(RP + RS - RP * RS, 1e-9)
    cs = ax.contour(RP, RS, WF, levels=[0.25, 0.50, 0.75], colors=[DEEP_BLUE], linewidths=0.75, linestyles=":", zorder=2)
    ax.clabel(cs, fmt=r"$\tilde{w}_F=%.2f$", fontsize=5.8, inline=True, inline_spacing=2, manual=[(0.36, 0.42), (0.80, 0.57), (0.84, 0.84)])

    # Exact regime boundary segments meeting at (0.5, 0.5)
    ax.plot([0.5, 1.0], [0.5, 0.5], color=INK, lw=0.95, ls="--", zorder=3)
    ax.plot([0.5, 0.5], [0.5, 1.0], color=INK, lw=0.95, ls="--", zorder=3)
    ax.plot([0.0, 0.5], [0.0, 0.5], color=INK, lw=0.95, ls="--", zorder=3)

    # Region labels placed cleanly away from arrows & contours
    box_kw = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=GRID, alpha=0.92, lw=0.6)
    ax.text(0.68, 0.72, "Joint Fusion ($F$)\ndominant", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=DEEP_BLUE, bbox=box_kw, zorder=5)
    ax.text(0.56, 0.21, "Process-Phase ($P$)\noptical fallback", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#2B615B", bbox=box_kw, zorder=5)
    ax.text(0.24, 0.62, "Spectral ($S$)\nprocess rescue", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=DEEP_CORAL, bbox=box_kw, zorder=5)

    # Operational failure trajectories starting from nominal (0.93, 0.93)
    ax.scatter([0.93], [0.93], s=36, color=DEEP_BLUE, edgecolor="white", lw=0.8, zorder=6)
    ax.text(0.92, 0.975, "Nominal", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=INK, zorder=6)

    # Trajectory 1: optical saturation (r_P ~ 1, r_S drops -> F to P)
    ax.annotate(
        "", xy=(0.93, 0.14), xytext=(0.93, 0.90),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color=DEEP_BLUE, lw=1.6),
        zorder=6,
    )
    ax.text(0.895, 0.36, "Optical\nsaturation", ha="right", va="center", fontsize=6.0,
            color=DEEP_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85), zorder=6)

    # Trajectory 2: cadence/O2 drift (r_S ~ 1, r_P drops -> F to S)
    ax.annotate(
        "", xy=(0.14, 0.93), xytext=(0.90, 0.93),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color=DEEP_CORAL, lw=1.6),
        zorder=6,
    )
    ax.text(0.45, 0.875, r"Cadence / $\mathrm{O}_2$ drift", ha="center", va="top", fontsize=6.0,
            color=DEEP_CORAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85), zorder=6)

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(r"Process-phase reliability $r_P$")
    ax.set_ylabel(r"Spectral reliability $r_S$")
    ax.set_title("(b) Bilinear V3 routing map (fusion preferred)", loc="left")
    style_axes(ax, grid_axis="")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("summary", "full"), default="summary",
                        help="summary uses included aggregate outputs; full also requires official workbooks and local private caches.")
    args = parser.parse_args()
    setup_rc()
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    builders = (
        ("fig1_framework", fig1_framework),
        ("fig2_forecast_timing", fig2_forecast_timing),
        ("fig3_spectral_anomalies", fig3_spectral_anomalies),
        ("fig4_clock_and_breaks", fig4_clock_and_breaks),
        ("fig5_paired_effects", fig5_paired_effects),
        ("fig6_baseline_comparison", fig6_baseline_comparison),
        ("fig7_heldout_traces", fig7_heldout_traces),
        ("fig8_smith_frontier", fig8_smith_frontier),
        ("fig9_fault_monitoring", fig9_fault_monitoring),
        ("fig10_stress_and_stages", fig10_stress_and_stages),
        ("fig11_interpretability_gate", fig11_interpretability_gate),
        ("fig12_gating_mechanism", fig12_gating_mechanism),
        ("graphical_abstract", graphical_abstract),
    )
    if args.mode == "summary":
        skipped = ("fig3_spectral_anomalies", "fig4_clock_and_breaks", "fig7_heldout_traces", "fig11_interpretability_gate")
        builders = tuple((name, fn) for name, fn in builders if name not in skipped)
        print("Summary mode skips data/cache-dependent figures: " + ", ".join(skipped), flush=True)
    else:
        manifest_path = RESULTS / "archive" / "task3" / "preparation_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Full mode requires {manifest_path}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        folder = workbook_dir()
        expected = set(manifest["input_sha256"])
        found = {p.name for p in folder.glob("*.xlsb")} if folder.is_dir() else set()
        if found != expected:
            raise SystemExit(
                f"Full mode requires the ten expected official .xlsb files in {folder}; "
                f"missing={sorted(expected-found)}, unexpected={sorted(found-expected)}. See data/README.md and BOF_DATA_DIR."
            )
        required = (
            RESULTS / "task2_reaudit" / "p1_timebase_independence.csv",
            RESULTS / "ablation_spectral_predictions.npz",
            RESULTS / "ablation_gate_predictions.npz",
            RESULTS / "phase3_traces.npz",
        )
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise SystemExit("Full mode requires locally generated inputs; missing: " + ", ".join(missing) +
                             ". Run the documented workflow first.")
    for name, fn in builders:
        fig = fn()
        pdf_path = OUT_PDF / f"{name}.pdf"
        png_path = PREVIEW / f"{name}.png"
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(png_path, dpi=350, bbox_inches="tight", pad_inches=0.04)
        if name == "graphical_abstract":
            fig.savefig(OUT_PDF / f"{name}.png", dpi=350, bbox_inches="tight", pad_inches=0.04)
        with Image.open(png_path) as im:
            im.convert("L").save(PREVIEW / f"{name}_gray.png", dpi=(350, 350))
        plt.close(fig)
        print(f"Generated {name}.pdf + 350 DPI color/gray PNG")


if __name__ == "__main__":
    main()
