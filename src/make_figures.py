"""Makale şekilleri (paper/figures/*.pdf), results/ dosyalarından. Kullanım: .venv/bin/python src/make_figures.py

Şekil 1: boyut bazlı olumsuz pay, çeyrek bazında, merkezi ve yerel (küçük çoklu panel).
Renkler: dataviz referans paletinin ilk iki kategorik dilimi (validate_palette.js ile doğrulandı: CVD ΔE 24,7).
En az MIN_MENTIONS değinmesi olmayan çeyrekler çizilmez (gürültü).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"
FIG.mkdir(parents=True, exist_ok=True)
MIN_MENTIONS = 30
COL = {"central": "#2a78d6", "local": "#eb6834"}
INK, MUTED, GRID = "#1d1d1b", "#6b6a64", "#e4e3de"
DIMS = {"system_quality": "System quality", "user_satisfaction": "User satisfaction",
        "information_quality": "Information quality", "service_quality": "Service quality"}

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})


def quarter_to_x(q):
    return int(q[:4]) + (int(q[-1]) - 1) / 4


def fig_timeseries():
    d = pd.read_csv(ROOT / "results/rq1/timeseries_quarterly.csv")
    d = d[(d.group != "ALL") & (d.n_mentions >= MIN_MENTIONS)].copy()
    d["x"] = d.quarter.map(quarter_to_x)
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.3), sharex=True, sharey=True)
    for ax, (k, title) in zip(axes.flat, DIMS.items()):
        for lv in ("central", "local"):
            s = d[(d.category == k) & (d.group == lv)].sort_values("x")
            ax.plot(s.x, 100 * s.share_negative, color=COL[lv], lw=1.1, label=lv.capitalize())
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(0, 100)
        ax.set_xlim(2013, 2027)
        ax.set_xticks([2015, 2020, 2025])
    fig.supylabel("Negative share of mentions (%)", fontsize=7, color=INK, x=0.015)
    ax0 = axes[0, 0]
    fig.legend(*ax0.get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0.04, 0, 1, 0.93), pad=0.3, h_pad=1.2)
    fig.savefig(FIG / "timeseries_negative.pdf")
    fig.savefig(FIG / "timeseries_negative.png", dpi=150)


if __name__ == "__main__":
    fig_timeseries()
    print("şekiller:", sorted(p.name for p in FIG.glob("*.pdf")))
