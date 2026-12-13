"""Three additional figures from saved scores. Does not retrain or rescore."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
OUT = Path("/home/wujingxin/pic_gate/revised")
SCORES = ROOT / "scores" / "per_patient.json"
AUDIT = ROOT / "tests" / "paired_difference_audit.json"
PATIENTS = ["71", "72", "73", "74", "83", "84", "85", "86"]
MODELS = [
    ("hist_gp", "HiST-GP", "#4D4D4D"),
    ("keep_gp", "KeepGP", "#8C8C8C"),
    ("halfmix", "50:50", "#222222"),
    ("gate_slide", "Slice", "#0072B2"),
    ("gate_block16", "16×16", "#E69F00"),
    ("gate_spatial", "Cell", "#009E73"),
]
GATES = [
    ("gate_slide - halfmix", "Slice", "#0072B2"),
    ("gate_block16 - halfmix", "16×16", "#E69F00"),
    ("gate_spatial - halfmix", "Cell", "#009E73"),
]
INK = "#222222"
FONT = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
FONT_BOLD = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
FIG_W = 180 / 25.4


def use_font() -> None:
    font_manager.fontManager.addfont(str(FONT))
    font_manager.fontManager.addfont(str(FONT_BOLD))
    name = font_manager.FontProperties(fname=str(FONT)).get_name()
    plt.rcParams.update({
        "font.family": name,
        "font.size": 9,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=9, colors=INK, width=0.8, length=3.2)


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png")
    plt.close(fig)


def patient_means(scores, model, metric):
    out = []
    for patient in PATIENTS:
        seeds = scores["models"][model][metric][patient]
        out.append(float(np.mean([float(seeds[s]) for s in ("42", "43", "44")])))
    return np.array(out)


def box(ax, xy, w, h, text, fc, ec=INK, fs=8, tc="white"):
    ax.add_patch(FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=0.8, mutation_aspect=0.6,
    ))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, linespacing=1.15)


def arrow(ax, x0, x1, y):
    ax.annotate(
        "", xy=(x1, y), xytext=(x0, y),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0),
    )


def route(ax, points):
    for (x0, y0), (x1, y1) in zip(points, points[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=INK, lw=0.8, solid_capstyle="butt", zorder=1)
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0),
        zorder=2,
    )


def plot_design() -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, 2.95))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    box(ax, (0.15, 2.15), 2.35, 1.25, "H&E\n80×64 grid", "#F4F4F4", ec="#BDBDBD", tc=INK, fs=8)
    box(ax, (3.35, 3.35), 2.55, 1.05, "GigaPath\nfrozen", "#0072B2", fs=8)
    box(ax, (3.35, 1.15), 2.55, 1.05, "CTransPath\nfrozen", "#009E73", fs=8)
    box(ax, (6.85, 3.35), 2.35, 1.05, "HiST-GP", "#4D4D4D", fs=8)
    box(ax, (6.85, 1.15), 2.35, 1.05, "KeepGP", "#6E6E6E", fs=8)
    box(ax, (10.45, 3.35), 2.95, 1.05, "Fixed average\ng = 0.5", "#222222", fs=8)
    box(ax, (10.45, 1.15), 2.95, 1.05, "Learned gate\nSlice, 16×16, Cell", "#E69F00", tc=INK, fs=8)
    box(ax, (14.25, 1.85), 3.45, 1.85, "Patient scores\ncyclic holdout\nseeds 42–44", "#F7F7F7", ec="#BDBDBD", tc=INK, fs=8)
    arrow(ax, 2.5, 3.35, 3.875)
    arrow(ax, 2.5, 3.35, 1.675)
    arrow(ax, 5.9, 6.85, 3.875)
    arrow(ax, 5.9, 6.85, 1.675)
    # KeepGP also receives GigaPath. Drop below the row, then enter from above.
    route(ax, [(4.62, 3.35), (4.62, 2.62), (8.02, 2.62), (8.02, 2.20)])
    # Both parents join one vertical bus, and both fusion rules leave that bus.
    spine = 9.72
    ax.plot([spine, spine], [1.675, 3.875], color=INK, lw=1.15, solid_capstyle="butt", zorder=1)
    ax.scatter([spine, spine], [3.875, 1.675], s=11, color=INK, zorder=3, linewidths=0)
    arrow(ax, 9.20, spine - 0.06, 3.875)
    arrow(ax, 9.20, spine - 0.06, 1.675)
    arrow(ax, spine + 0.06, 10.45, 3.875)
    arrow(ax, spine + 0.06, 10.45, 1.675)
    route(ax, [(13.40, 3.875), (13.72, 3.875), (13.72, 3.15), (14.25, 3.15)])
    route(ax, [(13.40, 1.675), (13.98, 1.675), (13.98, 2.40), (14.25, 2.40)])
    ax.text(
        9.0, 0.35,
        "Scores: whole-tissue correlation and within-region residual correlation",
        ha="center", va="center", fontsize=8, color=INK,
    )
    save(fig, "figure_design")


def plot_scores(scores) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.35), sharey=True)
    metrics = [
        ("tissue_gene_median", "A  Whole-tissue correlation"),
        ("residual_correlation", "B  Within-region residual correlation"),
    ]
    expected = {
        ("hist_gp", "tissue_gene_median"): 0.285896,
        ("halfmix", "tissue_gene_median"): 0.329852,
        ("gate_spatial", "residual_correlation"): 0.189090,
    }
    jitter = (np.arange(8) - 3.5) * 0.055
    for ax, (metric, title) in zip(axes, metrics):
        columns = []
        for i, (model, label, color) in enumerate(MODELS):
            ys = patient_means(scores, model, metric)
            if len(ys) != 8:
                raise RuntimeError(model)
            median = float(np.quantile(ys, 0.5, method="linear"))
            key = (model, metric)
            if key in expected and abs(median - expected[key]) > 5e-4:
                raise RuntimeError(f"{key} median {median}")
            columns.append(ys)
            ax.scatter(i + jitter, ys, s=26, color=color, zorder=3, linewidths=0)
            ax.plot([i - 0.32, i + 0.32], [median, median], color=INK, lw=1.0, zorder=4)
        linked = np.column_stack(columns)
        for row, shift in zip(linked, jitter):
            ax.plot(np.arange(len(MODELS)) + shift, row, color="#D0D0D0", lw=0.55, zorder=1)
        names = [item[1] for item in MODELS]
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([])
        for index, name in enumerate(names):
            ax.annotate(
                name, xy=(index, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -7 - (index % 2) * 13), textcoords="offset points",
                ha="center", va="top", fontsize=8, color=INK, annotation_clip=False,
            )
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=4)
        ax.set_xlim(-0.55, len(MODELS) - 0.45)
        style(ax)
    axes[0].set_ylabel("Patient score", fontsize=10, color=INK)
    axes[0].set_ylim(0, 0.66)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.24, wspace=0.12)
    save(fig, "figure_patient_scores")


def plot_paired() -> None:
    audit = json.loads(AUDIT.read_text())
    by_name = {block["comparison"]: block for block in audit["comparisons"]}
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 3.15), sharex=True, sharey=True)
    y = np.arange(len(PATIENTS))
    xlim = (-0.030, 0.030)
    for ax, (name, label, color) in zip(axes, GATES):
        values = by_name[name]["metrics"]["tissue_gene_median"]["patient_seed_mean_delta"]
        xs = np.array([float(values[p]) for p in PATIENTS])
        if len(xs) != 8 or xs.min() < xlim[0] or xs.max() > xlim[1]:
            raise RuntimeError(f"{name} {xs.min()} {xs.max()}")
        ax.axvline(0, color="#C8C8C8", lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.scatter(xs, y, s=36, color=color, zorder=3, linewidths=0)
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(PATIENTS)
    axes[0].set_ylim(-0.6, len(PATIENTS) - 0.4)
    axes[0].set_xlim(*xlim)
    axes[1].set_xlabel("Gate minus fixed 50:50", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.16, wspace=0.16)
    save(fig, "figure_paired_patients")


def main() -> None:
    use_font()
    scores = json.loads(SCORES.read_text())
    if scores["aggregation"] != "equal-weight slides, then arithmetic mean of seeds 42, 43, 44":
        raise RuntimeError(scores["aggregation"])
    plot_design()
    plot_scores(scores)
    plot_paired()
    for stem in ("figure_design", "figure_patient_scores", "figure_paired_patients"):
        print("wrote", OUT / f"{stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
