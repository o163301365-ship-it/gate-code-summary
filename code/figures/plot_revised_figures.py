"""English figures for gate_results.tex.

Reads saved JSON and the cached 71_2 gate maps. Does not train, rescore,
or write JSON, NPZ, checkpoints, or the original pic_gate PDFs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path("/home/wujingxin/HiST-GP/output/zenodo_cyclic_gate")
OUT = Path("/home/wujingxin/pic_gate/revised")
SUMMARY = ROOT / "tests" / "gate_weight_summary.json"
AUDIT = ROOT / "tests" / "paired_difference_audit.json"
MAPS = ROOT / "manuscript" / "figures" / "example_71_2_three_seeds.npz"
SEED42 = ROOT / "manuscript" / "figures" / "example_seed42_patient71_gates.npz"
MASK = Path("/home/wujingxin/HiST-GP/output/zenodo_liv/compartment/71_2.npy")

PATIENTS = ["71", "72", "73", "74", "83", "84", "85", "86"]
SEEDS = (42, 43, 44)
LEVELS = ("slide", "block16", "spatial")
LEVEL_LABEL = {
    "slide": "Slice",
    "block16": "16×16",
    "spatial": "Cell",
}
COLUMN_TITLE = {
    "slide": "Slice-level gating",
    "block16": "16×16 block gating",
    "spatial": "Cell-level gating",
}
COLORS = {"slide": "#0072B2", "block16": "#E69F00", "spatial": "#009E73"}
INK = "#222222"
MUTED = "#8A8A8A"
ERR = "#555555"
BG = "#F5F5F5"
FONT_REG = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
FONT_BOLD = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
# Bioinformatics Advances full-page width is about 180 mm.
FIG_W = 180 / 25.4


def use_font() -> font_manager.FontProperties:
    if not FONT_REG.is_file() or not FONT_BOLD.is_file():
        raise RuntimeError("Liberation Sans is not installed")
    font_manager.fontManager.addfont(str(FONT_REG))
    font_manager.fontManager.addfont(str(FONT_BOLD))
    italic = FONT_REG.with_name("LiberationSans-Italic.ttf")
    font_manager.fontManager.addfont(str(italic))
    name = font_manager.FontProperties(fname=str(FONT_REG)).get_name()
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
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
    })
    return font_manager.FontProperties(fname=str(FONT_REG))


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


def load_weights():
    summary = json.loads(SUMMARY.read_text())
    by_level = {}
    for level in LEVELS:
        rows = summary["levels"][level]["patients"]
        order = [row["patient"] for row in rows]
        if order != PATIENTS:
            raise RuntimeError(f"{level} patient order {order}")
        by_level[level] = {row["patient"]: row for row in rows}
    return by_level


def load_deltas():
    audit = json.loads(AUDIT.read_text())
    wanted = {
        "gate_slide - halfmix": "slide",
        "gate_block16 - halfmix": "block16",
        "gate_spatial - halfmix": "spatial",
    }
    out = {}
    seen = set()
    for block in audit["comparisons"]:
        level = wanted[block["comparison"]]
        values = block["metrics"]["tissue_gene_median"]["patient_seed_mean_delta"]
        out[level] = np.array([float(values[patient]) for patient in PATIENTS])
        seen.add(level)
        missing = [patient for patient in PATIENTS if patient not in values]
        if missing:
            raise RuntimeError(f"{level} missing {missing}")
    if seen != set(LEVELS):
        raise RuntimeError(f"delta levels {seen}")
    return out


def plot_weights(by_level) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, 3.45))
    x = np.arange(len(PATIENTS))
    offsets = (-0.18, 0.0, 0.18)
    cap = 0.045
    for offset, level in zip(offsets, LEVELS):
        rows = by_level[level]
        means = np.array([rows[p]["g_seed_mean"] for p in PATIENTS], dtype=float)
        lows = np.array([min(rows[p]["g_seeds"]) for p in PATIENTS], dtype=float)
        highs = np.array([max(rows[p]["g_seeds"]) for p in PATIENTS], dtype=float)
        if len(means) != 8 or np.any(lows > means) or np.any(highs < means):
            raise RuntimeError(level)
        xpos = x + offset
        color = COLORS[level]
        ax.vlines(xpos, lows, highs, color=color, lw=1.0, zorder=2)
        ax.hlines(lows, xpos - cap, xpos + cap, color=color, lw=1.0, zorder=2)
        ax.hlines(highs, xpos - cap, xpos + cap, color=color, lw=1.0, zorder=2)
        ax.scatter(
            xpos, means, s=28, color=color, zorder=3, linewidths=0,
            label=LEVEL_LABEL[level],
        )
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(PATIENTS)
    ax.set_xlim(-0.55, len(PATIENTS) - 0.45)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Patient", fontsize=10, color=INK)
    ax.set_ylabel("Tissue-cell mean of g", fontsize=10, color=INK)
    handles = [
        Line2D(
            [0], [0], color=COLORS[level], marker="o", markersize=5,
            lw=1.1, label=LEVEL_LABEL[level],
        )
        for level in LEVELS
    ]
    handles.append(Line2D([0], [0], color=MUTED, lw=0.8, ls=(0, (3, 2)), label="g = 0.5"))
    ax.legend(
        handles=handles, frameon=False, fontsize=9, ncol=4,
        loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0,
        handlelength=1.6, columnspacing=1.0, labelspacing=0.3,
    )
    style(ax)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.82, bottom=0.14)
    save(fig, "patient_gate_weight")


def _label_offsets():
    offsets = []
    for radius in (12, 18, 26, 34, 44):
        step = 20 if radius < 30 else 15
        for degree in range(0, 360, step):
            theta = np.deg2rad(degree)
            offsets.append((radius * np.cos(theta), radius * np.sin(theta)))
    return offsets


def place_labels(ax, xs, ys, labels) -> None:
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer).padded(-1)
    markers = []
    for x, y in zip(xs, ys):
        cx, cy = ax.transData.transform((float(x), float(y)))
        markers.append(Bbox.from_bounds(cx - 8, cy - 8, 16, 16))

    def crowding(index):
        cx, cy = ax.transData.transform((float(xs[index]), float(ys[index])))
        distances = []
        for other in range(len(labels)):
            if other == index:
                continue
            ox, oy = ax.transData.transform((float(xs[other]), float(ys[other])))
            distances.append((cx - ox) ** 2 + (cy - oy) ** 2)
        return min(distances)

    def overlap_penalty(box, skip):
        penalty = 0.0
        if box.x0 < ax_box.x0:
            penalty += (ax_box.x0 - box.x0) * 6
        if box.x1 > ax_box.x1:
            penalty += (box.x1 - ax_box.x1) * 6
        if box.y0 < ax_box.y0:
            penalty += (ax_box.y0 - box.y0) * 6
        if box.y1 > ax_box.y1:
            penalty += (box.y1 - ax_box.y1) * 6

        def area(left, right):
            if not left.overlaps(right):
                return 0.0
            width = min(left.x1, right.x1) - max(left.x0, right.x0)
            height = min(left.y1, right.y1) - max(left.y0, right.y0)
            return max(width, 0.0) * max(height, 0.0)

        for index, marker in enumerate(markers):
            if index != skip:
                penalty += 5 * area(box, marker)
        for _, other in placed:
            penalty += 8 * area(box, other)
        return penalty

    def display_point(index):
        return ax.transData.transform((float(xs[index]), float(ys[index])))

    def add_label(index, dx, dy):
        style_kw = {}
        if (dx * dx + dy * dy) ** 0.5 > 14:
            style_kw["arrowprops"] = dict(
                arrowstyle="-", color="#9A9A9A", lw=0.45,
                shrinkA=5, shrinkB=1,
            )
        ann = ax.annotate(
            labels[index], (float(xs[index]), float(ys[index])),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=8, color=INK, ha="center", va="center",
            annotation_clip=False, zorder=4, **style_kw,
        )
        fig.canvas.draw()
        box = ann.get_window_extent(renderer).expanded(1.2, 1.45)
        placed.append((ann, box))
        return box

    placed = []
    reserved = set()
    offsets = _label_offsets()
    for left in range(len(labels)):
        if left in reserved:
            continue
        lx, ly = display_point(left)
        for right in range(left + 1, len(labels)):
            if right in reserved:
                continue
            rx, ry = display_point(right)
            if ((lx - rx) ** 2 + (ly - ry) ** 2) ** 0.5 > 18:
                continue
            first, second = (left, right) if labels[left] < labels[right] else (right, left)
            skip = {left, right}
            far = [(dx, dy) for dx, dy in offsets if dx * dx + dy * dy >= 22 * 22]

            def candidate_box(index, dx, dy):
                ann = ax.annotate(
                    labels[index], (float(xs[index]), float(ys[index])),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=8, color=INK, ha="center", va="center",
                    annotation_clip=False, zorder=4,
                )
                fig.canvas.draw()
                box = ann.get_window_extent(renderer).expanded(1.2, 1.45)
                ann.remove()
                return box

            def clear_key(index, box):
                penalty = overlap_penalty(box, index)
                cx = 0.5 * (box.x0 + box.x1)
                cy = 0.5 * (box.y0 + box.y1)
                gaps = []
                for other, marker in enumerate(markers):
                    if other in skip:
                        continue
                    gaps.append((
                        (cx - 0.5 * (marker.x0 + marker.x1)) ** 2
                        + (cy - 0.5 * (marker.y0 + marker.y1)) ** 2
                    ) ** 0.5)
                return (penalty, -min(gaps))

            ranked = []
            for dx, dy in far:
                box = candidate_box(first, dx, dy)
                ranked.append((clear_key(first, box), dx, dy))
            ranked.sort()
            _, dx1, dy1 = ranked[0]
            add_label(first, dx1, dy1)
            ranked = []
            for dx, dy in far:
                if dx * dx1 + dy * dy1 >= 0:
                    continue
                box = candidate_box(second, dx, dy)
                ranked.append((clear_key(second, box), dx, dy))
            ranked.sort()
            _, dx2, dy2 = ranked[0]
            add_label(second, dx2, dy2)
            reserved.add(left)
            reserved.add(right)
            break

    for index in sorted(range(len(labels)), key=crowding):
        if index in reserved:
            continue
        x = float(xs[index])
        y = float(ys[index])
        best = None
        best_key = None
        for dx, dy in offsets:
            ann = ax.annotate(
                labels[index], (x, y), textcoords="offset points", xytext=(dx, dy),
                fontsize=8, color=INK, ha="center", va="center",
                annotation_clip=False, zorder=4,
            )
            fig.canvas.draw()
            box = ann.get_window_extent(renderer).expanded(1.12, 1.35)
            ann.remove()
            penalty = overlap_penalty(box, index)
            cx = 0.5 * (box.x0 + box.x1)
            cy = 0.5 * (box.y0 + box.y1)
            own = markers[index]
            own_d = ((cx - 0.5 * (own.x0 + own.x1)) ** 2 + (cy - 0.5 * (own.y0 + own.y1)) ** 2) ** 0.5
            other_d = min(
                ((cx - 0.5 * (marker.x0 + marker.x1)) ** 2 + (cy - 0.5 * (marker.y0 + marker.y1)) ** 2) ** 0.5
                for other, marker in enumerate(markers) if other != index
            )
            if other_d + 8 < own_d:
                penalty += 300
            zero_y = ax.transData.transform((0.0, 0.0))[1]
            if box.y0 < zero_y < box.y1:
                penalty += 40
            key = (penalty, (dx * dx + dy * dy) ** 0.5)
            if best_key is None or key < best_key:
                best_key = key
                best = (dx, dy, penalty)
        dx, dy, penalty = best
        if penalty > 0:
            print(f"label {labels[index]} still overlaps, penalty {penalty:.1f}", flush=True)
        add_label(index, dx, dy)


def plot_delta(by_level, deltas) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 3.35), sharex=True, sharey=True)
    xlim = (0.07, 0.39)
    ylim = (-0.034, 0.034)
    point_size = 36
    for ax, level, letter in zip(axes, LEVELS, "ABC"):
        rows = by_level[level]
        xs = np.array([rows[p]["abs_from_half_seed_mean"] for p in PATIENTS], dtype=float)
        ys = deltas[level]
        if len(xs) != 8 or len(ys) != 8:
            raise RuntimeError(f"{level} point count")
        if xs.min() < xlim[0] or xs.max() > xlim[1] or ys.min() < ylim[0] or ys.max() > ylim[1]:
            raise RuntimeError(f"{level} point outside shared limits {xs.min():.4f} {xs.max():.4f} {ys.min():.4f} {ys.max():.4f}")
        ax.scatter(
            xs, ys, s=point_size, color=COLORS[level], zorder=3, linewidths=0,
        )
        ax.axhline(0, color="#C8C8C8", lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.15, 0.25, 0.35])
        ax.set_yticks([-0.02, -0.01, 0.0, 0.01, 0.02])
        place_labels(ax, xs, ys, PATIENTS)
        ax.set_title(f"{letter}  {LEVEL_LABEL[level]}", fontsize=10, color=INK, loc="left", pad=4)
        ax.set_xlabel("Mean |g − 0.5|", fontsize=10, color=INK)
        style(ax)
    axes[0].set_ylabel("Δ whole-tissue correlation", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.88, bottom=0.16, wspace=0.32)
    save(fig, "weight_vs_tissue_delta")


def tissue_window(tissue: np.ndarray, pad: int = 2):
    rows = np.flatnonzero(tissue.any(axis=1))
    cols = np.flatnonzero(tissue.any(axis=0))
    r0 = max(int(rows[0]) - pad, 0)
    r1 = min(int(rows[-1]) + pad + 1, tissue.shape[0])
    c0 = max(int(cols[0]) - pad, 0)
    c1 = min(int(cols[-1]) + pad + 1, tissue.shape[1])
    if int(tissue[r0:r1, c0:c1].sum()) != int(tissue.sum()):
        raise RuntimeError("crop dropped tissue cells")
    return r0, r1, c0, c1


def plot_maps() -> None:
    saved = np.load(MAPS)
    official = np.load(SEED42)
    mask = np.load(MASK)
    if mask.shape != (80, 64):
        raise RuntimeError(mask.shape)
    tissue = mask != 0
    if int(tissue.sum()) != 109:
        raise RuntimeError(int(tissue.sum()))
    for level in LEVELS:
        if not np.allclose(saved[f"{level}_seed42"], official[level]):
            raise RuntimeError(f"seed 42 {level} does not match the saved npz")
    r0, r1, c0, c1 = tissue_window(tissue)
    print(f"shared window rows {r0}:{r1} cols {c0}:{c1}", flush=True)
    cmap = LinearSegmentedColormap.from_list(
        "gate", ["#2166AC", "#FFFFFF", "#B2182B"], N=256,
    )
    cmap.set_bad(BG)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    fig, axes = plt.subplots(3, 3, figsize=(FIG_W, 6.85))
    image = None
    summary = json.loads(SUMMARY.read_text())
    windows = []
    for row, seed in enumerate(SEEDS):
        for col, level in enumerate(LEVELS):
            grid = saved[f"{level}_seed{seed}"].astype(float)
            if grid.shape != (80, 64):
                raise RuntimeError(grid.shape)
            shown = np.full(grid.shape, np.nan, dtype=float)
            shown[tissue] = grid[tissue]
            ax = axes[row, col]
            ax.set_facecolor(BG)
            image = ax.imshow(
                shown[r0:r1, c0:c1], cmap=cmap, norm=norm,
                interpolation="nearest", aspect="equal",
            )
            windows.append(ax.get_xlim() + ax.get_ylim())
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(LEVEL_LABEL[level], fontsize=10, color=INK, pad=6)
            if col == 0:
                ax.set_ylabel(f"Seed {seed}", fontsize=10, color=INK, labelpad=8)
            mean_g = float(grid[tissue].mean())
            print(f"71_2 {level} seed {seed} tissue mean {mean_g:.4f} n {int(tissue.sum())}", flush=True)
            patient = summary["levels"][level]["patients"]
            row71 = next(item for item in patient if item["patient"] == "71")
            print(
                f"  patient 71 two-slide seed value {row71['g_seeds'][row]:.4f}",
                flush=True,
            )
    if len(set(windows)) != 1:
        raise RuntimeError("panels do not share the same crop limits")
    fig.subplots_adjust(left=0.055, right=0.86, top=0.94, bottom=0.05, wspace=0.045, hspace=0.05)
    cax = fig.add_axes([0.885, 0.30, 0.015, 0.48])
    bar = fig.colorbar(image, cax=cax)
    bar.set_ticks([0, 0.5, 1])
    bar.ax.set_yticklabels(["0", "0.5", "1"], fontsize=9)
    bar.ax.tick_params(length=2.5, width=0.6, labelsize=9)
    bar.outline.set_linewidth(0.6)
    cax.text(0.5, 1.22, "g", transform=cax.transAxes, fontsize=10, color=INK, ha="center", va="bottom")
    cax.text(0.5, 1.06, "KeepGP", transform=cax.transAxes, fontsize=8, color=INK, ha="center", va="bottom")
    cax.text(0.5, -0.08, "HiST-GP", transform=cax.transAxes, fontsize=8, color=INK, ha="center", va="top")
    swatch = fig.add_axes([0.885, 0.145, 0.015, 0.022])
    swatch.set_xlim(0, 1)
    swatch.set_ylim(0, 1)
    swatch.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=BG, edgecolor="#D0D0D0", linewidth=0.4, transform=swatch.transAxes))
    swatch.set_xticks([])
    swatch.set_yticks([])
    for spine in swatch.spines.values():
        spine.set_visible(False)
    fig.text(0.908, 0.156, "Non-tissue", fontsize=8, color=INK, ha="left", va="center")
    save(fig, "example_patient71_seed42")


def main() -> None:
    use_font()
    by_level = load_weights()
    deltas = load_deltas()
    if deltas["spatial"][PATIENTS.index("71")] >= 0 or deltas["spatial"][PATIENTS.index("83")] >= 0:
        raise RuntimeError("spatial negative patients were dropped")
    plot_weights(by_level)
    plot_delta(by_level, deltas)
    plot_maps()
    for stem in ("patient_gate_weight", "weight_vs_tissue_delta", "example_patient71_seed42"):
        print("wrote", OUT / f"{stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
