"""Draw the figures of the thesis from a results folder.

    python tools/make_figures.py <results folder> [output folder]

Reads the result files with ser.analysis and writes the figures layers, configs, stats, snr and confusion as PDF,
with PNG previews, into the output folder (default: figures). Needs numpy and matplotlib; no GPU.

The Scientific Part is set in two columns (the IEEE conference format): layers, configs and snr are drawn one column
wide (3.5 in), stats and confusion over both columns (6.3 in).

Every plotted number comes from the result files; nothing is typed in by hand. Colours are the first three slots of a
palette that was checked for colour-vision deficiencies; series also differ by marker shape or line style, so the
figures stay readable in greyscale print. The same values are in the tables of the thesis.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ser.analysis import Results  # noqa: E402  the same reading of the result files as in the README

OUT = Path("figures")                                        # set by main()

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"        # categorical slots 1-3
# lettering is black (INK and INK2 were two greys of an earlier design; both are kept as names)
INK, INK2, GRID, AXIS, SURFACE, PLANE = "#000000", "#000000", "#e0e0e0", "#a6a6a6", "#ffffff", "#f9f9f9"
# The IEEE template: "Use 8 point Times New Roman for Figure labels." Every figure of the Scientific Part is placed at
# the size it is drawn in, so 8 pt here is 8 pt on the page.
FONT = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]    # the last two come with matplotlib
SIZE = 8
WIDTH = 6.3                                                  # inches: a figure over both columns
COLUMN = 3.5                                                 # inches: one column of the IEEE conference format
# smaller type and marks for the figures that are one column wide
SMALL = {"font.size": SIZE, "lines.linewidth": 1.3, "lines.markersize": 4.0, "lines.markeredgewidth": 0.9,
         "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.linewidth": 0.6, "grid.linewidth": 0.5}

plt.rcParams.update({
    "font.family": FONT, "font.size": SIZE, "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#000000", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 5,
    "lines.linewidth": 1.6, "lines.markersize": 6, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.4,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


# ----------------------------------------------------------------------------- figure: UAR and wsum weights by layer
def fig_layers(R):
    """One column wide."""
    models = [("wavlm_base", "WavLM Base"), ("wavlm_large", "WavLM Large")]
    with plt.rc_context(SMALL):
        fig = plt.figure(figsize=(COLUMN, 3.3))
        gs = fig.add_gridspec(2, 2, width_ratios=[13, 25], height_ratios=[3, 2], hspace=0.13, wspace=0.27,
                              left=0.128, right=0.985, top=0.835, bottom=0.118)
        top = None
        for j, (key_, title) in enumerate(models):
            val, test = R.layer_curve(key_, "mean", "val"), R.layer_curve(key_, "mean", "test")
            L = len(val)
            x = np.arange(L)
            ax = fig.add_subplot(gs[0, j], sharey=top)
            top = top or ax
            ax.plot(x, val, color=BLUE, marker="o", markersize=3.7, label="validation speakers (used to choose the layer)")
            ax.plot(x, test, color=ORANGE, marker="s", markersize=3.4, label="test speakers")
            ax.set_title(title, loc="left", fontsize=SIZE, fontweight="bold", color=INK, pad=4)
            ax.set_xlim(-0.7, L - 0.3)
            ax.set_ylim(54, 82)
            ax.set_yticks([55, 60, 65, 70, 75, 80])
            ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("UAR of a linear head (%)")
            else:
                ax.tick_params(labelleft=False)
            best = int(np.argmax(test))
            ax.annotate(f"{test[best]:.1f}", (best, test[best]), xytext=(3 if j == 0 else 0, -17 if j == 0 else -9),
                        textcoords="offset points", ha="center", va="top", color=INK, fontsize=SIZE)
            ax.annotate(f"{test[-1]:.1f}", (x[-1], test[-1]), xytext=(1, -6), textcoords="offset points",
                        ha="right", va="top", color=INK, fontsize=SIZE)

            w = R.weights[f"{key_}/wsum/mean"].mean(0)
            bx = fig.add_subplot(gs[1, j], sharex=ax)
            bx.axhline(1 / L, color=AXIS, linewidth=0.7)
            if j == 1:      # the same line in both panels; in the narrow left panel the word would cover the curve
                bx.annotate("uniform", (L - 0.5, 1 / L), xytext=(0, 2), textcoords="offset points", ha="right",
                            va="bottom", color=INK2, fontsize=SIZE)   # 1 / number of layers
            bx.plot(x, w, color=AQUA, marker="D", markersize=3.2)
            bx.set_ylim(0, 0.18 if j == 0 else 0.09)
            bx.set_yticks([0, 0.05, 0.10, 0.15] if j == 0 else [0, 0.02, 0.04, 0.06, 0.08])
            bx.set_xticks(np.arange(0, L, 2 if L <= 13 else 4))
            if j == 0:
                bx.set_ylabel("Layer weight in wsum")
        fig.text(0.556, 0.012, "Layer (0 = output of the convolutional encoder)", ha="center", va="bottom", color=INK2)
        h, lab = top.get_legend_handles_labels()
        fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.105, 1.0), ncol=1, handlelength=2.2, labelspacing=0.25,
                   labelcolor=INK2, fontsize=SIZE)
        save(fig, "layers")


# ----------------------------------------------------------------------------- shared pieces of the result figures
MODES = [("last", "o", BLUE, "last layer"), ("valbest", "s", ORANGE, "layer chosen on validation (valbest)"),
         ("wsum", "D", AQUA, "weighted sum of layers (wsum)")]
POOLS = [("mean", "mean"), ("std", "std"), ("max", "max"), ("meanstd", "[mean, std]"), ("meanstdmax", "[mean, std, max]")]
LEARNED = [("attn", "attention (learned)"), ("attnstats", "attentive stat. (learned)")]
CLASS_NAMES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
# sequential blue ramp, steps 100-700, with the surface colour for zero
SEQ_BLUE = ["#ffffff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
            "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def uar(R, cfg, cond="clean"):
    return R.ms(cfg, cond)[0]


def marker(ax, x, y, shape, colour, hollow=False, finalist=False, size=6.2, **kw):
    """One data marker. A finalist carries a dark ring instead of the surface-coloured one."""
    ax.plot([x], [y], linestyle="none", marker=shape, markersize=size + (1.0 if finalist else 0),
            markerfacecolor=SURFACE if hollow else colour,
            markeredgecolor=INK if finalist else (colour if hollow else SURFACE),
            markeredgewidth=1.3 if (finalist or hollow) else 1.0, **kw)


def key(shape, colour, label, hollow=False, finalist=False, size=6.2):
    """A legend entry that looks like marker()."""
    return plt.Line2D([], [], linestyle="none", marker=shape, markersize=size + (1.0 if finalist else 0),
                      markerfacecolor=SURFACE if hollow else colour,
                      markeredgecolor=INK if finalist else (colour if hollow else SURFACE),
                      markeredgewidth=1.3 if (finalist or hollow) else 1.0, label=label)


def dodge(xs, min_dx, step):
    """Vertical offsets that keep markers with nearly the same value from covering each other."""
    order = np.argsort(xs)
    out, placed = np.zeros(len(xs)), []
    for i in order:
        for k in range(12):
            off = step * ((k + 1) // 2) * (1 if k % 2 else -1)
            if all(abs(xs[i] - px) >= min_dx or abs(off - po) > 1e-9 for px, po in placed):
                break
        out[i] = off
        placed.append((xs[i], off))
    return out


# ----------------------------------------------------------------------------- figure: every configuration on one scale
def fig_configs(R):
    """One column wide."""
    stage = R.stage
    cfgs = [c for c in R.configs if stage.get(c) in ("E0", "E1", "E2")]
    groups = [("mfcc/", "MFCC"), ("wavlm_base/", "WavLM Base"), ("wavlm_large/", "WavLM Large")]
    counts = [sum(c.startswith(pre) for c in cfgs) for pre, _ in groups]
    assert sum(counts) == len(cfgs) == 45, counts
    size = 4.3
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
        fig.subplots_adjust(left=0.265, right=0.985, top=0.775, bottom=0.165)
        for row, (pre, title) in enumerate(groups):
            y0 = len(groups) - 1 - row
            mine = [c for c in cfgs if c.startswith(pre)]
            xs = np.array([uar(R, c) for c in mine])
            ys = y0 + dodge(xs, min_dx=1.25, step=0.17)
            for c, x, y in zip(mine, xs, ys):
                fin = c in (R.fin["mfcc"], R.fin["wavlm"])
                if pre == "mfcc/":
                    marker(ax, x, y, "o", BLUE, finalist=fin, size=size, zorder=4 if fin else 3)
                else:
                    mode, pool = c.split("/")[1:]
                    shape = next(s for m, s, _, _ in MODES if m == mode)
                    marker(ax, x, y, shape, ORANGE, hollow=pool in ("attn", "attnstats"), finalist=fin, size=size,
                           zorder=4 if fin else 3)
            lo, hi = int(np.argmin(xs)), int(np.argmax(xs))      # the two ends of the row carry their value
            ax.annotate(f"{xs[lo]:.1f}", (xs[lo], ys[lo]), xytext=(-5, 0), textcoords="offset points", ha="right",
                        va="center", color=INK, fontsize=SIZE)
            ax.annotate(f"{xs[hi]:.1f}", (xs[hi], ys[hi]), xytext=(5, 0), textcoords="offset points", ha="left",
                        va="center", color=INK, fontsize=SIZE)
        ax.set_ylim(-0.66, len(groups) - 0.34)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"{title}\n{n} configurations" for (_, title), n in zip(groups, counts)][::-1], color=INK,
                           linespacing=1.4)
        ax.set_xlim(41.5, 82.5)
        ax.set_xticks(range(45, 81, 5))
        ax.set_xlabel("UAR on the test speakers (%)")
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
        # the three long entries share the first column of the legend, so that both columns fit the width
        handles = [key("o", ORANGE, "WavLM, last layer", size=size),
                   key("s", ORANGE, "WavLM, layer chosen on validation", size=size),
                   key("D", ORANGE, "WavLM, weighted sum of layers", size=size),
                   key("o", BLUE, "MFCC", size=size),
                   key("s", ORANGE, "learned pooling", hollow=True, size=size),
                   key("o", "#9a9a9a", "finalist (dark ring)", finalist=True, size=size)]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1,
                   columnspacing=1.2, labelspacing=0.3, borderaxespad=0.3, labelcolor=INK2, fontsize=SIZE)
        save(fig, "configs")


# ----------------------------------------------------------------------------- figure: WavLM, layer mode by statistic
def fig_stats(R):
    rows = POOLS + LEARNED
    ypos = [len(rows) - i + (0.35 if i < len(POOLS) else 0) for i in range(len(rows))]     # a gap before the learned heads
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.85), sharey=True)
    fig.subplots_adjust(left=0.245, right=0.975, top=0.79, bottom=0.145, wspace=0.09)
    for ax, (mkey, title) in zip(axes, [("wavlm_base", "WavLM Base"), ("wavlm_large", "WavLM Large")]):
        for (pool, _), y in zip(rows, ypos):
            pts = [(uar(R, f"{mkey}/{m}/{pool}"), s, col, f"{mkey}/{m}/{pool}") for m, s, col, _ in MODES
                   if f"{mkey}/{m}/{pool}" in R.configs]
            xs = [v for v, _, _, _ in pts]
            if len(xs) > 1:      # the line is the gain from the choice of the layer
                ax.plot([min(xs), max(xs)], [y, y], color=AXIS, linewidth=1.3, solid_capstyle="butt", zorder=1)
            close = len(xs) == 3 and xs[2] - xs[1] < 1.0     # valbest and wsum nearly equal: draw one above the other
            for k, (x, shape, colour, cfg) in enumerate(pts):
                fin = cfg == R.fin["wavlm"]
                yy = y + (0.13 if k == 1 else -0.13 if k == 2 else 0) * close
                marker(ax, x, yy, shape, colour, finalist=fin, zorder=4 if fin else 3)
                if fin:
                    ax.annotate(f"finalist, {x:.1f}", (x, yy), xytext=(0, 8), textcoords="offset points", ha="center",
                                va="bottom", color=INK, fontsize=SIZE)
        ax.set_title(title, loc="left", fontsize=SIZE, fontweight="bold", color=INK, pad=6)
        ax.set_xlim(59.3, 80.7)
        ax.set_xticks(range(60, 81, 5))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(min(ypos) - 0.6, max(ypos) + 0.75)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([label for _, label in rows], color=INK)
    fig.text(0.605, 0.02, "UAR on the test speakers (%)", ha="center", va="bottom", color=INK2)
    handles = [key(s, col, label) for _, s, col, label in MODES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.995), ncol=3, handletextpad=0.2, columnspacing=1.2,
               labelspacing=0.35, labelcolor=INK2, fontsize=SIZE)
    save(fig, "stats")


# ----------------------------------------------------------------------------- figure: finalists under noise and on RAVDESS
def fig_snr(R):
    """One column wide."""
    W, M = R.fin["wavlm"], R.fin["mfcc"]
    noise = [("snr0", 0, "0 dB"), ("snr5", 5, "5 dB"), ("snr10", 10, "10 dB"), ("snr20", 20, "20 dB"), ("clean", 30, "clean")]
    other = ("ravdess", 40, "RAVDESS")
    conds = noise + [other]
    with plt.rc_context(SMALL):
        fig = plt.figure(figsize=(COLUMN, 3.35))
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.6], hspace=0.12, left=0.128, right=0.985, top=0.86, bottom=0.165)
        ax, dx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        ax.axhline(100 / 6, color=AXIS, linewidth=0.7)
        ax.annotate("chance level, 16.7%", (34, 100 / 6), xytext=(0, 2), textcoords="offset points", ha="right",
                    va="bottom", color=INK2, fontsize=SIZE, zorder=2.5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))      # the grid line does not cross the words
        series = [(W, ORANGE, "s", "WavLM Large, valbest layer, [mean, std], linear head", 7),
                  (M, BLUE, "o", "MFCC, CNN-BiLSTM with the mean over time", -7)]
        for cfg, colour, shape, legend, dy in series:
            ms = {c: R.ms(cfg, c) for c, _, _ in conds}
            x = [v for _, v, _ in noise]
            ax.plot(x, [ms[c][0] for c, _, _ in noise], color=colour, marker=shape, markersize=4.2, label=legend, zorder=3)
            for c, v, _ in conds:     # the whisker is the standard deviation over the five folds
                ax.plot([v, v], [ms[c][0] - ms[c][1], ms[c][0] + ms[c][1]], color=colour, linewidth=0.9,
                        solid_capstyle="butt", zorder=2)
            ax.plot([other[1]], [ms["ravdess"][0]], linestyle="none", color=colour, marker=shape, markersize=4.2, zorder=3)
            for c, v in (("clean", 30), ("ravdess", 40)):
                if c == "ravdess" and dy < 0:
                    ax.annotate(f"{ms[c][0]:.1f}", (v, ms[c][0]), xytext=(-6, 0), textcoords="offset points", ha="right",
                                va="center", color=INK, fontsize=SIZE)
                    continue
                ax.annotate(f"{ms[c][0]:.1f}", (v, ms[c][0]), xytext=(0, dy + (4 if dy > 0 else -4) * (ms[c][1] > 3)),
                            textcoords="offset points", ha="center", va="bottom" if dy > 0 else "top", color=INK,
                            fontsize=SIZE)
        ax.set_xlim(-3, 44)
        ax.set_ylim(10, 90)
        ax.set_yticks([20, 40, 60, 80])
        ax.set_ylabel("UAR (%)")
        ax.tick_params(labelbottom=False)

        dx.axhline(0, color=AXIS, linewidth=0.7)
        for c, v, _ in conds:      # pooled paired difference with its bootstrap interval, as printed in the report
            d, lo, hi, _ = R.pair(W, M, c)
            dx.plot([v, v], [lo, hi], color=INK2, linewidth=1.1, solid_capstyle="butt", zorder=2)
            dx.plot([v], [d], linestyle="none", marker="o", markersize=3.0, color=INK, markeredgecolor=INK, zorder=3)
            if c in ("clean", "snr5", "ravdess"):
                text = "0.0" if abs(d) < 0.05 else f"{d:+.1f}"
                side = -1 if c == "ravdess" else 1                 # no room to the right of the last point
                dx.annotate(text, (v, d), xytext=(6 * side, 0), textcoords="offset points",
                            ha="right" if side < 0 else "left", va="center", color=INK, fontsize=SIZE)
        for a in (ax, dx):
            a.axvline(35, color=GRID, linewidth=0.7)             # RAVDESS is another corpus, not a point of the noise scale
        dx.set_xlim(-3, 44)
        dx.set_ylim(-6, 32)
        dx.set_yticks([0, 10, 20, 30])
        dx.set_ylabel("WavLM − MFCC (pp)")
        dx.set_xticks([v for _, v, _ in conds], [t for _, _, t in conds])
        dx.set_xlabel("White noise added to the CREMA-D test recordings\n(signal-to-noise ratio), and the RAVDESS corpus",
                      linespacing=1.3)
        fig.legend(loc="upper left", bbox_to_anchor=(0.105, 1.0), ncol=1, handlelength=2.6, labelspacing=0.25,
                   labelcolor=INK2, fontsize=SIZE)
        save(fig, "snr")


# ----------------------------------------------------------------------------- figure: confusion matrices of the finalists
def fig_confusion(R):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    panels = [(R.fin["mfcc"], "clean", "MFCC, CREMA-D"), (R.fin["mfcc"], "ravdess", "MFCC, RAVDESS"),
              (R.fin["wavlm"], "clean", "WavLM, CREMA-D"), (R.fin["wavlm"], "ravdess", "WavLM, RAVDESS")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.0))
    fig.subplots_adjust(left=0.13, right=0.995, top=0.955, bottom=0.085, wspace=0.05, hspace=0.14)
    for k, (ax, (cfg, cond, title)) in enumerate(zip(axes.flat, panels)):
        C = R.conf[(cfg, cond)]
        P = 100 * C / C.sum(1, keepdims=True)
        ax.pcolormesh(P, cmap=cmap, vmin=0, vmax=100, edgecolors=SURFACE, linewidth=1.6)
        for i in range(6):
            for j in range(6):
                v = P[i, j]
                ax.text(j + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=9.5,
                        fontweight="bold" if i == j else "normal",
                        color="#ffffff" if v >= 50 else INK if v >= 0.5 else "#9a9a9a")
        ax.set_xlim(0, 6)
        ax.set_ylim(6, 0)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK, pad=6)
        ax.set_xticks(np.arange(6) + 0.5, CLASS_NAMES)
        ax.set_yticks(np.arange(6) + 0.5, CLASS_NAMES)
        ax.tick_params(labelbottom=k >= 2, labelleft=k % 2 == 0, pad=3, labelsize=9.5)
        for s in ax.spines.values():
            s.set_visible(False)
        if k % 2 == 0:
            ax.set_ylabel("true class", fontsize=9.5)
        if k >= 2:
            ax.set_xlabel("predicted class", fontsize=9.5)
    save(fig, "confusion")


def main(results, out="figures"):
    global OUT
    OUT = Path(out)
    R = Results(str(results))
    for draw in (fig_layers, fig_configs, fig_stats, fig_snr, fig_confusion):
        draw(R)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
