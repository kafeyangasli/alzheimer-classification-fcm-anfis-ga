import numpy as np
from matplotlib.figure import Figure


NAVY = "#17365D"
INK = "#152D49"
MUTED = "#4B6078"
GRID = "#DCE5EF"
RULE_COLORS = ("#0072B2", "#C44E19", "#008060", "#9A4C91", "#A57800")
LINE_STYLES = ("-", "--", ":", "-.", (0, (6, 2, 1, 2, 1, 2)))


def _axes(size):
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    ax = figure.subplots()
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(GRID)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    return figure, ax


def membership_figure(rules, memberships, dominant):
    figure, ax = _axes((5.7, 3.1))
    order = np.arange(len(rules))
    bars = ax.barh(order, memberships, color=RULE_COLORS[:len(rules)], height=0.57)
    bars[dominant].set_edgecolor(NAVY)
    bars[dominant].set_linewidth(1.1)
    ax.set_yticks(order, rules)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Derajat keanggotaan FCM", ylabel="Klaster")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    for index, value in enumerate(memberships):
        inside = value >= 0.86
        ax.text(
            value - 0.018 if inside else value + 0.018, index,
            f"{value:.4f}".replace(".", ","), va="center",
            ha="right" if inside else "left",
            color="white" if inside else INK,
            fontweight="bold" if index == dominant else "normal", fontsize=9,
        )
    return figure


def pca_figure(centers, sample, rules, dominant):
    figure, ax = _axes((5.7, 3.1))
    ax.grid(color=GRID, linewidth=0.7)
    ax.plot(
        [sample[0], centers[dominant, 0]], [sample[1], centers[dominant, 1]],
        color=RULE_COLORS[dominant], linestyle="--", linewidth=1.15, zorder=2,
    )
    ax.scatter(centers[:, 0], centers[:, 1], s=47, color=RULE_COLORS[:len(rules)], label="Pusat FCM", zorder=3)
    ax.scatter(*centers[dominant, :2], s=115, facecolors="none", edgecolors=NAVY, linewidths=1.15, zorder=4)
    ax.scatter(*sample[:2], s=61, marker="D", color=NAVY, edgecolors="white", linewidths=0.7, label="Sampel", zorder=5)
    for index, ((x, y), rule) in enumerate(zip(centers[:, :2], rules)):
        ax.annotate(
            rule, (x, y), xytext=(7, 5), textcoords="offset points",
            color=RULE_COLORS[index], fontsize=9, fontweight="bold" if index == dominant else "normal",
        )
    ax.set(xlabel="PC1", ylabel="PC2")
    ax.margins(x=0.13, y=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncols=2, frameon=False, fontsize=9, labelcolor=INK)
    return figure


def gaussian_figure(rules, distances, widths, activations):
    figure, ax = _axes((8.6, 3.65))
    upper = max(distances.max() * 1.06, widths.max() * 3.25)
    x = np.linspace(0, upper, 300)
    for rule, distance, width, activation, color, style in zip(
        rules, distances, widths, activations, RULE_COLORS, LINE_STYLES
    ):
        ax.plot(x, np.exp(-0.5 * (x / width) ** 2), color=color, linestyle=style, linewidth=1.85, label=rule)
        ax.scatter(distance, activation, color=color, s=40, edgecolor="white", linewidth=0.7, zorder=4)
    ax.set(xlim=(0, upper), ylim=(0, 1.04), xlabel="Jarak dari pusat aturan", ylabel="Aktivasi Gaussian")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(color=GRID, linewidth=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncols=len(rules), frameon=False, fontsize=9, labelcolor=INK)
    return figure
