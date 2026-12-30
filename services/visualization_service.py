"""Membuat grafik PNG (Matplotlib + Seaborn) dari hasil olahan dataset sebenarnya.

Memakai objek Figure langsung (bukan pyplot) agar aman dipakai dari thread Flask.
"""
import base64
import io

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BG = "#151d27"
GRID = "#243141"
TEXT = "#e5eaf0"
MUTED = "#8a98a9"
STEEL = "#6fb1d9"
AMBER = "#e9b44c"


def _axes(title, xlabel, ylabel, size=(6.2, 4.4)):
    fig = Figure(figsize=size, facecolor=BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    return fig, ax


def _encode(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _with_unit(label, unit):
    return f"{label} ({unit})" if unit else label


def render_regression_charts(charts, target_label, target_unit, corr_labels, target_values):
    """charts: dict seperti pada respons /api/train. Mengembalikan dict data-URI PNG."""
    name = _with_unit(target_label, target_unit)
    actual = np.asarray(charts["actual_vs_predicted"]["actual"])
    predicted = np.asarray(charts["actual_vs_predicted"]["predicted"])
    residual = np.asarray(charts["residuals"]["residual"])
    images = {}

    fig, ax = _axes("Actual vs predicted (test set)", f"Actual {name}", f"Predicted {name}")
    sns.scatterplot(x=actual, y=predicted, s=22, alpha=0.75, color=STEEL, edgecolor="none", ax=ax)
    lo, hi = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
    ax.plot([lo, hi], [lo, hi], color=AMBER, linestyle="--", linewidth=1.2, label="Perfect prediction")
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    images["actual_vs_predicted"] = _encode(fig)

    fig, ax = _axes("Residuals (test set)", f"Predicted {name}", "Residual (actual − predicted)")
    sns.scatterplot(x=predicted, y=residual, s=22, alpha=0.75, color=STEEL, edgecolor="none", ax=ax)
    ax.axhline(0, color=AMBER, linestyle="--", linewidth=1.2)
    images["residuals"] = _encode(fig)

    fig, ax = _axes(f"Distribution of {target_label.lower()} (all rows)", name, "Count")
    sns.histplot(np.asarray(target_values), bins=20, kde=True, color=STEEL, edgecolor=BG, ax=ax)
    for line in ax.lines:
        line.set_color(AMBER)
    images["target_distribution"] = _encode(fig)

    fig, ax = _axes("Correlation (all rows)", "", "", size=(7.2, 6.0))
    ax.grid(False)
    matrix = np.array([[np.nan if v is None else v for v in row] for row in charts["correlation"]["matrix"]], dtype=float)
    cmap = sns.diverging_palette(220, 40, s=70, l=55, center="dark", as_cmap=True)
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1, linewidths=0.5, linecolor=BG,
                xticklabels=corr_labels, yticklabels=corr_labels, annot_kws={"size": 7},
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    images["correlation"] = _encode(fig)
    return images


def render_classification_charts(charts, target_label):
    """Confusion matrix, distribusi kelas, dan metrik per kelas (semua dari hasil asli)."""
    images = {}
    labels = charts["confusion_matrix"]["labels"]

    fig, ax = _axes("Confusion matrix (test set)", "Predicted class", "Actual class", size=(6.2, 4.8))
    ax.grid(False)
    cmap = sns.dark_palette(STEEL, as_cmap=True)
    sns.heatmap(np.array(charts["confusion_matrix"]["matrix"]), annot=True, fmt="d", cmap=cmap,
                linewidths=0.5, linecolor=BG, xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 11}, cbar=False, ax=ax)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    images["confusion_matrix"] = _encode(fig)

    fig, ax = _axes(f"{target_label} per class (all rows)", "Class", "Rows")
    sns.barplot(x=labels, y=charts["class_distribution"]["counts"], color=STEEL, ax=ax)
    ax.grid(axis="x", visible=False)
    for container in ax.containers:
        ax.bar_label(container, color=TEXT, fontsize=8, padding=2)
    if len(labels) > 4:
        ax.tick_params(axis="x", rotation=30)
    images["class_distribution"] = _encode(fig)

    rows = charts["per_class_metrics"]
    fig, ax = _axes("Precision, recall and F1 per class (test set)", "Class", "Score")
    sns.barplot(x=[r["name"] for r in rows for _ in range(3)],
                y=[r[m] for r in rows for m in ("precision", "recall", "f1")],
                hue=[m for _ in rows for m in ("Precision", "Recall", "F1")],
                palette=[STEEL, AMBER, "#78c389"], ax=ax)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    if len(labels) > 4:
        ax.tick_params(axis="x", rotation=30)
    images["per_class_metrics"] = _encode(fig)
    return images


def render_comparison_charts(algorithms):
    """Grafik perbandingan beberapa algoritma pada data test yang sama."""
    palette = [STEEL, AMBER, "#78c389", "#c58ae8"][:len(algorithms)]
    images = {}

    metric_names = [("accuracy", "Accuracy"), ("precision", "Precision (macro)"),
                    ("recall", "Recall (macro)"), ("f1", "F1 (macro)")]
    fig, ax = _axes("Overall metrics (same test set)", "", "Score", size=(6.6, 4.4))
    sns.barplot(x=[label for _ in algorithms for _, label in metric_names],
                y=[a["metrics"][key] for a in algorithms for key, _ in metric_names],
                hue=[a["name"] for a in algorithms for _ in metric_names],
                palette=palette, ax=ax)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", color=TEXT, fontsize=7, padding=2)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    images["metrics_comparison"] = _encode(fig)

    classes = [row["name"] for row in algorithms[0]["per_class"]]
    fig, ax = _axes("F1 per class (same test set)", "Class", "F1 score", size=(6.6, 4.4))
    sns.barplot(x=[c for _ in algorithms for c in classes],
                y=[row["f1"] for a in algorithms for row in a["per_class"]],
                hue=[a["name"] for a in algorithms for _ in classes],
                palette=palette, ax=ax)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", color=TEXT, fontsize=7, padding=2)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    images["per_class_f1"] = _encode(fig)
    return images


def render_clustering_charts(data, labels, kdist, params):
    images = {}
    k = params["min_samples"]
    fig, ax = _axes("K-distance plot", "Customers (sorted)", f"Distance to neighbor {k}")
    ax.plot(kdist, color=STEEL, linewidth=1.6)
    ax.axhline(params["eps"], color=AMBER, linestyle="--", linewidth=1.2, label=f"eps = {params['eps']:g}")
    ax.set_ylim(0, max(3, params["eps"] * 1.2))
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    images["k_distance"] = _encode(fig)

    palette = [STEEL, AMBER, "#78c389", "#b594e0", "#e58fb1", "#5fc9c0"]
    ids = sorted(set(int(v) for v in labels))
    names = ["Noise" if c == -1 else f"Cluster {c}" for c in ids]
    colors = ["#e8707a" if c == -1 else palette[c % len(palette)] for c in ids]
    fig, ax = _axes("DBSCAN result", "log(1 + Recency)", "log(1 + Monetary)")
    for c, name, color in zip(ids, names, colors):
        part = data[labels == c]
        ax.scatter(np.log1p(part["recency"]), np.log1p(part["monetary"]), s=10, alpha=0.7,
                   color=color, marker="x" if c == -1 else "o", label=name)
    if len(ids) <= 10:
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
    images["clusters"] = _encode(fig)

    fig, ax = _axes("Customers per cluster", "", "Customers")
    ax.bar(names, [int((labels == c).sum()) for c in ids], color=colors)
    if len(ids) > 8:
        ax.tick_params(axis="x", rotation=90)
    images["cluster_sizes"] = _encode(fig)
    return images
