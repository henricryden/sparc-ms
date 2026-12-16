"""Reproduce the SPARC manuscript's paired segmentation statistics and plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np
import pandas as pd


LESION_MEASURES = {
    "lesion_volume_mm3": "Lesion volume",
    "lesion_count": "Lesion count",
}
BRAIN_MEASURES = {
    "icv_mm3": ("Intracranial volume", 100),
    "white_matter_mm3": ("Cerebral white matter", 50),
    "gray_matter_mm3": ("Cortical gray matter", 50),
}
METHODS = ("conventional", "sparc")
ALIGNMENT_MEASURES = {
    "alignment_translation_mm": "Translation (mm)",
    "alignment_rotation_deg": "Rotation (°)",
}
MARKER_COLOR = "#4b275f"
SPAN_COLOR = "#d06b32"


def load_pairs(path: Path) -> dict[str, pd.DataFrame]:
    """Read one row per examination, with precomputed lesion sensitivity bounds."""
    columns = {
        measure: [method + suffix for method in METHODS for suffix in suffixes]
        for measures, suffixes in (
            (LESION_MEASURES, ("", "_min", "_max")),
            (BRAIN_MEASURES, ("",)),
        )
        for measure in measures
    }
    expected = {f"{measure}_{column}" for measure, names in columns.items() for column in names}
    data = pd.read_csv(path, dtype=float)
    alignment_columns = [f"{measure}_{method}" for measure in ALIGNMENT_MEASURES for method in METHODS]
    has_alignment = set(data.columns) == expected.union(alignment_columns)
    if not has_alignment and set(data.columns) != expected:
        raise ValueError("CSV headers must match the schema in study_data.csv")
    if len(data) < 2:
        raise ValueError("At least two paired examinations are required")
    if not np.isfinite(data.to_numpy()).all() or (data < 0).any().any():
        raise ValueError("Measurements must be finite and nonnegative")

    paired = {}
    for measure, names in columns.items():
        values = data[[f"{measure}_{name}" for name in names]].copy()
        values.columns = names
        if measure == "lesion_count" and (values % 1 != 0).any().any():
            raise ValueError("Lesion counts must be integers")
        if measure in LESION_MEASURES:
            for method in METHODS:
                if not values[method].between(values[f"{method}_min"], values[f"{method}_max"]).all():
                    raise ValueError(f"{measure}: sensitivity bounds must contain the primary value")
        paired[measure] = values
    if has_alignment:
        paired["alignment"] = data[alignment_columns]
    return paired


def summarize_pairs(measure: str, values: pd.DataFrame) -> dict[str, float | int | str]:
    conventional = values["conventional"]
    sparc = values["sparc"]
    difference = sparc - conventional
    relative = 100.0 * difference / conventional.where(conventional.ne(0))
    return {
        "measure": measure,
        "n": len(values),
        "median_difference_percent": relative.median(),
        "minimum_difference_percent": relative.min(),
        "maximum_difference_percent": relative.max(),
        "sparc_higher_n": int((sparc > conventional).sum()),
        "equal_n": int((sparc == conventional).sum()),
    }


def agreement_limits(differences: np.ndarray) -> tuple[float, float, float]:
    center = differences.mean()
    spread = differences.std(ddof=1)
    return center, center - 1.96 * spread, center + 1.96 * spread


def draw_lesion_agreement(axis: plt.Axes, data: pd.DataFrame, measure: str) -> None:
    is_volume = measure == "lesion_volume_mm3"
    factor = 0.001 if is_volume else 1.0
    x, x_min, x_max, y, y_min, y_max = data.to_numpy(float).T * factor
    if np.any(data.to_numpy() <= 0):
        raise ValueError("Logarithmic lesion agreement axes require positive values and bounds")
    lower = float(data.min().min()) * factor / 1.12
    upper = float(data.max().max()) * factor * 1.12
    axis.set(xscale="log", yscale="log", xlim=(lower, upper), ylim=(lower, upper))
    axis.plot([lower, upper], [lower, upper], color="#666666",
              linestyle="--", linewidth=0.9, zorder=1)
    axis.errorbar(x, y, xerr=np.vstack((x - x_min, x_max - x)),
                  yerr=np.vstack((y - y_min, y_max - y)), fmt="none",
                  ecolor=SPAN_COLOR, elinewidth=1.8, capsize=0, alpha=0.95, zorder=2)
    axis.scatter(x, y, s=16, color=MARKER_COLOR, edgecolor="white", linewidth=0.7, zorder=3)
    for plot_axis in (axis.xaxis, axis.yaxis):
        plot_axis.set_major_formatter(StrMethodFormatter("{x:g}" if is_volume else "{x:.0f}"))
        plot_axis.set_minor_formatter(NullFormatter())
        if not is_volume:
            decades = np.arange(np.floor(np.log10(lower)), np.ceil(np.log10(upper)) + 1)
            ticks = np.array([base * 10.0**decade for decade in decades for base in (1, 2, 5)])
            plot_axis.set_major_locator(FixedLocator(ticks[(ticks >= lower) & (ticks <= upper)]))
    unit = " (mL)" if is_volume else ""
    axis.set(xlabel=f"Conventional{unit}", ylabel=f"SPARC{unit}")
    axis.set_aspect("equal", adjustable="box")


def lesion_log_ratio_agreement(
    data: pd.DataFrame, measure: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    factor = 0.001 if measure == "lesion_volume_mm3" else 1.0
    conventional, sparc = data[list(METHODS)].to_numpy(float).T * factor
    valid = (conventional > 0) & (sparc > 0)
    if valid.sum() < 2:
        raise ValueError("Log-ratio agreement requires at least two positive pairs")
    log_ratio = np.log(sparc[valid] / conventional[valid])
    burden = np.sqrt(conventional[valid] * sparc[valid])
    return valid, burden, 100 * np.expm1(log_ratio), 100 * np.expm1(agreement_limits(log_ratio))


def draw_log_ratio_bland_altman(
    axis: plt.Axes, data: pd.DataFrame, measure: str
) -> tuple[int, float, float, float]:
    valid, burden, differences, limits = lesion_log_ratio_agreement(data, measure)
    n = int(valid.sum())
    center, lower, upper = limits

    axis.scatter(burden, differences, s=16, color=MARKER_COLOR,
                 edgecolor="white", linewidth=0.7, zorder=3)
    axis.axhline(0, color="#bbbbbb", linewidth=0.8)
    axis.axhline(center, color=SPAN_COLOR, linewidth=1.2,
                 label=f"Geometric mean difference: {center:+.1f}%")
    axis.axhline(lower, color="#666666", linestyle="--", linewidth=0.9,
                 label=f"95% limits: {lower:+.1f}% to {upper:+.1f}%")
    axis.axhline(upper, color="#666666", linestyle="--", linewidth=0.9)
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel("Geometric mean lesion volume (mL)" if measure == "lesion_volume_mm3"
                    else "Geometric mean lesion count")
    axis.set_ylabel("Relative difference (%)")
    axis.margins(y=0.25)
    axis.legend(loc="upper left", fontsize=6.5, frameon=False)
    if n < len(data):
        axis.text(0.98, 0.03, f"{len(data) - n} zero-containing pairs excluded",
                  transform=axis.transAxes, ha="right", fontsize=6.5)
    return n, center, lower, upper


def draw_brain_agreement(axis: plt.Axes, data: pd.DataFrame, tick_step: int) -> None:
    volumes = data[list(METHODS)].to_numpy(float) / 1000.0
    minimum, maximum = float(volumes.min()), float(volumes.max())
    padding = max(0.08 * (maximum - minimum), 1.0)
    lower, upper = max(0.0, minimum - padding), maximum + padding
    axis.plot([lower, upper], [lower, upper], color="#666666",
              linestyle="--", linewidth=0.9, zorder=1)
    axis.scatter(*volumes.T, s=16, color=MARKER_COLOR, edgecolor="white", linewidth=0.7, zorder=2)
    axis.set(xlim=(lower, upper), ylim=(lower, upper),
             xlabel="Conventional (mL)", ylabel="SPARC (mL)")
    first = np.ceil(lower / tick_step) * tick_step
    ticks = np.arange(first, upper + tick_step * 0.5, tick_step)
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_aspect("equal", adjustable="box")


def alignment_plot_data(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    points = pd.concat([
        pd.DataFrame({
            "csv_row": data.index + 1,
            "method": method,
            "translation": data[f"alignment_translation_mm_{method}"],
            "rotation": data[f"alignment_rotation_deg_{method}"],
        })
        for method in METHODS
    ], ignore_index=True)
    valid = points["translation"].le(30) & points["rotation"].le(15)
    if not valid.any():
        raise ValueError("No alignments pass the manuscript registration quality screen")
    return points[valid], int((~valid).sum())


def alignment_axis(values: pd.Series, minimum_padding: float) -> tuple[float, float, np.ndarray]:
    upper = float(values.max()) * 1.05
    lower = -max(minimum_padding, upper * 0.04)
    ticks = np.arange(0, np.ceil(upper / 0.2) * 0.2 + 0.1, 0.2)
    return lower, upper, ticks


def draw_alignment(axis: plt.Axes, data: pd.DataFrame) -> None:
    points, failures = alignment_plot_data(data)
    for method, marker, color in (("conventional", "x", "#1f6f8b"), ("sparc", "o", MARKER_COLOR)):
        rows = points[points["method"] == method]
        label = "Conventional" if method == "conventional" else "SPARC"
        axis.scatter(rows["translation"], rows["rotation"], s=16, marker=marker,
                     color=color, linewidths=0.8, label=label, clip_on=False)

    x_lower, x_upper, x_ticks = alignment_axis(points["translation"], 0.02)
    y_lower, y_upper, y_ticks = alignment_axis(points["rotation"], 0.03)
    axis.set(xlim=(x_lower, x_upper), ylim=(y_lower, y_upper),
             xlabel=ALIGNMENT_MEASURES["alignment_translation_mm"],
             ylabel=ALIGNMENT_MEASURES["alignment_rotation_deg"])
    axis.set_xticks(x_ticks)
    axis.set_yticks(y_ticks)
    coincident = ((points["translation"] == 0) & (points["rotation"] == 0)).sum()
    if coincident:
        axis.annotate(f"Perfect alignment ({coincident}x)", xy=(0, 0), xytext=(0.45, 0.18),
                      textcoords="axes fraction", fontsize=6.5,
                      arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.8})
    axis.legend(loc="upper left", fontsize=6.5, frameon=False, handletextpad=0.4)
    if failures:
        axis.text(0.98, 0.03, f"{failures} registrations failed QC", transform=axis.transAxes,
                  ha="right", fontsize=6.5, color="#555555")


def format_panel(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, loc="left")
    axis.set_box_aspect(1)
    axis.tick_params(length=3, pad=2)
    axis.set_axisbelow(True)
    axis.grid(color="#dddddd", linewidth=0.6, alpha=0.65)
    axis.spines[["top", "right"]].set_visible(False)


def write_results(paired: dict[str, pd.DataFrame], output: Path) -> None:
    summary = pd.DataFrame(
        summarize_pairs(key, paired[key]) for key in (*LESION_MEASURES, *BRAIN_MEASURES)
    )
    summary.to_csv(output / "paired_summary.csv", index=False)

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelpad": 3, "axes.titlepad": 6,
    })
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03)
    limits = []
    for index, (measure, title) in enumerate(LESION_MEASURES.items()):
        agreement_axis = axes[0, index]
        bland_altman_axis = axes[1, index]
        draw_lesion_agreement(agreement_axis, paired[measure], measure)
        format_panel(agreement_axis, f"{'AB'[index]}  {title}")
        n, center, lower, upper = draw_log_ratio_bland_altman(bland_altman_axis, paired[measure], measure)
        format_panel(bland_altman_axis, f"{'CD'[index]}  Bland–Altman {title.lower()}")
        limits.append((measure, n, "%", center, lower, upper))
    axes[1, 1].set_xticks([10, 20, 50, 100, 200])
    figure.savefig(output / "figure_04_lstai.svg")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.03)
    if "alignment" in paired:
        draw_alignment(axes[0, 0], paired["alignment"])
        format_panel(axes[0, 0], "A  FLAIR-to-T1 rigid alignment")
    else:
        axes[0, 0].set_axis_off()
    for panel, axis, (measure, (title, tick_step)) in zip(
        "BCD", axes.flat[1:], BRAIN_MEASURES.items(), strict=True
    ):
        data = paired[measure]
        draw_brain_agreement(axis, data, tick_step)
        format_panel(axis, f"{panel}  {title}")
        difference = (data["sparc"] - data["conventional"]).to_numpy(float)
        center, lower, upper = agreement_limits(difference)
        limits.append((measure, len(data), "mL", center / 1000, lower / 1000, upper / 1000))
    figure.savefig(output / "figure_05_brain_volumes.svg")
    plt.close(figure)
    pd.DataFrame(limits, columns=[
        "measure", "n", "unit", "mean_difference", "loa_lower", "loa_upper",
    ]).to_csv(output / "bland_altman_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Paired measurements CSV (study_data.csv for the manuscript cohort)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        paired = load_pairs(args.input)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_results(paired, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")


if __name__ == "__main__":
    main()
