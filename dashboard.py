"""Build the standalone Bokeh page for paired SPARC measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

from bokeh.embed import file_html
from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource, DataTable, Div, FixedTicker, HoverTool, Range1d, Span,
    TableColumn, TabPanel, Tabs,
)
from bokeh.plotting import figure
from bokeh.resources import INLINE
import numpy as np
import pandas as pd

from analysis import (
    BRAIN_MEASURES, LESION_MEASURES, MARKER_COLOR, METHODS, SPAN_COLOR,
    agreement_limits, lesion_log_ratio_agreement, load_pairs,
)


def agreement_plot(data, measure, title, *, lesion=False, tick_step=None):
    is_count = measure == "lesion_count"
    factor = 1 if is_count else 0.001
    volume_unit = "" if is_count else " (mL)"
    values = data * factor if lesion else data / 1000.0
    low, high = float(values.min().min()), float(values.max().max())
    if lesion:
        if low <= 0:
            raise ValueError("Logarithmic lesion agreement axes require positive values and bounds")
        low, high = low / 1.12, high * 1.12
    else:
        padding = max(0.08 * (high - low), 1.0)
        low, high = max(0, low - padding), high + padding

    scale = "log" if lesion else "linear"
    plot = figure(
        title=title, x_axis_label=f"Conventional{volume_unit}", y_axis_label=f"SPARC{volume_unit}",
        x_axis_type=scale, y_axis_type=scale, x_range=(low, high), y_range=(low, high),
        height=330, sizing_mode="stretch_width", tools="pan,wheel_zoom,box_zoom,reset",
    )
    source = ColumnDataSource(dict(csv_row=data.index + 1, **values))
    plot.line([low, high], [low, high], line_color="#666666", line_dash="dashed")
    if lesion:
        plot.segment("conventional_min", "sparc", "conventional_max", "sparc",
                     source=source, line_color=SPAN_COLOR, line_width=2)
        plot.segment("conventional", "sparc_min", "conventional", "sparc_max",
                     source=source, line_color=SPAN_COLOR, line_width=2)
    points = plot.scatter("conventional", "sparc", source=source, size=7,
                          fill_color=MARKER_COLOR, line_color="white")
    plot.add_tools(HoverTool(renderers=[points], tooltips=[
        ("CSV row", "@csv_row"), (f"Conventional{volume_unit}", "@conventional"),
        (f"SPARC{volume_unit}", "@sparc"),
    ]))
    if tick_step is not None:
        ticks = np.arange(np.ceil(low / tick_step) * tick_step, high + tick_step * 0.5, tick_step)
        plot.xaxis.ticker = FixedTicker(ticks=ticks.tolist())
        plot.yaxis.ticker = FixedTicker(ticks=ticks.tolist())
    return plot


def bland_altman_plot(data, measure, title):
    valid, burden, differences, limits = lesion_log_ratio_agreement(data, measure)
    center, lower, upper = limits
    is_volume = measure == "lesion_volume_mm3"
    source = ColumnDataSource(dict(csv_row=data.index[valid] + 1, burden=burden, difference=differences))
    plot = figure(
        title=title,
        x_axis_label="Geometric mean lesion volume (mL)" if is_volume else "Geometric mean lesion count",
        y_axis_label="Relative difference (%)", x_axis_type="log",
        height=330, sizing_mode="stretch_width", tools="pan,wheel_zoom,box_zoom,reset",
    )
    points = plot.scatter(
        "burden", "difference", source=source, size=7, fill_color=MARKER_COLOR, line_color="white",
    )
    plot.add_tools(HoverTool(renderers=[points], tooltips=[
        ("CSV row", "@csv_row"), ("Geometric mean", "@burden"), ("Relative difference (%)", "@difference"),
    ]))
    for value, color, dash in (
        (0, "#bbbbbb", "solid"), (center, SPAN_COLOR, "solid"),
        (lower, "#666666", "dashed"), (upper, "#666666", "dashed"),
    ):
        plot.add_layout(Span(location=value, dimension="width", line_color=color, line_dash=dash))
    # Spans do not contribute to automatic data ranges.
    y_min, y_max = min(0, lower, differences.min()), max(0, upper, differences.max())
    padding = max(0.125 * (y_max - y_min), 0.1)
    plot.y_range = Range1d(y_min - padding, y_max + padding)
    if not is_volume:
        plot.xaxis.ticker = FixedTicker(ticks=[10, 20, 50, 100, 200])
    return column(
        plot,
        Div(text=f"Geometric mean difference {center:+.1f}%. "
                 f"95% limits of agreement {lower:+.1f}% to {upper:+.1f}%. "
                 f"{int(valid.sum())} pairs."),
        sizing_mode="stretch_width",
    )


def measurement_table(raw, fields):
    source = ColumnDataSource({"csv_row": np.arange(1, len(raw) + 1), **raw[list(fields)]})
    columns = [TableColumn(field="csv_row", title="CSV row", width=65)]
    columns.extend(TableColumn(field=field, title=label, width=195) for field, label in fields.items())
    return DataTable(
        source=source, columns=columns, index_position=None,
        sortable=False, reorderable=False, autosize_mode="none", height=330,
        sizing_mode="stretch_width",
    )


def build_dashboard(study_path: Path, output: Path) -> None:
    paired = load_pairs(study_path)
    raw = pd.read_csv(study_path, dtype=str)
    lesion_panels = []
    data_panels = []
    for measure, title in LESION_MEASURES.items():
        data = paired[measure]
        lesion_panels.append(TabPanel(title=title, child=row(
            agreement_plot(data, measure, f"{title} agreement", lesion=True),
            bland_altman_plot(data, measure, f"Bland–Altman: {title.lower()}"),
            sizing_mode="stretch_width",
        )))
        units = " (mm³)" if measure.endswith("_mm3") else ""
        fields = {
            f"{measure}_{method}{suffix}": f"{method.capitalize()} {label}{units}"
            for method in METHODS
            for suffix, label in (("", "at 0.50"), ("_min", "minimum"), ("_max", "maximum"))
        }
        data_panels.append(TabPanel(title=title, child=measurement_table(raw, fields)))

    brain_panels = []
    for measure, (title, tick_step) in BRAIN_MEASURES.items():
        data = paired[measure]
        differences = (data["sparc"] - data["conventional"]).to_numpy()
        center, lower, upper = np.asarray(agreement_limits(differences)) / 1000
        summary = Div(text=f"Mean paired difference {center:+.1f} mL. "
                           f"95% limits of agreement {lower:+.1f} to {upper:+.1f} mL.")
        brain_panels.append(TabPanel(title=title, child=column(
            agreement_plot(data, measure, title, tick_step=tick_step),
            summary, sizing_mode="stretch_width",
        )))
    short_names = {"icv_mm3": "ICV", "white_matter_mm3": "White matter", "gray_matter_mm3": "Gray matter"}
    brain_fields = {
        f"{measure}_{method}": f"{title}, {method} (mm³)"
        for measure, title in short_names.items() for method in METHODS
    }
    data_panels.append(TabPanel(title="Brain volumes", child=measurement_table(raw, brain_fields)))
    content = column(
        Div(text=f"<h1>SPARC paired MRI measurements</h1><p>{len(raw)} paired examinations "
                 "in participants with multiple sclerosis. Conventional and SPARC measurements "
                 "are shown for automated lesion and brain segmentation.</p>"),
        Div(text="<h2>Lesion agreement</h2><p>Points show the 0.50 probability threshold. "
                 "Orange bars span measurements at thresholds 0.40 and 0.60. "
                 "Lesion count is exploratory.</p>"),
        Tabs(tabs=lesion_panels, sizing_mode="stretch_width"),
        Div(text="<h2>Brain-volume agreement</h2><p>SynthSeg soft segmentation volumes.</p>"),
        Tabs(tabs=brain_panels, sizing_mode="stretch_width"),
        Div(text="<h2>Paired measurements</h2><p>Values are shown at source precision. "
                 "CSV row numbers link measurements to plot points within this page.</p>"),
        Tabs(tabs=data_panels, sizing_mode="stretch_width"),
        sizing_mode="stretch_width", margin=(12, 24),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(file_html(content, INLINE, "SPARC paired MRI measurements"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Paired measurements CSV")
    parser.add_argument("--output", type=Path, default=Path("outputs/index.html"))
    args = parser.parse_args()
    build_dashboard(args.input, args.output)


if __name__ == "__main__":
    main()
