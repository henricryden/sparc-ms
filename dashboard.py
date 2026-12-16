"""Build the standalone Bokeh page for paired SPARC measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

from bokeh.embed import file_html
from bokeh.layouts import column, row
from bokeh.models import (
    Arrow, ColumnDataSource, CustomJS, DataTable, Div, FixedTicker, HoverTool,
    HTMLTemplateFormatter, InlineStyleSheet, Label, NormalHead, Range1d, Spacer, Span, TableColumn,
)
from bokeh.plotting import figure
from bokeh.resources import INLINE
import numpy as np
import pandas as pd

from analysis import (
    ALIGNMENT_MEASURES, BRAIN_MEASURES, LESION_MEASURES, MARKER_COLOR, METHODS, SPAN_COLOR,
    agreement_limits, alignment_axis, alignment_plot_data, lesion_log_ratio_agreement, load_pairs,
)


FRAME_SIZE = 320
PANEL_WIDTH = 450
POINT_STYLE = {
    "size": 8, "fill_color": MARKER_COLOR, "line_color": "white",
    "selection_fill_color": "#b04b13",
    "selection_line_color": "#542509", "selection_line_width": 2,
    "nonselection_fill_alpha": 0.65, "nonselection_line_alpha": 0.65,
}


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
        frame_width=FRAME_SIZE, frame_height=FRAME_SIZE, width=PANEL_WIDTH,
        min_border_left=65, min_border_top=28, tools="pan,wheel_zoom,box_zoom,reset",
    )
    source = ColumnDataSource(dict(csv_row=data.index + 1, **values))
    plot.line([low, high], [low, high], line_color="#666666", line_dash="dashed")
    if lesion:
        plot.segment("conventional_min", "sparc", "conventional_max", "sparc",
                     source=source, line_color=SPAN_COLOR, line_width=2)
        plot.segment("conventional", "sparc_min", "conventional", "sparc_max",
                     source=source, line_color=SPAN_COLOR, line_width=2)
    points = plot.scatter("conventional", "sparc", source=source, **POINT_STYLE)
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
        frame_width=FRAME_SIZE, frame_height=FRAME_SIZE, width=PANEL_WIDTH,
        min_border_left=65, min_border_top=28, tools="pan,wheel_zoom,box_zoom,reset",
    )
    points = plot.scatter("burden", "difference", source=source, **POINT_STYLE)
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
                 f"{int(valid.sum())} pairs.", width=PANEL_WIDTH),
        width=PANEL_WIDTH,
    )


def alignment_panel(data: pd.DataFrame):
    points, failures = alignment_plot_data(data)
    x_lower, x_upper, x_ticks = alignment_axis(points["translation"], 0.02)
    y_lower, y_upper, y_ticks = alignment_axis(points["rotation"], 0.03)
    plot = figure(
        title="A  FLAIR-to-T1 rigid alignment",
        x_axis_label=ALIGNMENT_MEASURES["alignment_translation_mm"],
        y_axis_label=ALIGNMENT_MEASURES["alignment_rotation_deg"],
        x_range=(x_lower, max(x_upper, x_ticks[-1])), y_range=(y_lower, max(y_upper, y_ticks[-1])),
        frame_width=FRAME_SIZE, frame_height=FRAME_SIZE, width=PANEL_WIDTH,
        min_border_left=65, min_border_top=28, tools="pan,wheel_zoom,box_zoom,reset",
    )
    plot.xaxis.ticker = FixedTicker(ticks=x_ticks.tolist())
    plot.yaxis.ticker = FixedTicker(ticks=y_ticks.tolist())
    for method, marker, color in (("conventional", "x", "#1f6f8b"), ("sparc", "circle", MARKER_COLOR)):
        rows = points[points["method"] == method]
        source = ColumnDataSource(rows[["csv_row", "translation", "rotation"]])
        label = "Conventional" if method == "conventional" else "SPARC"
        style = dict(POINT_STYLE, fill_color=color)
        if marker == "x":
            style["line_color"] = color
        renderer = plot.scatter(
            "translation", "rotation", source=source, marker=marker,
            legend_label=label, **style,
        )
        renderer.tags = ["alignment"]
        plot.add_tools(HoverTool(renderers=[renderer], tooltips=[
            ("CSV row", "@csv_row"), ("Acquisition", label),
            ("Translation (mm)", "@translation{0.0000}"), ("Rotation (°)", "@rotation{0.0000}"),
        ]))
    plot.legend.location = "top_left"
    plot.legend.label_text_font_size = "9pt"
    coincident = ((points["translation"] == 0) & (points["rotation"] == 0)).sum()
    if coincident:
        label_x, label_y = x_upper * 0.45, y_upper * 0.16
        plot.add_layout(Label(x=label_x, y=label_y, text=f"Perfect alignment ({coincident}×)",
                              text_font_size="9pt", text_color="#555555"))
        plot.add_layout(Arrow(x_start=label_x, y_start=label_y, x_end=0, y_end=0,
                              end=NormalHead(size=7), line_color="#555555"))
    panel = column(plot, width=PANEL_WIDTH)
    if failures:
        panel.children.append(Div(text=f"{failures} registrations failed the quality screen."))
    return panel


def measurement_table(raw, fields, *, decimal_places=1):
    source = ColumnDataSource({"csv_row": np.arange(1, len(raw) + 1), **raw[list(fields)]})
    columns = [TableColumn(field="csv_row", title="CSV row", width=65)]
    decimal = HTMLTemplateFormatter(template=f"<%= Number(value).toFixed({decimal_places}) %>")
    columns.extend(
        TableColumn(field=field, title=label, width=195, formatter=decimal)
        for field, label in fields.items()
    )
    return DataTable(
        source=source, columns=columns, index_position=None,
        sortable=False, reorderable=False, autosize_mode="none", height=330,
        scroll_to_selection=False, sizing_mode="stretch_width",
        stylesheets=[InlineStyleSheet(css="""
            .slick-cell.selected {
                background-color: #ffdda6 !important;
                color: #28170b;
                font-weight: 600;
            }
        """)],
    )


def build_dashboard(study_path: Path, output: Path) -> None:
    paired = load_pairs(study_path)
    raw = pd.read_csv(study_path, dtype=str)
    lesion_agreement = []
    lesion_bland_altman = []
    tables = []
    for (measure, title), agreement_label, bland_altman_label in zip(
        LESION_MEASURES.items(), "AB", "CD", strict=True
    ):
        data = paired[measure]
        lesion_agreement.append(column(
            agreement_plot(data, measure, f"{agreement_label}  {title}", lesion=True), width=PANEL_WIDTH
        ))
        lesion_bland_altman.append(bland_altman_plot(
            data, measure, f"{bland_altman_label}  Bland–Altman {title.lower()}"
        ))
        units = " (mm³)" if measure.endswith("_mm3") else ""
        fields = {
            f"{measure}_{method}{suffix}": f"{method.capitalize()} {label}{units}"
            for method in METHODS
            for suffix, label in (("", "at 0.50"), ("_min", "minimum"), ("_max", "maximum"))
        }
        tables.extend((Div(text=f"<h3>{title}</h3>"), measurement_table(raw, fields)))

    brain_panels = []
    for panel, (measure, (title, tick_step)) in zip("BCD", BRAIN_MEASURES.items(), strict=True):
        data = paired[measure]
        differences = (data["sparc"] - data["conventional"]).to_numpy()
        center, lower, upper = np.asarray(agreement_limits(differences)) / 1000
        summary = Div(
            text=f"Mean paired difference {center:+.1f} mL. "
                 f"95% limits of agreement {lower:+.1f} to {upper:+.1f} mL.",
            width=PANEL_WIDTH,
        )
        brain_panels.append(column(
            agreement_plot(data, measure, f"{panel}  {title}", tick_step=tick_step),
            summary, width=PANEL_WIDTH,
        ))
    short_names = {"icv_mm3": "ICV", "white_matter_mm3": "White matter", "gray_matter_mm3": "Gray matter"}
    brain_fields = {
        f"{measure}_{method}": f"{title}, {method} (mm³)"
        for measure, title in short_names.items() for method in METHODS
    }
    tables.extend((Div(text="<h3>Brain volumes</h3>"), measurement_table(raw, brain_fields)))
    alignment = Spacer(width=PANEL_WIDTH)
    alignment_note = ""
    if "alignment" in paired:
        alignment = alignment_panel(paired["alignment"])
        alignment_note = " Panel A shows residual translation and rotation after accounting for prescribed image geometry."
        alignment_fields = {
            f"{measure}_{method}": f"{method.capitalize()} {label.lower()}"
            for measure, label in ALIGNMENT_MEASURES.items() for method in METHODS
        }
        tables.extend((
            Div(text="<h3>FLAIR-to-T1 rigid alignment</h3>"),
            measurement_table(raw, alignment_fields, decimal_places=2),
        ))
    content = column(
        Div(text=f"<h1>SPARC paired MRI measurements</h1><p>{len(raw)} paired examinations "
                 "in participants with multiple sclerosis. Conventional and SPARC measurements "
                 "are shown for automated lesion and brain segmentation.</p>"),
        Div(text="<h2>Lesion agreement</h2><p>Points show the 0.50 probability threshold. "
                 "Orange bars span measurements at thresholds 0.40 and 0.60.</p>"),
        row(*lesion_agreement),
        row(*lesion_bland_altman),
        Div(text=f"<h2>Brain-volume agreement and alignment</h2>"
                 f"<p>SynthSeg soft segmentation volumes.{alignment_note}</p>"),
        row(alignment, brain_panels[0]),
        row(*brain_panels[1:]),
        Div(text="<h2>Paired measurements</h2><p>In the lesion tables, minimum and maximum "
                 "are the lower and higher measurements obtained at probability thresholds "
                 "0.40 and 0.60, calculated separately for each examination and acquisition. "
                 "The primary measurement uses threshold 0.50.</p>"),
        *tables,
        sizing_mode="stretch_width", margin=(12, 24),
    )
    paired_sources = [
        source for source in content.select({"type": ColumnDataSource}) if "csv_row" in source.data
    ]
    highlight_row = CustomJS(
        args={"sources": paired_sources},
        code="""
            const [index] = cb_data.index.indices
            if (index == null)
                return
            const renderer = cb_data.renderer
            const data = renderer.data_source.data
            const rows = new Set([data.csv_row[index]])
            if (renderer.tags.includes("alignment")) {
                for (let i = 0; i < data.csv_row.length; i++) {
                    if (data.translation[i] === data.translation[index] &&
                        data.rotation[i] === data.rotation[index])
                        rows.add(data.csv_row[i])
                }
            }
            for (const source of sources) {
                source.selected.indices = Array.from(
                    source.data.csv_row, (row, i) => rows.has(row) ? i : -1
                ).filter(i => i >= 0)
            }
        """,
    )
    for hover in content.select({"type": HoverTool}):
        hover.callback = highlight_row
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
