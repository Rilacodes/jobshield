"""Shared chart styles so every step's charts look the same.

Rules: one hue for a single series, thin bars (<= 24px) with a 4px rounded end
and a square baseline, a dashed reference line in muted ink, a recessive grid,
hover tooltips, and text in text colors (never the series color).
"""

from __future__ import annotations

import altair as alt
import pandas as pd

# Light and dark steps of the same validated palette. Dark mode is its own set of
# colors, chosen for a dark background, not an automatic flip.
LIGHT = {"series": "#2a78d6", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df",
         "surface": "#ffffff", "categorical": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]}
DARK = {"series": "#3987e5", "text": "#f0efec", "muted": "#c3c2b7", "grid": "#3a3a37",
        "surface": "#0e1117", "categorical": ["#3987e5", "#d95926", "#199e70", "#c98500"]}

# Kept for code that imports them; charts below pick light or dark per viewer.
SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = LIGHT["series"], LIGHT["text"], LIGHT["muted"], LIGHT["grid"]
BAR_SIZE = 18
ROW_HEIGHT = 30


def theme_colors(mode: str | None = None) -> dict:
    """The color set for the viewer's Streamlit theme ("light" or "dark").

    Reads st.context.theme when available (Streamlit 1.46+); falls back to light.
    """
    if mode is None:
        try:
            import streamlit as st

            mode = getattr(getattr(st.context, "theme", None), "type", None)
        except Exception:
            mode = None
    return DARK if mode == "dark" else LIGHT


def rate_bars(
    data: pd.DataFrame,
    label: str,
    rate: str,
    overall: float,
    count: str | None = None,
    overall_label: str = "All postings",
) -> alt.LayerChart:
    """Horizontal bars of a rate (0-1) per row, sorted, with a dashed line at the overall rate."""
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    tooltip = [alt.Tooltip(f"{label}:N", title=label.capitalize()),
               alt.Tooltip(f"{rate}:Q", title="Scam rate", format=".1%")]
    if count:
        tooltip.append(alt.Tooltip(f"{count}:Q", title="Postings", format=","))
    max_rate = max(float(data[rate].max()) if len(data) else 0.0, overall)
    x = alt.X(
        f"{rate}:Q",
        title="Share of postings that are scams",
        axis=alt.Axis(format="%", grid=True, gridColor=GRID, domain=False, tickColor=GRID,
                      labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY, titleFontWeight="normal"),
        scale=alt.Scale(domain=[0, max_rate * 1.15]),
    )
    y = alt.Y(f"{label}:N", sort="-x", title=None,
              axis=alt.Axis(labelColor=TEXT_PRIMARY, labelLimit=260, labelOverlap=False,
                            domain=False, ticks=False))
    bars = alt.Chart(data).mark_bar(
        color=SERIES_1, size=BAR_SIZE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4,
    ).encode(x=x, y=y, tooltip=tooltip)
    values = alt.Chart(data).mark_text(align="left", dx=6, color=TEXT_PRIMARY, fontSize=12).encode(
        x=alt.X(f"{rate}:Q"), y=alt.Y(f"{label}:N", sort="-x"), text=alt.Text(f"{rate}:Q", format=".1%"),
    )
    ref_df = pd.DataFrame({"overall": [overall], "label": [f"{overall_label}: {overall:.1%}"]})
    rule = alt.Chart(ref_df).mark_rule(color=TEXT_SECONDARY, strokeDash=[4, 4], strokeWidth=1.5).encode(
        x="overall:Q", tooltip=[alt.Tooltip("label:N", title="Reference")],
    )
    rule_text = alt.Chart(ref_df).mark_text(
        align="left", baseline="bottom", dx=4, dy=-4, color=TEXT_SECONDARY, fontSize=11,
    ).encode(x="overall:Q", y=alt.value(0), text="label:N")
    return (
        alt.layer(bars, values, rule, rule_text)
        # A fixed step per row keeps bars thin with air between them, however many rows.
        .properties(height=alt.Step(ROW_HEIGHT), padding={"top": 18, "left": 4, "right": 40, "bottom": 4})
        .configure_view(strokeWidth=0)
    )


def score_dots(data: pd.DataFrame, label: str, score: str, sd: str, title: str = "Cross-validated AUC") -> alt.LayerChart:
    """One dot per row with a ± whisker. The axis is zoomed to the scores, so small gaps show.

    Use for scores that are all close together (like AUCs of 0.97-0.99), where bars from
    zero would hide the differences.
    """
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    lo = float((data[score] - data[sd]).min())
    hi = float((data[score] + data[sd]).max())
    pad = max((hi - lo) * 0.25, 0.002)
    domain = [max(lo - pad, 0), min(hi + pad, 1)]
    d = data.assign(_lo=data[score] - data[sd], _hi=data[score] + data[sd])
    order = d.sort_values(score, ascending=False)[label].tolist()  # best score on top
    y = alt.Y(f"{label}:N", sort=order, title=None,
              axis=alt.Axis(labelColor=TEXT_PRIMARY, labelLimit=260, labelOverlap=False, domain=False, ticks=False))
    x_axis = alt.Axis(format=".3f", grid=True, gridColor=GRID, domain=False, tickColor=GRID,
                      labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY, titleFontWeight="normal")
    tooltip = [alt.Tooltip(f"{label}:N", title="Model"), alt.Tooltip(f"{score}:Q", title=title, format=".4f"),
               alt.Tooltip(f"{sd}:Q", title="± SD across folds", format=".4f")]
    whisk = alt.Chart(d).mark_rule(color=SERIES_1, strokeWidth=2).encode(
        x=alt.X("_lo:Q", scale=alt.Scale(domain=domain, zero=False), title=title, axis=x_axis),
        x2="_hi:Q", y=y, tooltip=tooltip)
    dots = alt.Chart(d).mark_point(filled=True, size=110, color=SERIES_1, opacity=1,
                                   stroke=c["surface"], strokeWidth=2).encode(
        x=alt.X(f"{score}:Q"), y=alt.Y(f"{label}:N", sort=order), tooltip=tooltip)
    text = alt.Chart(d).mark_text(align="left", dx=10, dy=-10, color=TEXT_PRIMARY, fontSize=12).encode(
        x=alt.X(f"{score}:Q"), y=alt.Y(f"{label}:N", sort=order), text=alt.Text(f"{score}:Q", format=".3f"))
    return (alt.layer(whisk, dots, text)
            .properties(height=alt.Step(40), padding={"top": 8, "left": 4, "right": 40, "bottom": 4})
            .configure_view(strokeWidth=0))


def tuning_curve(data: pd.DataFrame, param: str, score: str, sd: str, log_x: bool = False,
                 param_title: str | None = None) -> alt.LayerChart:
    """Mean CV score across a knob's values, with a ± band (one series, 2px line, 8px markers)."""
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    d = data.assign(_lo=data[score] - data[sd], _hi=data[score] + data[sd])
    scale = alt.Scale(type="log") if log_x else alt.Scale()
    x = alt.X(f"{param}:Q", scale=scale, title=param_title or param,
              axis=alt.Axis(grid=False, domainColor=GRID, tickColor=GRID, labelColor=TEXT_SECONDARY,
                            titleColor=TEXT_SECONDARY, titleFontWeight="normal"))
    y_axis = alt.Axis(format=".3f", grid=True, gridColor=GRID, domain=False, ticks=False,
                      labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY, titleFontWeight="normal")
    tooltip = [alt.Tooltip(f"{param}:Q", title=param_title or param),
               alt.Tooltip(f"{score}:Q", title="CV AUC", format=".4f"),
               alt.Tooltip(f"{sd}:Q", title="± SD", format=".4f")]
    band = alt.Chart(d).mark_area(color=SERIES_1, opacity=0.12).encode(
        x=x, y=alt.Y("_lo:Q", scale=alt.Scale(zero=False), title="CV AUC", axis=y_axis), y2="_hi:Q")
    line = alt.Chart(d).mark_line(color=SERIES_1, strokeWidth=2).encode(x=x, y=alt.Y(f"{score}:Q"))
    pts = alt.Chart(d).mark_point(filled=True, size=80, color=SERIES_1, opacity=1, stroke=c["surface"],
                                  strokeWidth=2).encode(x=x, y=alt.Y(f"{score}:Q"), tooltip=tooltip)
    return (alt.layer(band, line, pts).properties(height=220)
            .configure_view(strokeWidth=0))


# Categorical slots 1-4 (validated together: CVD and normal-vision separation pass).
# Slots 3-4 are light on white, so charts using them also carry a legend and a table view.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def roc_lines(data: pd.DataFrame, series: str, order: list[str]) -> alt.LayerChart:
    """ROC curves, one line per model in a fixed color order, with the guessing diagonal."""
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    colors = alt.Scale(domain=order, range=c["categorical"][: len(order)])
    axis = dict(grid=True, gridColor=GRID, domain=False, ticks=False, labelColor=TEXT_SECONDARY,
                titleColor=TEXT_SECONDARY, titleFontWeight="normal", format="%")
    x = alt.X("false alarm rate:Q", title="Real postings flagged (false alarm rate)",
              scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(**axis))
    y = alt.Y("scams caught (recall):Q", title="Scams caught (recall)", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(**axis))
    diag = alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(
        color=TEXT_SECONDARY, strokeDash=[4, 4], strokeWidth=1).encode(x="a:Q", y="a:Q")
    lines = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=x, y=y,
        color=alt.Color(f"{series}:N", scale=colors, sort=order,
                        legend=alt.Legend(title=None, orient="bottom-right", labelColor=TEXT_PRIMARY,
                                          labelLimit=260, symbolStrokeWidth=3)),
        order="false alarm rate:Q",
        tooltip=[alt.Tooltip(f"{series}:N", title="Model"),
                 alt.Tooltip("false alarm rate:Q", format=".1%", title="False alarms"),
                 alt.Tooltip("scams caught (recall):Q", format=".1%", title="Scams caught")],
    )
    return (alt.layer(diag, lines).properties(height=360).configure_view(strokeWidth=0))


def cost_by_cutoff(curve: pd.DataFrame, chosen: float, money: str = "$") -> alt.LayerChart:
    """Total cost at each cutoff (one series) with a dashed line at the chosen cutoff."""
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    axis = dict(grid=True, gridColor=GRID, domain=False, ticks=False, labelColor=TEXT_SECONDARY,
                titleColor=TEXT_SECONDARY, titleFontWeight="normal")
    x = alt.X("cutoff:Q", title="Cutoff: flag a posting when its scam probability is at least this",
              scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".1f", values=[i / 10 for i in range(11)], **axis))
    tooltip = [alt.Tooltip("cutoff:Q", format=".2f", title="Cutoff"),
               alt.Tooltip("cost:Q", format=",.0f", title=f"Total cost ({money})"),
               alt.Tooltip("recall:Q", format=".1%", title="Scams caught"),
               alt.Tooltip("precision:Q", format=".1%", title="Flags that are scams"),
               alt.Tooltip("flagged:Q", format=",", title="Postings flagged")]
    line = alt.Chart(curve).mark_line(color=SERIES_1, strokeWidth=2).encode(
        x=x, y=alt.Y("cost:Q", title=f"Total cost ({money})", axis=alt.Axis(format="~s", **axis)))
    hover = alt.Chart(curve).mark_point(size=60, opacity=0).encode(x="cutoff:Q", y="cost:Q", tooltip=tooltip)
    pick = curve.iloc[[(curve["cutoff"] - chosen).abs().idxmin()]]
    rule = alt.Chart(pick).mark_rule(color=TEXT_SECONDARY, strokeDash=[4, 4], strokeWidth=1.5).encode(x="cutoff:Q")
    dot = alt.Chart(pick).mark_point(filled=True, size=110, color=SERIES_1, opacity=1, stroke=c["surface"],
                                     strokeWidth=2).encode(x="cutoff:Q", y="cost:Q", tooltip=tooltip)
    label = alt.Chart(pick.assign(text=[f"chosen cutoff {chosen:.2f}"])).mark_text(
        align="left", dx=8, dy=-12, color=TEXT_PRIMARY, fontSize=12).encode(x="cutoff:Q", y="cost:Q", text="text:N")
    return (alt.layer(line, hover, rule, dot, label).properties(height=260).configure_view(strokeWidth=0))


def value_bars(data: pd.DataFrame, label: str, value: str, axis_title: str, fmt: str = ".3f",
               tooltip_extra: list | None = None) -> alt.LayerChart:
    """Horizontal bars of a non-negative value per row, largest on top, value printed at the bar end."""
    c = theme_colors()
    SERIES_1, TEXT_PRIMARY, TEXT_SECONDARY, GRID = c["series"], c["text"], c["muted"], c["grid"]
    order = data.sort_values(value, ascending=False)[label].tolist()
    x = alt.X(f"{value}:Q", title=axis_title, scale=alt.Scale(zero=True),
              axis=alt.Axis(format=fmt, grid=True, gridColor=GRID, domain=False, tickColor=GRID,
                            labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY, titleFontWeight="normal"))
    y = alt.Y(f"{label}:N", sort=order, title=None,
              axis=alt.Axis(labelColor=TEXT_PRIMARY, labelLimit=260, labelOverlap=False, domain=False, ticks=False))
    tooltip = [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)] + (tooltip_extra or [])
    bars = alt.Chart(data).mark_bar(color=SERIES_1, size=BAR_SIZE, cornerRadiusTopRight=4,
                                    cornerRadiusBottomRight=4).encode(x=x, y=y, tooltip=tooltip)
    text = alt.Chart(data).mark_text(align="left", dx=6, color=TEXT_PRIMARY, fontSize=12).encode(
        x=alt.X(f"{value}:Q"), y=alt.Y(f"{label}:N", sort=order), text=alt.Text(f"{value}:Q", format=fmt))
    return (alt.layer(bars, text)
            .properties(height=alt.Step(ROW_HEIGHT), padding={"top": 8, "left": 4, "right": 48, "bottom": 4})
            .configure_view(strokeWidth=0))
