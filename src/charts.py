"""Shared chart styles so every step's charts look the same.

Rules: one hue for a single series, thin bars (<= 24px) with a 4px rounded end
and a square baseline, a dashed reference line in muted ink, a recessive grid,
hover tooltips, and text in text colors (never the series color).
"""

from __future__ import annotations

import altair as alt
import pandas as pd

SERIES_1 = "#2a78d6"      # categorical slot 1 (blue)
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BAR_SIZE = 18
ROW_HEIGHT = 30


def rate_bars(
    data: pd.DataFrame,
    label: str,
    rate: str,
    overall: float,
    count: str | None = None,
    overall_label: str = "All postings",
) -> alt.LayerChart:
    """Horizontal bars of a rate (0-1) per row, sorted, with a dashed line at the overall rate."""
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
