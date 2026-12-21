"""ECharts options. Colors that carry a meaning are set here; the rest come from the theme."""

import pandas as pd
import streamlit as st

COLORS = {
    "light": {"positive": "#0FA37F", "neutral": "#F2A600", "negative": "#E5484D", "muted": "#C3C7D0", "surface": "#FFFFFF"},
    "dark": {"positive": "#0FA37F", "neutral": "#D28E05", "negative": "#E5484D", "muted": "#565B66", "surface": "#0F1012"},
}  # fmt: skip
GRID = {"left": 14, "right": 16, "top": 12, "bottom": 4, "containLabel": True}
LEGEND = {"top": 0, "left": 0, "icon": "roundRect", "itemWidth": 10, "itemHeight": 10, "itemGap": 18}


def color(name: str) -> str:
    return COLORS["dark" if st.context.theme.type == "dark" else "light"][name]


def _time_axis(gap: bool) -> dict:
    return {"type": "category", "boundaryGap": gap, "axisTick": {"show": False}, "axisLabel": {"hideOverlap": True}}


def sentiment(table: pd.DataFrame, labels: list[str], names: dict[str, str], share: bool) -> dict:
    """Stacked bars of negative, neutral and positive reviews."""
    values = table.div(table.sum(axis=1).replace(0, 1), axis=0) * 100 if share else table
    source = values.round(2).rename(columns=names)
    order = ["negative", "neutral", "positive"]
    source = source[[names[k] for k in order]]
    source.insert(0, "date", labels)
    return {
        "dataset": {"source": source.reset_index(drop=True)},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.2f%%" if share else "%,d"},
        "legend": LEGEND | {"data": [names[k] for k in order]},
        "grid": GRID | {"top": 36},
        "xAxis": _time_axis(True),
        "yAxis": {"type": "value", "max": 100 if share else None, "axisLabel": {"formatter": "{value}%" if share else "{value}"}},
        "series": [
            {
                "name": names[k],
                "type": "bar",
                "stack": "sentiment",
                "barMaxWidth": 24,
                "itemStyle": {"color": color(k), "borderColor": color("surface"), "borderWidth": 1},
                "encode": {"x": "date", "y": names[k]},
            }
            for k in order
        ],
    }  # fmt: skip


def line(series: pd.Series, labels: list[str], name: str, *, number: str, y_min: float = 0,
         y_max: float | None = None, axis: str = "{value}") -> dict:  # fmt: skip
    """One line over time, with its last value labeled."""
    source = pd.DataFrame({"date": labels, name: series.round(2).to_numpy()})
    return {
        "dataset": {"source": source},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}, "valueFormatter": number},
        "grid": GRID | {"left": 24, "right": 60},
        "xAxis": _time_axis(False),
        "yAxis": {"type": "value", "min": y_min, "max": y_max, "axisLabel": {"formatter": axis}},
        "series": [
            {
                "name": name,
                "type": "line",
                "showSymbol": len(source) <= 30,
                "symbolSize": 8,
                "connectNulls": True,
                "lineStyle": {"width": 2},
                "areaStyle": {"opacity": 0.1} if y_min == 0 else None,
                "endLabel": {"show": True, "formatter": number, "fontWeight": 600, "color": "inherit"},
                "encode": {"x": "date", "y": name},
            }
        ],
    }


def bars(values: pd.Series, name: str, *, number: str) -> dict:
    """Horizontal bars, one color, with the value at each tip."""
    source = pd.DataFrame({"label": values.index, name: values.round(2).to_numpy()})
    return {
        "dataset": {"source": source},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": number},
        "grid": GRID | {"right": 64, "top": 0},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "axisLine": {"show": False}},
        "series": [
            {
                "name": name,
                "type": "bar",
                "barMaxWidth": 18,
                "itemStyle": {"borderRadius": [0, 4, 4, 0]},
                "label": {"show": True, "position": "right", "formatter": number},
                "encode": {"x": name, "y": "label"},
            }
        ],
    }


def compare(values: pd.DataFrame, *, number: str) -> dict:
    """Horizontal bars for this and the earlier release. The earlier one is gray."""
    now, before = values.columns
    source = values.round(2).reset_index(names="label")
    bar = {"type": "bar", "barMaxWidth": 12, "barGap": "15%"}
    return {
        "dataset": {"source": source},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": number},
        "legend": LEGEND | {"data": [now, before]},
        "grid": GRID | {"right": 64, "top": 32},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "axisLine": {"show": False}},
        "series": [
            bar | {"name": now, "itemStyle": {"borderRadius": [0, 4, 4, 0]}, "encode": {"x": now, "y": "label"},
                   "label": {"show": True, "position": "right", "formatter": number}},
            bar | {"name": before, "itemStyle": {"color": color("muted"), "borderRadius": [0, 4, 4, 0]},
                   "encode": {"x": before, "y": "label"},
                   "label": {"show": True, "position": "right", "formatter": number, "fontSize": 10, "opacity": 0.7}},
        ],
    }  # fmt: skip


def lines(table: pd.DataFrame, labels: list[str], *, number: str, axis: str = "{value}") -> dict:
    """Up to four lines over time, in a fixed color order."""
    source = table.round(2).reset_index(drop=True)
    source.insert(0, "date", labels)
    return {
        "dataset": {"source": source},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}, "valueFormatter": number},
        "legend": LEGEND | {"data": list(table.columns)},
        "grid": GRID | {"left": 24, "right": 24, "top": 36},
        "xAxis": _time_axis(False),
        "yAxis": {"type": "value", "min": 0, "axisLabel": {"formatter": axis}},
        "series": [
            {
                "name": name,
                "type": "line",
                "showSymbol": False,
                "lineStyle": {"width": 2},
                "emphasis": {"focus": "series"},
                "encode": {"x": "date", "y": name},
            }
            for name in table.columns
        ],
    }


def sentiment_split(shares: pd.DataFrame, names: dict[str, str]) -> dict:
    """One full bar per period, split into negative, neutral and positive, newest on top."""
    order = ["negative", "neutral", "positive"]
    source = shares[order].round(2).rename(columns=names)
    for key in order:  # a label only where it fits
        source[f"{key}_label"] = [f"{v:.2f}%" if v >= 9 else "" for v in shares[key]]
    source.insert(0, "period", shares.index)
    return {
        "dataset": {"source": source.reset_index(drop=True)},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.2f%%"},
        "legend": LEGEND | {"data": [names[k] for k in order]},
        "grid": GRID | {"top": 40, "right": 8},
        "xAxis": {"type": "value", "max": 100, "show": False},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "axisLine": {"show": False}},
        "series": [
            {
                "name": names[k],
                "type": "bar",
                "stack": "all",
                "barMaxWidth": 44,
                "itemStyle": {"color": color(k), "borderColor": color("surface"), "borderWidth": 1},
                "label": {"show": True, "formatter": f"{{@{k}_label}}", "color": "#FFFFFF" if k != "neutral" else "#1A1C21"},
                "encode": {"x": names[k], "y": "period", "tooltip": [names[k]]},
            }
            for k in order
        ],
    }
