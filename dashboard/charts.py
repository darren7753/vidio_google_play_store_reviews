"""ECharts options. Colors that carry a meaning are set here; the rest come from the theme."""

import pandas as pd
import streamlit as st

COLORS = {
    "light": {"main": "#348BF4", "soft": "#BBD8FB", "positive": "#0B8A6B", "negative": "#D93A40", "ink": "#6B7280", "text": "#1A1C21", "surface": "#FFFFFF"},
    "dark": {"main": "#348BF4", "soft": "#26466F", "positive": "#2CC29C", "negative": "#FF7B7F", "ink": "#9498A1", "text": "#F2F4F8", "surface": "#0F1012"},
}  # fmt: skip
GRID = {"left": 14, "right": 16, "top": 12, "bottom": 4, "containLabel": True}
LEGEND = {"top": 0, "left": 0, "icon": "roundRect", "itemWidth": 10, "itemHeight": 10, "itemGap": 18}


def color(name: str) -> str:
    return COLORS["dark" if st.context.theme.type == "dark" else "light"][name]


def _time_axis(gap: bool) -> dict:
    return {"type": "category", "boundaryGap": gap, "axisTick": {"show": False}, "axisLabel": {"hideOverlap": True}}


def trend(values: pd.Series, labels: list[str], name: str, picked: int, *, number: str, kind: str = "line",
          y_min: float = 0, y_max: float | None = None, axis: str = "{value}") -> dict:  # fmt: skip
    """One metric over time. The picked period is highlighted and the average is a dashed line."""
    source = pd.DataFrame({"date": labels, name: values.round(2).to_numpy()})
    source["Picked"] = [v if i == picked else None for i, v in enumerate(source[name])]
    average = float(values.mean())
    dips = kind == "line" and picked > 0 and values.iloc[picked] < values.iloc[picked - 1]  # keep the label off the line
    base = {"name": name, "encode": {"x": "date", "y": name}}
    if kind == "bar":
        main = base | {"type": "bar", "barMaxWidth": 24, "itemStyle": {"color": color("soft"), "borderRadius": [4, 4, 0, 0]}}
        dot = {"type": "bar", "barMaxWidth": 24, "barGap": "-100%", "itemStyle": {"color": color("main"), "borderRadius": [4, 4, 0, 0]}}
    else:
        main = base | {"type": "line", "symbol": "circle", "symbolSize": 6, "lineStyle": {"width": 2, "color": color("main")},
                       "itemStyle": {"color": color("main")}, "showSymbol": len(source) <= 16}  # fmt: skip
        dot = {"type": "scatter", "symbolSize": 13, "itemStyle": {"color": color("main"), "borderColor": color("surface"), "borderWidth": 2, "opacity": 1}}
    main["markLine"] = {
        "silent": True, "symbol": "none", "data": [{"yAxis": round(average, 2)}],
        "lineStyle": {"type": "dashed", "width": 1.5, "color": color("ink")},
        "label": {"show": False},
    }  # fmt: skip
    return {
        "dataset": {"source": source},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow" if kind == "bar" else "line"}, "valueFormatter": number},
        "grid": GRID | {"right": 24, "top": 24},
        "xAxis": _time_axis(kind == "bar"),
        "yAxis": {"type": "value", "min": y_min, "max": y_max, "axisLabel": {"formatter": axis}},
        "series": [
            main,
            dot | {"name": "Picked", "silent": True, "z": 5, "tooltip": {"show": False}, "encode": {"x": "date", "y": "Picked"},
                   "label": {"show": True, "position": "bottom" if dips else "top", "distance": 9, "formatter": number, "fontWeight": 700, "fontSize": 13, "color": color("text")}},
        ],
    }  # fmt: skip


def topics(rows: pd.DataFrame, before: str | None) -> dict:
    """How common each complaint is, with a mark for the period before and the change beside it.

    `rows` has the columns topic, now, before, change and clear.
    """
    def label(r) -> str:
        if before is None:
            return f"{{now|{r.now:.2f}%}}"
        change = round(r.change, 2) + 0.0
        style = "same" if not change else ("worse" if change > 0 else "better") + ("Clear" if r.clear else "")
        return f"{{now|{r.now:.2f}%}}{{{style}|{change:+.2f} pp}}"

    source = rows[["topic", "now", "before"]].round(2).copy()
    source["label"] = [label(r) for r in rows.itertuples()]
    top = max(rows["now"].max(), rows["before"].fillna(0).max())
    series = [
        {
            "name": "Now",
            "type": "bar",
            "barMaxWidth": 16,
            "itemStyle": {"color": color("main"), "borderRadius": [0, 4, 4, 0]},
            "encode": {"x": "now", "y": "topic", "tooltip": ["now"]},
        },
        {  # an invisible bar as long as the chart, so all labels line up on the right
            "name": "label", "type": "bar", "barGap": "-100%", "barMaxWidth": 16, "silent": True, "tooltip": {"show": False},
            "itemStyle": {"color": "transparent"}, "data": [round(top * 1.04, 2)] * len(rows),
            "label": {"show": True, "position": "right", "formatter": "{b}"},
        },
    ]  # fmt: skip
    series[1] = {
        **series[1],
        "data": [{"value": round(top * 1.04, 2), "label": {"formatter": text}} for text in source["label"]],
        "label": {
            "show": True, "position": "right", "align": "left",
            "rich": {
                "now": {"width": 48, "align": "right", "fontWeight": 600, "color": color("text"), "fontSize": 12},
                **{
                    f"{style}{weight}": {"width": 74, "align": "right", "color": color(name), "fontSize": 12,
                                         "fontWeight": 700 if weight else 400}
                    for style, name in (("same", "ink"), ("worse", "negative"), ("better", "positive"))
                    for weight in ("", "Clear")
                },
            },
        },
    }  # fmt: skip
    if before is not None:
        series.append(
            {
                "name": "Before", "type": "scatter", "symbol": "rect", "symbolSize": [3, 20], "z": 5,
                "itemStyle": {"color": color("ink")}, "encode": {"x": "before", "y": "topic", "tooltip": ["before"]},
            }
        )  # fmt: skip
    return {
        "dataset": {"source": source.drop(columns="label").rename(columns={"now": "now", "before": "before"})},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.2f%%"},
        "grid": GRID | {"right": 136, "top": 4},
        "xAxis": {"type": "value", "show": False, "max": round(top * 1.04, 2)},
        "yAxis": {"type": "category", "inverse": True, "data": rows["topic"].tolist(), "axisTick": {"show": False}, "axisLine": {"show": False}},
        "series": series,
    }  # fmt: skip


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
