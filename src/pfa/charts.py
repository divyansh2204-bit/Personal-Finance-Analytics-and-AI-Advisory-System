"""Plotly figure builders. Colours follow a validated categorical order (fixed, never cycled);
more than 7 categories fold into "Other". Single y-axis per chart."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#9a9893"
POS, NEG = "#2a78d6", "#e34948"       # diverging poles (net cash flow)
GOOD, CRITICAL = "#0ca30c", "#d03b3b"  # status
INK2 = "#7a7974"
FONT = dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13)


def _layout(fig: go.Figure, title: str, y_title: str = "₹", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15)), height=height, font=FONT,
        margin=dict(l=8, r=8, t=48, b=8), hovermode="x unified", bargap=0.25, bargroupgap=0.06,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(title=y_title, gridcolor="rgba(128,128,128,0.18)", zeroline=True,
                     zerolinecolor="rgba(128,128,128,0.45)", tickformat=",.0f")
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    return fig


def _month_labels(idx) -> list[str]:
    return [pd.Period(m, freq="M").strftime("%b %Y") for m in idx]


def category_colors(categories: list[str]) -> dict[str, str]:
    """Stable entity->colour map: colour follows the category name, not its rank in a given view."""
    order = sorted(categories)
    return {c: SERIES[i % len(SERIES)] for i, c in enumerate(order)}


def income_vs_expenses(ms: pd.DataFrame) -> go.Figure:
    x = _month_labels(ms.index)
    fig = go.Figure([
        go.Bar(name="Income", x=x, y=ms["income"], marker_color=SERIES[0], hovertemplate="₹%{y:,.0f}"),
        go.Bar(name="Spending (net of refunds)", x=x, y=ms["expenses"], marker_color=SERIES[1], hovertemplate="₹%{y:,.0f}"),
    ])
    fig.update_layout(barmode="group")
    return _layout(fig, "Monthly income vs spending (transfers excluded)")


def net_cash_flow(ms: pd.DataFrame) -> go.Figure:
    x = _month_labels(ms.index)
    colors = [POS if v >= 0 else NEG for v in ms["net_cash_flow"]]
    fig = go.Figure(go.Bar(x=x, y=ms["net_cash_flow"], marker_color=colors, name="Net cash flow",
                           hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>"))
    fig.update_layout(showlegend=False, hovermode="closest")
    return _layout(fig, "Net cash flow by month (blue = surplus, red = deficit)")


def savings_rate(ms: pd.DataFrame) -> go.Figure:
    x = _month_labels(ms.index)
    fig = go.Figure(go.Scatter(x=x, y=ms["savings_rate_pct"], mode="lines+markers", name="Savings rate",
                               line=dict(color=SERIES[0], width=2), marker=dict(size=8),
                               connectgaps=False, hovertemplate="%{y:.1f}%<extra></extra>"))
    fig = _layout(fig, "Savings rate % (gap = month with no income, rate undefined)", "%")
    fig.update_yaxes(tickformat=".0f")
    fig.update_layout(showlegend=False)
    return fig


def category_stacked(pv: pd.DataFrame, top_n: int = 7) -> go.Figure:
    totals = pv.sum().sort_values(ascending=False)
    keep = [c for c in totals.index[:top_n] if totals[c] > 0]
    data = pv[keep].copy()
    rest = [c for c in pv.columns if c not in keep]
    if rest:
        data["Other"] = pv[rest].sum(axis=1)
    cmap = category_colors(list(pv.columns))
    x = _month_labels(data.index)
    fig = go.Figure()
    for c in data.columns:
        fig.add_bar(name=c, x=x, y=data[c].clip(lower=0), marker_color=OTHER if c == "Other" else cmap[c],
                    marker_line_width=1, marker_line_color="rgba(252,252,251,0.9)", hovertemplate="₹%{y:,.0f}")
    fig.update_layout(barmode="stack")
    fig = _layout(fig, f"Monthly spending by category (top {top_n} + Other)", height=420)
    fig.update_traces(marker_line_width=1, selector=dict(type="bar"))
    return fig


def category_bars(totals: pd.Series, title: str) -> go.Figure:
    t = totals[totals > 0].sort_values()
    share = (t / t.sum() * 100).round(1)
    fig = go.Figure(go.Bar(x=t.values, y=t.index, orientation="h", marker_color=SERIES[0],
                           text=[f"{s}%" for s in share], textposition="outside",
                           customdata=share, hovertemplate="%{y}: ₹%{x:,.0f} (%{customdata}%)<extra></extra>"))
    fig = _layout(fig, title, "", height=max(300, 32 * len(t) + 80))
    fig.update_xaxes(tickformat=",.0f", title="₹", showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    fig.update_yaxes(title=None, gridcolor="rgba(0,0,0,0)")
    fig.update_layout(showlegend=False, hovermode="closest")
    return fig


def category_line(series: pd.Series, name: str, avg: float | None = None) -> go.Figure:
    x = _month_labels(series.index)
    fig = go.Figure(go.Scatter(x=x, y=series.values, mode="lines+markers", name=name,
                               line=dict(color=SERIES[0], width=2), marker=dict(size=8), hovertemplate="₹%{y:,.0f}<extra></extra>"))
    if avg is not None:
        fig.add_hline(y=avg, line_dash="dot", line_color=INK2, annotation_text=f"average ₹{avg:,.0f}",
                      annotation_position="top left")
    fig.update_layout(showlegend=False)
    return _layout(fig, f"{name}: monthly net spending")


def budget_vs_actual(bv: pd.DataFrame) -> go.Figure:
    d = bv.dropna(subset=["budget"]).sort_values("used_pct")
    colors = [CRITICAL if s == "over budget" else GOOD for s in d["status"]]
    fig = go.Figure()
    fig.add_bar(name="Actual", y=d["category"], x=d["actual"], orientation="h", marker_color=colors,
                customdata=d[["budget", "used_pct"]].values,
                hovertemplate="%{y}: ₹%{x:,.0f} of ₹%{customdata[0]:,.0f} (%{customdata[1]:.0f}%)<extra></extra>")
    fig.add_scatter(name="Budget", y=d["category"], x=d["budget"], mode="markers",
                    marker=dict(symbol="line-ns", size=22, line=dict(width=3, color="#52514e")),
                    hovertemplate="Budget ₹%{x:,.0f}<extra></extra>")
    fig = _layout(fig, "Actual vs budget (bar = actual; vertical tick = budget; red = over, green = within)", "",
                  height=max(300, 34 * len(d) + 90))
    fig.update_xaxes(tickformat=",.0f", title="₹", showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    fig.update_layout(hovermode="closest")
    return fig


def budget_history_chart(long: pd.DataFrame, category: str) -> go.Figure:
    d = long[long["category"] == category]
    x = _month_labels(d["month"])
    colors = [CRITICAL if o else GOOD for o in d["over"]]
    fig = go.Figure(go.Bar(x=x, y=d["actual"], marker_color=colors, name="Actual", hovertemplate="₹%{y:,.0f}<extra></extra>"))
    if len(d):
        fig.add_hline(y=float(d["budget"].iloc[0]), line_dash="dash", line_color="#52514e",
                      annotation_text=f"current budget ₹{float(d['budget'].iloc[0]):,.0f}", annotation_position="top left")
    fig.update_layout(showlegend=False, hovermode="closest")
    return _layout(fig, f"{category}: monthly spending vs current budget")


def recurring_bars(rec: pd.DataFrame) -> go.Figure:
    d = rec.sort_values("monthly_equivalent")
    fig = go.Figure(go.Bar(x=d["monthly_equivalent"], y=d["merchant"], orientation="h", marker_color=SERIES[0],
                           customdata=d[["frequency", "typical_amount"]].values,
                           hovertemplate="%{y}: ₹%{x:,.0f}/month (%{customdata[0]}, typical ₹%{customdata[1]:,.0f})<extra></extra>"))
    fig = _layout(fig, "Monthly-equivalent cost of active recurring payments", "", height=max(300, 30 * len(d) + 80))
    fig.update_xaxes(tickformat=",.0f", title="₹ per month", showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    fig.update_layout(showlegend=False, hovermode="closest")
    return fig
