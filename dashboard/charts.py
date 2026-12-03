"""API 응답 값으로 Plotly 그림을 만든다. 계산은 표시용 정렬·누적만 한다."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# 발산 쌍(그린↔테라코타). 범례 문구로도 방향을 알려 색에만 의존하지 않는다.
POSITIVE = "#2f7a57"
NEGATIVE = "#b5533c"
NEUTRAL = "#a39e93"
LIMIT = "#b5533c"
BAR = "#2f7a57"


def _layout(figure, *, height=340, percent=False, legend=True, x_title=None, y_title=None):
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 36 if legend else 12, "b": 8},
        hovermode="x unified",
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
    )
    figure.update_xaxes(title=x_title, showgrid=False)
    figure.update_yaxes(title=y_title, zeroline=True, tickformat=".1%" if percent else None)
    return figure


def series_frame(points, index="timestamp"):
    """[{index, value, series}] → index×series 표. 시각은 서울 시간으로 표시한다."""
    frame = pd.DataFrame(points)
    if index == "timestamp":
        frame[index] = pd.to_datetime(frame[index], utc=True).dt.tz_convert("Asia/Seoul")
    if "series" not in frame:
        frame["series"] = "value"
    return frame.pivot(index=index, columns="series", values="value").sort_index()


def line_chart(frame, *, percent=False, x_title=None, y_title=None, limit=None):
    figure = go.Figure()
    for name in frame.columns:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[name],
                name=str(name),
                mode="lines",
                line={"width": 2},
                hovertemplate=(
                    "%{y:.2%}<extra>%{fullData.name}</extra>"
                    if percent
                    else "%{y:,.4g}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    if limit is not None:
        figure.add_hline(
            y=limit,
            line={"color": LIMIT, "width": 1.5, "dash": "dash"},
            annotation_text=f"한도 {abs(limit):.1%}",
            annotation_position="bottom right",
        )
    return _layout(
        figure,
        percent=percent,
        legend=len(frame.columns) > 1,
        x_title=x_title,
        y_title=y_title,
    )


def drawdown_chart(frame, limit=None):
    """낙폭이 음수로 저장됐으면 한도선도 음수 쪽에 그린다."""
    values = frame.stack().dropna()
    negative = not values.empty and (values <= 0).all()
    line = None if limit is None else (-limit if negative else limit)
    figure = line_chart(frame, percent=True, limit=line)
    figure.update_traces(fill="tozeroy", fillcolor="rgba(47, 122, 87, 0.12)")
    return figure


def weights_chart(frame):
    """비중 내림차순 가로 막대. frame은 asset 인덱스와 weight 열을 가진다."""
    ordered = frame.sort_values("weight")
    figure = go.Figure(
        go.Bar(
            x=ordered["weight"],
            y=ordered.index.astype(str),
            orientation="h",
            text=[f"{value:.1%}" for value in ordered["weight"]],
            textposition="outside",
            cliponaxis=False,
            marker={"cornerradius": 4, "color": BAR},
            hovertemplate="%{y}: %{x:.2%}<extra></extra>",
        )
    )
    _layout(figure, height=max(220, 32 * len(ordered) + 60), percent=True, legend=False)
    figure.update_layout(hovermode="closest")
    top = float(ordered["weight"].max()) if len(ordered) else 1.0
    figure.update_xaxes(tickformat=".0%", showgrid=True, range=[0, max(top, 0.01) * 1.2])
    return figure


def importance_chart(frame, *, value="mean_abs_shap", label="feature", top=15):
    ordered = frame.nlargest(top, value).sort_values(value)
    figure = go.Figure(
        go.Bar(
            x=ordered[value],
            y=ordered[label].astype(str),
            orientation="h",
            marker={"cornerradius": 4, "color": BAR},
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    _layout(figure, height=max(240, 28 * len(ordered) + 60), legend=False, x_title="평균 |SHAP|")
    figure.update_layout(hovermode="closest")
    return figure


def force_chart(rows, base_value, prediction=None, unit=None):
    """기준값에서 각 기여도를 누적하는 워터폴. 설명 계산은 하지 않는다."""
    labels = ["기준값"] + [str(row["feature"]) for row in rows]
    values = [base_value] + [row["contribution"] for row in rows]
    measures = ["absolute"] + ["relative"] * len(rows)
    if prediction is not None:
        labels.append("예측값")
        values.append(prediction)
        measures.append("absolute")
    figure = go.Figure(
        go.Waterfall(
            orientation="h",
            y=labels,
            x=values,
            measure=measures,
            increasing={"marker": {"color": POSITIVE}},
            decreasing={"marker": {"color": NEGATIVE}},
            totals={"marker": {"color": NEUTRAL}},
            connector={"line": {"color": NEUTRAL, "width": 1, "dash": "dot"}},
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    _layout(figure, height=max(260, 30 * len(labels) + 60), legend=False, x_title=unit)
    figure.update_layout(hovermode="closest")
    figure.update_yaxes(autorange="reversed")
    return figure


def comparison_chart(rows, names):
    """자산별 현재 → 제안 비중을 점 두 개와 선으로 잇는다. rows는 advisor.Row 목록."""
    from dashboard.theme import CURRENT, GREEN, MUTED

    ordered = list(reversed(rows))
    labels = [names(row.asset) for row in ordered]
    figure = go.Figure()
    for row, label in zip(ordered, labels):
        figure.add_trace(
            go.Scatter(
                x=[row.current, row.proposed],
                y=[label, label],
                mode="lines",
                line={"color": "#d9d3c5", "width": 3},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for name, values, color in (
        ("현재", [row.current for row in ordered], CURRENT),
        ("제안", [row.proposed for row in ordered], GREEN),
    ):
        figure.add_trace(
            go.Scatter(
                x=values,
                y=labels,
                mode="markers",
                name=name,
                marker={"size": 11, "color": color, "line": {"color": "#fffdf8", "width": 2}},
                hovertemplate=f"%{{y}} {name} %{{x:.1%}}<extra></extra>",
            )
        )
    figure.update_layout(
        height=max(260, 30 * len(ordered) + 70),
        margin={"l": 8, "r": 16, "t": 30, "b": 8},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0, "title": None},
        hovermode="closest",
        font={"color": MUTED},
    )
    top = max([row.current for row in rows] + [row.proposed for row in rows] + [0.01])
    figure.update_xaxes(tickformat=".0%", range=[0, top * 1.15], gridcolor="#efeadf")
    figure.update_yaxes(showgrid=False)
    return figure
