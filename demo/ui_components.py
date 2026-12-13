"""Reusable UI rendering components for the BERT Streamlit Demo."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #dbeafe;
        }
        .badge-pos {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            background-color: #dcfce7;
            color: #166534;
            font-weight: 700;
            font-size: 1.05rem;
            border: 1px solid #86efac;
        }
        .badge-neg {
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            background-color: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 1.05rem;
            border: 1px solid #fca5a5;
        }
        .context-box {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            line-height: 1.75;
            font-size: 1.02rem;
            color: #0f172a;
        }
        .answer-highlight {
            background-color: #fef08a;
            color: #713f12;
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
            font-weight: 700;
            border-bottom: 2px solid #eab308;
        }
        .attn-box {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            line-height: 2.1;
            font-size: 1.02rem;
        }
        .attn-token {
            display: inline-block;
            padding: 0.08rem 0.36rem;
            margin: 0.12rem 0.14rem;
            border-radius: 5px;
            color: #0f172a;
            font-weight: 500;
        }
        .swag-winner {
            background-color: #ecfdf5;
            border: 2px solid #10b981;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            color: #064e3b;
        }
        .verdict-win {
            background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
            border: 2px solid #10b981;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            color: #064e3b;
            margin-bottom: 1rem;
        }
        .verdict-cal {
            background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
            border: 2px solid #3b82f6;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            color: #1e3a8a;
            margin-bottom: 1rem;
        }
        .verdict-neutral {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            padding: 0.85rem 1.2rem;
            color: #1e293b;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sentiment_badge(label: str, confidence: float) -> None:
    css_cls = "badge-pos" if label == "Positive" else "badge-neg"
    icon = "😊" if label == "Positive" else "😞"
    vi_label = "Tích cực (Positive)" if label == "Positive" else "Tiêu cực (Negative)"
    st.markdown(
        f'<span class="{css_cls}">{icon} {vi_label} — {confidence * 100:.2f}%</span>',
        unsafe_allow_html=True,
    )


def render_attention_heatmap(word_scores: List[Tuple[str, float]], is_positive: bool = True) -> None:
    if not word_scores:
        st.info("Không có dữ liệu giải thích để hiển thị.")
        return
    rgb = "34, 197, 94" if is_positive else "239, 68, 68"
    spans = []
    for word, weight in word_scores:
        alpha = 0.08 + 0.62 * max(0.0, min(1.0, weight))
        safe_word = html.escape(word)
        spans.append(
            f'<span class="attn-token" title="Trọng số chuẩn hóa: {weight:.2f}" '
            f'style="background-color: rgba({rgb}, {alpha:.2f});">{safe_word}</span>'
        )
    st.markdown(f'<div class="attn-box">{"".join(spans)}</div>', unsafe_allow_html=True)


def render_signed_word_heatmap(
    word_deltas: List[Tuple[str, float]],
    shared_scale: Optional[float] = None,
) -> None:
    """Render a 2-color signed heatmap: Green (+) pushes Positive, Red (-) pushes Negative."""
    if not word_deltas:
        st.info("Không có dữ liệu đóng góp từng từ để hiển thị.")
        return

    max_abs = shared_scale if (shared_scale and shared_scale > 1e-6) else max(abs(d) for _, d in word_deltas)
    max_abs = max(max_abs, 0.05)

    spans = []
    for word, delta in word_deltas:
        strength = min(1.0, abs(delta) / max_abs)
        alpha = 0.06 + 0.72 * strength
        rgb = "34, 197, 94" if delta >= 0 else "239, 68, 68"
        border_col = "rgba(22, 163, 74, 0.45)" if delta >= 0 else "rgba(220, 38, 38, 0.45)"
        pct = delta * 100.0
        direction = "kéo về Positive" if delta >= 0 else "kéo về Negative"
        safe_word = html.escape(word)
        tag_html = (
            f' <span style="font-size:0.74rem; opacity:0.85; font-weight:700;">({pct:+.0f}%)</span>'
            if abs(pct) >= 12.0
            else ""
        )
        spans.append(
            f'<span class="attn-token" title="{safe_word}: {pct:+.1f}% ({direction})" '
            f'style="background-color: rgba({rgb}, {alpha:.2f}); border: 1px solid {border_col};">'
            f'{safe_word}{tag_html}</span>'
        )

    legend = (
        '<div style="font-size:0.82rem; color:#475569; margin-bottom:0.4rem;">'
        '<span style="background:rgba(34,197,94,0.45); padding:1px 6px; border-radius:4px; color:#0f172a;">Xanh (+)</span> '
        'kéo về <b>Positive</b> &nbsp;|&nbsp; '
        '<span style="background:rgba(239,68,68,0.45); padding:1px 6px; border-radius:4px; color:#0f172a;">Đỏ (−)</span> '
        'kéo về <b>Negative</b> (số trong ngoặc = mức thay đổi P(Pos) khi che từ đó)'
        '</div>'
    )
    st.markdown(f'{legend}<div class="attn-box">{"".join(spans)}</div>', unsafe_allow_html=True)


def build_word_tug_of_war_chart(
    base_occ: List[Tuple[str, float]],
    imp_occ: List[Tuple[str, float]],
) -> go.Figure:
    """Side-by-side diverging bar chart showing signed word contributions on the exact same scale."""
    n = min(len(base_occ), len(imp_occ))
    words = [f"{i+1}. {base_occ[i][0]}" for i in range(n)]
    base_vals = [base_occ[i][1] * 100.0 for i in range(n)]
    imp_vals = [imp_occ[i][1] * 100.0 for i in range(n)]

    max_abs = max([abs(v) for v in base_vals + imp_vals] + [20.0])
    x_lim = min(105.0, max_abs * 1.25)

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=(
            "1️⃣ BERT-base Gốc: Chiều kéo từng từ (%)",
            "2️⃣ BERT Cải tiến: Chiều kéo từng từ (%)",
        ),
    )

    fig.add_trace(
        go.Bar(
            y=words,
            x=base_vals,
            orientation="h",
            marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in base_vals],
            text=[f"{v:+.1f}%" for v in base_vals],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=words,
            x=imp_vals,
            orientation="h",
            marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in imp_vals],
            text=[f"{v:+.1f}%" for v in imp_vals],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.add_vline(x=0, line_color="#0f172a", line_width=1.5, row=1, col=1)
    fig.add_vline(x=0, line_color="#0f172a", line_width=1.5, row=1, col=2)
    fig.update_xaxes(range=[-x_lim, x_lim], title_text="← Kéo Negative (%) | Kéo Positive (%) →", row=1, col=1)
    fig.update_xaxes(range=[-x_lim, x_lim], title_text="← Kéo Negative (%) | Kéo Positive (%) →", row=1, col=2)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        title="Biểu đồ 'Kéo co cảm xúc' (Word Occlusion có dấu — Cùng thang đo để so sánh trực tiếp)",
        height=max(360, 28 * n + 110),
        margin=dict(l=20, r=20, t=72, b=45),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_highlighted_context(context: str, start_char: int, end_char: int) -> None:
    if end_char <= start_char or end_char > len(context):
        st.markdown(f'<div class="context-box">{html.escape(context)}</div>', unsafe_allow_html=True)
        return
    prefix = html.escape(context[:start_char])
    span = html.escape(context[start_char:end_char])
    suffix = html.escape(context[end_char:])
    st.markdown(
        f'<div class="context-box">{prefix}<span class="answer-highlight">{span}</span>{suffix}</div>',
        unsafe_allow_html=True,
    )


def build_probability_bar_chart(
    labels: List[str],
    probs: List[float],
    colors: List[str],
    title: str,
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                x=[p * 100 for p in probs],
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{p * 100:.2f}%" for p in probs],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Xác suất (%)", range=[0, 112]),
        yaxis=dict(autorange="reversed"),
        height=max(210, 58 * len(labels) + 70),
        margin=dict(l=15, r=35, t=42, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_verdict_banner(title: str, detail: str, style: str = "neutral") -> None:
    css_cls = {
        "win": "verdict-win",
        "cal": "verdict-cal",
        "neutral": "verdict-neutral",
    }.get(style, "verdict-neutral")
    st.markdown(
        f"""
        <div class="{css_cls}">
            <div style="font-size:1.1rem; font-weight:700;">{html.escape(title)}</div>
            <div style="margin-top:0.3rem; font-size:0.95rem;">{html.escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_head_to_head_prob_chart(base_res: Dict[str, Any], imp_res: Dict[str, Any]) -> go.Figure:
    """Grouped bar chart directly contrasting Positive/Negative probabilities of Baseline vs Improved."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="BERT-base Gốc",
            x=["Positive (Tích cực)", "Negative (Tiêu cực)"],
            y=[base_res["prob_positive"] * 100, base_res["prob_negative"] * 100],
            marker_color="#ef4444",
            text=[f"{base_res['prob_positive']*100:.2f}%", f"{base_res['prob_negative']*100:.2f}%"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="BERT Cải tiến",
            x=["Positive (Tích cực)", "Negative (Tiêu cực)"],
            y=[imp_res["prob_positive"] * 100, imp_res["prob_negative"] * 100],
            marker_color="#2563eb",
            text=[f"{imp_res['prob_positive']*100:.2f}%", f"{imp_res['prob_negative']*100:.2f}%"],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#64748b",
        annotation_text="Ngưỡng quyết định 50%",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="group",
        title="So sánh trực tiếp xác suất dự đoán (%)",
        yaxis=dict(title="Xác suất (%)", range=[0, 114]),
        height=320,
        margin=dict(l=20, r=20, t=48, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_batch_arena_chart(rows: List[Dict[str, Any]]) -> go.Figure:
    """Compare probability assigned to the TRUE gold label across multiple challenge sentences."""
    short_labels = [f"Câu #{i+1} ({r['gold_label'][:3]})" for i, r in enumerate(rows)]
    base_gold_probs = [r["base_gold_prob"] * 100 for r in rows]
    imp_gold_probs = [r["imp_gold_prob"] * 100 for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="BERT-base Gốc (P của nhãn ĐÚNG)",
            x=short_labels,
            y=base_gold_probs,
            marker_color="#ef4444",
            text=[f"{p:.1f}%" for p in base_gold_probs],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="BERT Cải tiến (P của nhãn ĐÚNG)",
            x=short_labels,
            y=imp_gold_probs,
            marker_color="#10b981",
            text=[f"{p:.1f}%" for p in imp_gold_probs],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#0f172a",
        line_width=2,
        annotation_text="Trên 50% = ĐOÁN ĐÚNG | Dưới 50% = ĐOÁN SAI",
        annotation_position="top left",
    )
    fig.update_layout(
        barmode="group",
        title="Xác suất mô hình gán cho NHÃN THẬT trên 6 câu thử thách (càng cao càng tốt)",
        yaxis=dict(title="P(Nhãn đúng) (%)", range=[0, 112]),
        height=390,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_error_reduction_chart(
    base_cal: Dict[str, Any],
    imp_cal: Dict[str, Any],
    base_std: float,
    imp_std: float,
) -> go.Figure:
    """Show percentage reduction across key calibration, loss, and stability error metrics."""
    items = [
        ("MCE (Sai số hiệu chuẩn cực đại)", base_cal["mce"], imp_cal["mce"]),
        ("ECE (Sai số hiệu chuẩn kỳ vọng)", base_cal["ece"], imp_cal["ece"]),
        ("Validation NLL Loss", base_cal["nll"], imp_cal["nll"]),
        ("Độ lệch chuẩn 5 seeds (SD)", base_std, imp_std),
        ("Brier Score", base_cal["brier_score"], imp_cal["brier_score"]),
        ("Độ tự tin TB trên câu đoán SAI", base_cal["mean_confidence_wrong"], imp_cal["mean_confidence_wrong"]),
    ]
    labels = [it[0] for it in items]
    pct_gains = [((it[1] - it[2]) / it[1]) * 100.0 if it[1] > 0 else 0.0 for it in items]
    hover_texts = [f"Gốc: {it[1]:.4f} → Cải tiến: {it[2]:.4f} (Giảm {g:.1f}%)" for it, g in zip(items, pct_gains)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=pct_gains,
                y=labels,
                orientation="h",
                marker_color=["#059669" if g > 0 else "#dc2626" for g in pct_gains],
                text=[f"-{g:.1f}%" if g > 0 else f"+{-g:.1f}%" for g in pct_gains],
                textposition="outside",
                hovertext=hover_texts,
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        title="Mức GIẢM sai số của BERT Cải tiến so với BERT Gốc (% giảm càng lớn càng tốt)",
        xaxis=dict(title="Tỷ lệ giảm sai số (%)", range=[0, max(pct_gains) + 15]),
        yaxis=dict(autorange="reversed"),
        height=340,
        margin=dict(l=20, r=45, t=48, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_wrong_confidence_histogram(pred_df: pd.DataFrame) -> go.Figure:
    """Overlaid histogram of confidence on WRONG predictions to visualize overconfidence reduction."""
    base_wrong = pred_df.loc[~pred_df["baseline_correct"], "baseline_confidence"] * 100
    imp_wrong = pred_df.loc[~pred_df["improved_correct"], "improved_confidence"] * 100

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=base_wrong,
            name=f"BERT Gốc đoán SAI (TB: {base_wrong.mean():.1f}%)",
            xbins=dict(start=50, end=100, size=5),
            marker_color="rgba(239, 68, 68, 0.58)",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=imp_wrong,
            name=f"BERT Cải tiến đoán SAI (TB: {imp_wrong.mean():.1f}%)",
            xbins=dict(start=50, end=100, size=5),
            marker_color="rgba(37, 99, 235, 0.58)",
        )
    )
    fig.update_layout(
        barmode="overlay",
        title="Phân bố độ tự tin trên các câu ĐOÁN SAI (BERT gốc chất đống ở vùng 95–100%!)",
        xaxis=dict(title="Độ tự tin khi đoán sai (%)", range=[50, 101]),
        yaxis=dict(title="Số câu đoán sai"),
        height=350,
        margin=dict(l=20, r=20, t=48, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_epoch_loss_comparison_chart(
    base_history: Optional[List[Dict[str, Any]]],
    imp_history: Optional[List[Dict[str, Any]]],
) -> go.Figure:
    """Compare epoch-by-epoch Validation NLL Loss (same seed 100) showing Epoch-3 spike fixed."""
    fig = go.Figure()
    if base_history:
        fig.add_trace(
            go.Scatter(
                x=[h["epoch"] for h in base_history],
                y=[h["validation_loss"] for h in base_history],
                mode="lines+markers+text",
                name="BERT-base Gốc (Seed 100 — vọt tăng ở Epoch 3)",
                line=dict(color="#dc2626", width=3, dash="dash"),
                marker=dict(size=9, symbol="square"),
                text=[f"{h['validation_loss']:.4f}" for h in base_history],
                textposition="top center",
            )
        )
    if imp_history:
        fig.add_trace(
            go.Scatter(
                x=[h["epoch"] for h in imp_history],
                y=[h["validation_loss"] for h in imp_history],
                mode="lines+markers+text",
                name="BERT Cải tiến (Seed 100 — ổn định thấp hơn hẳn)",
                line=dict(color="#2563eb", width=3),
                marker=dict(size=9, symbol="circle"),
                text=[f"{h['validation_loss']:.4f}" for h in imp_history],
                textposition="bottom center",
            )
        )
    fig.update_layout(
        title="Validation NLL Loss theo Epoch (Cùng Seed 100 — Khắc phục vọt loss Epoch 3)",
        xaxis=dict(title="Epoch", tickvals=[1, 2, 3]),
        yaxis=dict(title="Standard Cross-Entropy Loss (NLL ↓)"),
        height=350,
        margin=dict(l=20, r=20, t=48, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_interactive_reliability_diagram(base_cal: Dict[str, Any], imp_cal: Dict[str, Any]) -> go.Figure:
    """Interactive Plotly Reliability Diagram comparing calibration against the y=x diagonal."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.5, 1.0],
            y=[0.5, 1.0],
            mode="lines",
            name="Hiệu chuẩn lý tưởng (y = x)",
            line=dict(color="#64748b", dash="dot", width=2),
        )
    )

    for cal, name, color, sym in [
        (base_cal, f"BERT Gốc (ECE={base_cal['ece']:.4f})", "#dc2626", "square"),
        (imp_cal, f"BERT Cải tiến (ECE={imp_cal['ece']:.4f})", "#2563eb", "circle"),
    ]:
        bins = cal["reliability_bins"]
        xs, ys, hovers = [], [], []
        for c, a, cnt in zip(bins["confidences"], bins["accuracies"], bins["counts"]):
            if c is not None and a is not None and cnt > 0:
                xs.append(c)
                ys.append(a)
                hovers.append(f"Tự tin TB: {c*100:.1f}%<br>Đúng thực tế: {a*100:.1f}%<br>Số mẫu: {cnt}")
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2.5),
                marker=dict(size=9, symbol=sym),
                hovertext=hovers,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title="Reliability Diagram (Càng bám sát đường chéo y = x càng hiệu chuẩn tốt)",
        xaxis=dict(title="Độ tự tin trung bình (Confidence)", range=[0.48, 1.02]),
        yaxis=dict(title="Độ chính xác thực tế (Accuracy)", range=[0.48, 1.02]),
        height=370,
        margin=dict(l=20, r=20, t=48, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_ablation_chart(ablation_df: pd.DataFrame) -> go.Figure:
    """Two-panel Plotly chart visualizing Ablation A0 -> A1 -> A2 -> A3 across Accuracy, Val NLL, and ECE."""
    short_names = [
        "A0: Gốc",
        "A1: +WL4P+MSD",
        "A2: +LLRD",
        "A3: +LabelSmooth",
    ][: len(ablation_df)]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("(a) Validation Accuracy (%) ↑", "(b) Validation NLL & ECE ↓"),
        horizontal_spacing=0.14,
    )

    acc_colors = ["#94a3b8", "#10b981", "#f59e0b", "#2563eb"][: len(ablation_df)]
    fig.add_trace(
        go.Bar(
            x=short_names,
            y=ablation_df["val_accuracy_pct"],
            marker_color=acc_colors,
            text=[f"{v:.2f}%" for v in ablation_df["val_accuracy_pct"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Val NLL ↓",
            x=short_names,
            y=ablation_df["val_nll"],
            marker_color="#ef4444",
            text=[f"{v:.4f}" for v in ablation_df["val_nll"]],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="ECE ↓",
            x=short_names,
            y=ablation_df["val_ece"],
            marker_color="#2563eb",
            text=[f"{v:.4f}" for v in ablation_df["val_ece"]],
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(range=[91.8, 94.1], title_text="Accuracy (%)", row=1, col=1)
    fig.update_yaxes(range=[0, 0.35], title_text="Giá trị sai số (thấp hơn = tốt hơn)", row=1, col=2)
    fig.update_layout(
        barmode="group",
        height=370,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_exam_part_score_chart(parts: List[Dict[str, Any]]) -> go.Figure:
    """Bar chart summarizing BERT's score per exam Part (1 to 5)."""
    labels = [f"Part {p['part_id']}<br>({p['model_tag']})" for p in parts]
    corrects = [p["correct"] for p in parts]
    totals = [p["total"] for p in parts]
    pcts = [(c / t * 100.0) if t else 0.0 for c, t in zip(corrects, totals)]
    colors = ["#10b981" if p >= 75 else ("#f59e0b" if p >= 50 else "#ef4444") for p in pcts]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=pcts,
                marker_color=colors,
                text=[f"{c}/{t} ({p:.0f}%)" for c, t, p in zip(corrects, totals, pcts)],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Tỷ lệ trả lời đúng theo từng Part của đề thi tiếng Anh",
        yaxis=dict(title="Tỷ lệ đúng (%)", range=[0, 118]),
        height=320,
        margin=dict(l=20, r=20, t=48, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_swag_exam_options(
    choices: List[Dict[str, Any]],
    gold_idx: int,
    pred_idx: int,
) -> None:
    """Render all 4 SWAG options with full text, probability bar, percentage, and gold/pred tags."""
    rows_html = []
    for idx, ch in enumerate(choices):
        pct = ch["probability"] * 100.0
        letter = html.escape(ch["letter"])
        ending_text = html.escape(ch["ending"])

        is_gold = idx == gold_idx
        is_pred = idx == pred_idx

        if is_gold and is_pred:
            bg = "#ecfdf5"
            border = "#10b981"
            bar_color = "#10b981"
            tag = '<span style="background:#10b981; color:#fff; padding:1px 7px; border-radius:999px; font-size:0.76rem; font-weight:700; margin-left:6px;">✅ Đáp án đúng · BERT chọn</span>'
        elif is_gold:
            bg = "#eff6ff"
            border = "#3b82f6"
            bar_color = "#3b82f6"
            tag = '<span style="background:#3b82f6; color:#fff; padding:1px 7px; border-radius:999px; font-size:0.76rem; font-weight:700; margin-left:6px;">🔑 Đáp án chuẩn</span>'
        elif is_pred:
            bg = "#fef2f2"
            border = "#ef4444"
            bar_color = "#ef4444"
            tag = '<span style="background:#ef4444; color:#fff; padding:1px 7px; border-radius:999px; font-size:0.76rem; font-weight:700; margin-left:6px;">❌ BERT chọn sai</span>'
        else:
            bg = "#f8fafc"
            border = "#e2e8f0"
            bar_color = "#94a3b8"
            tag = ""

        rows_html.append(
            f"""
            <div style="background:{bg}; border:1px solid {border}; border-radius:8px; padding:0.5rem 0.75rem; margin-bottom:0.42rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.75rem;">
                    <div style="color:#0f172a; font-size:0.94rem;">
                        <strong>{letter}.</strong> {ending_text}{tag}
                    </div>
                    <div style="font-weight:700; color:#0f172a; white-space:nowrap; font-size:0.92rem;">
                        {pct:.1f}%
                    </div>
                </div>
                <div style="background:#e2e8f0; border-radius:999px; height:6px; margin-top:0.35rem; overflow:hidden;">
                    <div style="background:{bar_color}; width:{min(100.0, max(0.0, pct)):.2f}%; height:100%; border-radius:999px;"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)

