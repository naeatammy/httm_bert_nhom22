"""Local Streamlit Web Demo for BERT-base Reproduction (SST-2, SQuAD v1.1, SWAG) & Improvement."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demo.config import (
    COMPARISON_PRESETS,
    IMPROVED_SST2_ROOT,
    PAPER_BENCHMARKS,
    RESULTS_PATHS,
    SQUAD_PRESETS,
    SST2_PRESETS,
    SWAG_PRESETS,
)
from demo.english_exam import (
    ENGLISH_EXAM_PARTS,
    get_exam_total_questions,
    solve_english_exam,
)
from demo.inference import (
    predict_squad,
    predict_sst2,
    predict_sst2_improved,
    predict_swag,
)
from demo.model_loader import (
    get_device_label,
    load_all_saved_metrics,
    load_improved_sst2_model,
    load_squad_model,
    load_sst2_model,
    load_swag_model,
    model_available,
)
from demo.ui_components import (
    build_ablation_chart,
    build_batch_arena_chart,
    build_epoch_loss_comparison_chart,
    build_error_reduction_chart,
    build_exam_part_score_chart,
    build_head_to_head_prob_chart,
    build_interactive_reliability_diagram,
    build_probability_bar_chart,
    build_word_tug_of_war_chart,
    build_wrong_confidence_histogram,
    inject_custom_css,
    render_attention_heatmap,
    render_highlighted_context,
    render_page_banner,
    render_sentiment_badge,
    render_signed_word_heatmap,
    render_swag_exam_options,
    render_verdict_banner,
)


st.set_page_config(
    page_title="BERT Demo — Các hệ thống thông minh",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


def render_sidebar() -> str:
    st.sidebar.title("🤖 BERT Demo")
    st.sidebar.caption("Đồ án cuối kỳ — Các hệ thống thông minh")

    page = st.sidebar.radio(
        "Chọn chức năng demo",
        options=[
            "📊 Tổng quan & Kết quả",
            "💬 1. Phân loại cảm xúc (SST-2)",
            "❓ 2. Hỏi đáp trích xuất (SQuAD v1.1)",
            "🧠 3. Suy luận chọn đáp án (SWAG)",
            "🚀 4. Cải tiến BERT vs Bài báo gốc",
            "🎓 5. Giải Đề Thi Tiếng Anh (SQuAD + SWAG)",
        ],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Trạng thái hệ thống")
    st.sidebar.info(f"**Thiết bị suy luận:** {get_device_label()}")

    status_items = [
        ("SST-2 (Gốc)", "sst2"),
        ("SQuAD v1.1 (Gốc)", "squad"),
        ("SWAG (Gốc)", "swag"),
        ("SST-2 (Cải tiến)", "sst2_improved"),
    ]
    for label, key in status_items:
        ok = model_available(key)
        icon = "✅" if ok else "⏳"
        state = "Sẵn sàng" if ok else "Chờ từ Colab"
        st.sidebar.markdown(f"{icon} **{label}**: `{state}`")

    st.sidebar.divider()
    st.sidebar.caption(
        "Mô hình nền: `google-bert/bert-base-uncased` (12 tầng Transformer, 110M tham số)."
    )
    return page


def render_overview_page() -> None:
    render_page_banner(
        "Tái lập & Cải tiến BERT-base (Devlin et al., 2019)",
        "Hệ thống demo trực quan 3 mô hình đã huấn luyện (SST-2, SQuAD v1.1, SWAG) và đề xuất cải tiến fine-tuning.",
    )

    metrics = load_all_saved_metrics()
    sst2_seeds = metrics.get("sst2_seeds") or {}
    sst2_final = metrics.get("sst2_final") or {}
    squad_dev = metrics.get("squad_dev") or {}
    swag_dev = metrics.get("swag_dev") or {}

    sst2_mean = sst2_seeds.get("mean_accuracy", 0.9296) * 100
    sst2_std = sst2_seeds.get("std_accuracy", 0.0033) * 100
    sst2_best = sst2_final.get("accuracy", 0.9346) * 100
    squad_em = squad_dev.get("exact_match", 80.68)
    squad_f1 = squad_dev.get("f1", 88.37)
    swag_acc = swag_dev.get("our_dev_accuracy_percent", 80.95)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "SST-2 (5-seed Mean)",
        f"{sst2_mean:.2f}% ± {sst2_std:.2f}%",
        f"{sst2_mean - PAPER_BENCHMARKS['sst2_dev_acc']:+.2f} pp vs gốc (92.9%)",
    )
    col2.metric(
        "SST-2 (Model Export)",
        f"{sst2_best:.2f}%",
        "Seed 100 — Epoch 3",
    )
    col3.metric(
        "SQuAD v1.1 (Dev EM / F1)",
        f"{squad_em:.2f} / {squad_f1:.2f}",
        f"{squad_f1 - PAPER_BENCHMARKS['squad_dev_f1']:+.2f} F1 vs gốc (88.5)",
    )
    col4.metric(
        "SWAG (Dev Accuracy)",
        f"{swag_acc:.2f}%",
        f"{swag_acc - PAPER_BENCHMARKS['swag_dev_acc']:+.2f} pp vs gốc (81.6%)",
    )

    st.subheader("Bảng đối chiếu 3 thí nghiệm tái lập với bài báo gốc BERT-base")
    summary_df = pd.DataFrame(
        [
            {
                "Tác vụ": "GLUE / SST-2 (Phân loại cảm xúc)",
                "Kiến trúc đầu ra": "BertForSequenceClassification",
                "Metric (Dev)": "Accuracy (%)",
                "Bài báo gốc (BERT-base)": f"{PAPER_BENCHMARKS['sst2_dev_acc']:.1f}%",
                "Nhóm tái lập": f"{sst2_mean:.2f} ± {sst2_std:.2f}% (best {sst2_best:.2f}%)",
                "Chênh lệch": f"{sst2_mean - PAPER_BENCHMARKS['sst2_dev_acc']:+.2f} pp",
            },
            {
                "Tác vụ": "SQuAD v1.1 (Hỏi đáp trích xuất)",
                "Kiến trúc đầu ra": "BertForQuestionAnswering",
                "Metric (Dev)": "Exact Match / F1",
                "Bài báo gốc (BERT-base)": f"{PAPER_BENCHMARKS['squad_dev_em']:.1f} / {PAPER_BENCHMARKS['squad_dev_f1']:.1f}",
                "Nhóm tái lập": f"{squad_em:.2f} / {squad_f1:.2f}",
                "Chênh lệch": f"{squad_em - PAPER_BENCHMARKS['squad_dev_em']:+.2f} / {squad_f1 - PAPER_BENCHMARKS['squad_dev_f1']:+.2f} pp",
            },
            {
                "Tác vụ": "SWAG (Suy luận chọn 1 trong 4)",
                "Kiến trúc đầu ra": "BertForMultipleChoice",
                "Metric (Dev)": "Accuracy (%)",
                "Bài báo gốc (BERT-base)": f"{PAPER_BENCHMARKS['swag_dev_acc']:.1f}%",
                "Nhóm tái lập": f"{swag_acc:.2f}%",
                "Chênh lệch": f"{swag_acc - PAPER_BENCHMARKS['swag_dev_acc']:+.2f} pp",
            },
        ]
    )
    st.dataframe(summary_df, hide_index=True, width="stretch")

    st.subheader("Biểu đồ kết quả thực nghiệm đã lưu")
    tab_sst2, tab_squad, tab_swag = st.tabs(["SST-2 (GLUE)", "SQuAD v1.1", "SWAG"])

    with tab_sst2:
        c1, c2 = st.columns(2)
        p_curves = RESULTS_PATHS["sst2"] / "training_curves.png"
        p_cm = RESULTS_PATHS["sst2"] / "validation_confusion_matrix.png"
        p_sweep = RESULTS_PATHS["sst2"] / "sweep_and_seed_comparison.png"
        if p_curves.exists():
            c1.image(str(p_curves), caption="SST-2: Train/Val Loss và Accuracy (Lưu ý Val Loss tăng nhẹ ở Epoch 3)", width="stretch")
        if p_cm.exists():
            c2.image(str(p_cm), caption="SST-2: Ma trận nhầm lẫn trên 872 mẫu validation", width="stretch")
        if p_sweep.exists():
            st.image(str(p_sweep), caption="SST-2: Learning-rate sweep và biến thiên qua 5 seeds", width="stretch")

    with tab_squad:
        p_loss = RESULTS_PATHS["squad"] / "training_loss.png"
        if p_loss.exists():
            st.image(str(p_loss), caption="SQuAD v1.1: Training loss qua 8.298 optimizer steps (3 epochs)", width="stretch")

    with tab_swag:
        p_swag = RESULTS_PATHS["swag"] / "swag_training_curves.png"
        if p_swag.exists():
            st.image(str(p_swag), caption="SWAG: Đường cong huấn luyện và đánh giá validation", width="stretch")


def render_sst2_page() -> None:
    render_page_banner(
        "Thí nghiệm 1: Phân loại cảm xúc câu (GLUE / SST-2)",
        "Mô hình BertForSequenceClassification fine-tune từ bert-base-uncased (Dev Acc: 93.46%, F1: 93.62%).",
    )

    if not model_available("sst2"):
        st.error("Không tìm thấy trọng số model SST-2 trong `BERT_SST2_model_and_results/final_model`.")
        return

    preset_titles = [p["title"] for p in SST2_PRESETS]
    selected_title = st.selectbox("Chọn nhanh câu mẫu để trình chiếu:", preset_titles)
    selected_preset = next(p for p in SST2_PRESETS if p["title"] == selected_title)
    st.caption(f"💡 *Ghi chú mẫu:* {selected_preset['note']}")

    text_input = st.text_area(
        "Nhập câu đánh giá tiếng Anh (hoặc chỉnh sửa câu mẫu bên trên):",
        value=selected_preset["text"],
        height=100,
    )

    run_btn = st.button("🔍 Phân tích cảm xúc", type="primary")
    if run_btn or text_input.strip():
        if not text_input.strip():
            st.warning("Vui lòng nhập một câu tiếng Anh để phân loại.")
            return

        tokenizer, model, device = load_sst2_model()
        viz_mode = st.radio(
            "Chế độ giải thích từ khóa (Explainability):",
            [
                "Đóng góp có dấu từng từ — Word Occlusion (Xanh = Positive, Đỏ = Negative)",
                "Gradient × Input Saliency (Độ lớn ảnh hưởng)",
                "Raw Self-Attention từ [CLS] — Lớp 12",
            ],
            horizontal=True,
            key="sst2_viz_mode",
        )
        need_saliency = viz_mode.startswith("Gradient")
        need_occlusion = viz_mode.startswith("Đóng góp")
        res = predict_sst2(
            text_input.strip(),
            tokenizer,
            model,
            device,
            compute_saliency=need_saliency,
            compute_occlusion=need_occlusion,
        )

        st.divider()
        left, right = st.columns([1.15, 1.0])

        with left:
            st.subheader("Kết quả dự đoán")
            render_sentiment_badge(res["label"], res["confidence"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Độ tin cậy", f"{res['confidence'] * 100:.2f}%")
            m2.metric("Entropy", f"{res['entropy']:.4f}")
            m3.metric("Thời gian suy luận", f"{res['latency_ms']:.1f} ms")

            st.markdown("#### Trực quan hóa đóng góp từng từ")
            if need_occlusion:
                render_signed_word_heatmap(res["word_occlusion"])
            elif need_saliency:
                st.caption("Độ lớn nhạy cảm của từ đối với điểm dự đoán (không phân biệt chiều dương/âm).")
                render_attention_heatmap(res["word_saliency"], is_positive=(res["label"] == "Positive"))
            else:
                st.caption(
                    "Trọng số chú ý thô của Lớp 12 (lưu ý: ở tầng cuối BERT thường có hiện tượng 'Attention Sink' dồn trọng số dư vào dấu câu)."
                )
                render_attention_heatmap(res["word_attentions"], is_positive=(res["label"] == "Positive"))

        with right:
            fig = build_probability_bar_chart(
                labels=["Positive (1)", "Negative (0)"],
                probs=[res["prob_positive"], res["prob_negative"]],
                colors=["#16a34a", "#dc2626"],
                title="Phân phối xác suất dự đoán",
            )
            st.plotly_chart(fig, width="stretch")
            with st.expander("Chi tiết Logits & Token"):
                st.json(
                    {
                        "num_tokens": res["num_tokens"],
                        "logit_negative": round(res["logits"][0], 4),
                        "logit_positive": round(res["logits"][1], 4),
                        "prob_negative": round(res["prob_negative"], 6),
                        "prob_positive": round(res["prob_positive"], 6),
                    }
                )


def render_squad_page() -> None:
    render_page_banner(
        "Thí nghiệm 2: Hỏi đáp trích xuất (SQuAD v1.1)",
        "Mô hình BertForQuestionAnswering với sliding window (max_length=384, stride=128) — Dev EM 80.68% / F1 88.37%.",
    )

    if not model_available("squad"):
        st.error("Không tìm thấy trọng số model SQuAD trong `BERT_SQuAD_v1.1_model_and_results/final_model`.")
        return

    preset_titles = [p["title"] for p in SQUAD_PRESETS]
    selected_title = st.selectbox("Chọn đoạn văn mẫu:", preset_titles)
    preset = next(p for p in SQUAD_PRESETS if p["title"] == selected_title)

    selected_q = st.selectbox("Chọn nhanh câu hỏi gợi ý:", preset["questions"])

    col_ctx, col_q = st.columns([1.45, 1.0])
    with col_ctx:
        context_text = st.text_area(
            "Đoạn văn ngữ cảnh (Context — tiếng Anh):",
            value=preset["context"],
            height=220,
        )
    with col_q:
        question_text = st.text_area(
            "Câu hỏi (Question — tiếng Anh):",
            value=selected_q,
            height=115,
        )
        top_k = st.slider("Số ứng viên đáp án hiển thị (Top-K)", min_value=1, max_value=5, value=3)
        ask_btn = st.button("🎯 Trích xuất đáp án", type="primary")

    if ask_btn or (context_text.strip() and question_text.strip()):
        if not context_text.strip() or not question_text.strip():
            st.warning("Vui lòng nhập đầy đủ cả đoạn văn ngữ cảnh và câu hỏi.")
            return

        tokenizer, model, device = load_squad_model()
        res = predict_squad(question_text.strip(), context_text.strip(), tokenizer, model, device, top_k=top_k)
        best = res["best_answer"]

        st.divider()
        c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
        c1.success(f"**Đáp án trích xuất:** {best['text'] or '(Không tìm thấy span hợp lệ)'}")
        c2.metric("Điểm Logit (Start+End)", f"{best['score']:.2f}")
        c3.metric("Độ trễ / Số cửa sổ", f"{res['latency_ms']:.1f} ms / {res['num_windows']} win")

        st.markdown("#### Vị trí đáp án được tô sáng trực tiếp trong đoạn văn")
        render_highlighted_context(context_text.strip(), best["start_char"], best["end_char"])

        if res["candidates"]:
            st.markdown("#### Top ứng viên đáp án (sau giải mã sliding-window)")
            cand_df = pd.DataFrame(
                [
                    {
                        "Hạng": idx + 1,
                        "Đáp án trích xuất": c["text"],
                        "Tổng điểm (Start+End)": round(c["score"], 3),
                        "Xác suất tương đối (%)": f"{c['probability'] * 100:.1f}%",
                        "Vị trí ký tự": f"[{c['start_char']}, {c['end_char']})",
                    }
                    for idx, c in enumerate(res["candidates"])
                ]
            )
            st.dataframe(cand_df, hide_index=True, width="stretch")


def render_swag_page() -> None:
    render_page_banner(
        "Thí nghiệm 3: Suy luận chọn đáp án đúng (SWAG)",
        "Mô hình BertForMultipleChoice đánh giá 4 phần tiếp nối commonsense — Dev Accuracy 80.95% (gốc: 81.6%).",
    )

    if not model_available("swag"):
        st.error("Không tìm thấy trọng số model SWAG trong `BERT_SWAG_model_and_results/final_model`.")
        return

    preset_titles = [p["title"] for p in SWAG_PRESETS]
    selected_title = st.selectbox("Chọn tình huống mẫu:", preset_titles)
    preset = next(p for p in SWAG_PRESETS if p["title"] == selected_title)

    c_s1, c_s2 = st.columns([2.2, 1.0])
    sent1 = c_s1.text_input("Câu bối cảnh mở đầu (sent1):", value=preset["sent1"])
    sent2 = c_s2.text_input("Chủ ngữ / Phần nối đầu (sent2):", value=preset["sent2"])

    st.markdown("**4 lựa chọn phần tiếp nối (endings):**")
    e_cols = st.columns(2)
    endings = []
    for idx in range(4):
        letter = chr(ord("A") + idx)
        val = e_cols[idx % 2].text_input(
            f"Phương án {letter}:",
            value=preset["endings"][idx],
            key=f"swag_end_{selected_title}_{idx}",
        )
        endings.append(val)

    run_btn = st.button("🧠 Dự đoán phần tiếp nối hợp lý nhất", type="primary")
    if run_btn or (sent1.strip() and all(e.strip() for e in endings)):
        if not sent1.strip() or not all(e.strip() for e in endings):
            st.warning("Vui lòng nhập đầy đủ bối cảnh và cả 4 lựa chọn tiếp nối.")
            return

        tokenizer, model, device = load_swag_model()
        res = predict_swag(sent1, sent2, endings, tokenizer, model, device)

        st.divider()
        left, right = st.columns([1.1, 1.15])
        with left:
            st.subheader("Lựa chọn mô hình đề xuất")
            winner_choice = res["choices"][res["best_idx"]]
            st.markdown(
                f"""
                <div class="swag-winner">
                    <div style="font-size:1.15rem; font-weight:700;">
                        ✅ Phương án {res['best_letter']} — Xác suất {res['confidence'] * 100:.2f}%
                    </div>
                    <div style="margin-top:0.5rem;">
                        <strong>Câu hoàn chỉnh:</strong> {sent1} <em>{winner_choice['full_continuation']}</em>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Thời gian suy luận (4 cặp câu)", f"{res['latency_ms']:.1f} ms")

        with right:
            bar_labels = [f"{c['letter']}: {c['ending'][:42]}..." if len(c['ending']) > 42 else f"{c['letter']}: {c['ending']}" for c in res["choices"]]
            bar_probs = [c["probability"] for c in res["choices"]]
            bar_colors = ["#10b981" if c["index"] == res["best_idx"] else "#94a3b8" for c in res["choices"]]
            fig = build_probability_bar_chart(
                labels=bar_labels,
                probs=bar_probs,
                colors=bar_colors,
                title="Phân phối xác suất 4 phương án SWAG",
            )
            st.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner="Đang chạy đối đầu 6 câu thử thách...")
def _run_batch_arena_cached() -> list:
    flip_cases = [p for p in COMPARISON_PRESETS if p["category"] == "flip"]
    base_tok, base_mod, base_dev = load_sst2_model()
    imp_tok, imp_mod, imp_dev = load_improved_sst2_model()

    rows = []
    for idx, case in enumerate(flip_cases, start=1):
        br = predict_sst2(case["text"], base_tok, base_mod, base_dev, compute_saliency=False, compute_occlusion=False)
        ir = predict_sst2_improved(case["text"], imp_tok, imp_mod, imp_dev, compute_saliency=False, compute_occlusion=False)
        gold = case["gold_label"]
        b_gold_p = br["prob_positive"] if gold == "Positive" else br["prob_negative"]
        i_gold_p = ir["prob_positive"] if gold == "Positive" else ir["prob_negative"]
        rows.append(
            {
                "STT": idx,
                "Câu kiểm thử": case["text"],
                "gold_label": gold,
                "base_label": br["label"],
                "base_conf": br["confidence"],
                "base_ok": br["label"] == gold,
                "base_gold_prob": b_gold_p,
                "imp_label": ir["label"],
                "imp_conf": ir["confidence"],
                "imp_ok": ir["label"] == gold,
                "imp_gold_prob": i_gold_p,
            }
        )
    return rows


def render_improvement_page() -> None:
    render_page_banner(
        "Cải tiến Fine-tuning BERT: WL4P + MSD + LLRD + Label Smoothing",
        "Giải quyết trực tiếp hạn chế của lớp đầu ra [CLS] đơn tầng trong bài báo gốc và hiện tượng overconfidence Epoch 3 phát hiện trong báo cáo.",
    )

    with st.expander("📐 Cơ sở khoa học & 4 thành phần cải tiến (tóm tắt cho báo cáo IMRaD)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
                **Vấn đề phát hiện từ bài báo gốc & thực nghiệm nhóm:**
                1. **Đầu ra đơn tầng (`[CLS]` Layer 12)**: Bài báo gốc (Mục 5.3) chứng minh 4 tầng cuối giàu thông tin hơn chỉ lớp 12, nhưng fine-tuning chuẩn chỉ dùng `[CLS]` lớp 12 với LR đồng nhất.
                2. **Overconfidence ở Epoch 3 (Báo cáo nhóm, Mục 3.3 & 4.6)**: Trên SST-2 seed 100, *train loss* giảm `0.253 → 0.074` và *val accuracy* tăng `92.32% → 93.46%`, nhưng **validation loss tăng từ `0.218 → 0.256`** do các dự đoán sai quá tự tin.
                """
            )
        with c2:
            st.markdown(
                """
                **4 thành phần cải tiến tích hợp:**
                1. **Weighted Last-4-Layer Pooling (WL4P)**: Tổ hợp có trọng số học được $\\alpha_9.. \\alpha_{12}$ trên 4 tầng cuối + ghép `[CLS]` và Masked Mean-Pooling (`LayerNorm`).
                2. **Multi-Sample Dropout (MSD)**: 5 nhánh dropout ($p=0.1..0.5$) dùng chung 1 lớp Linear → giảm phương sai seed, **0 tham số thêm**.
                3. **Layer-wise Learning Rate Decay (LLRD, $\\xi=0.90$)**: Bảo toàn tri thức tầng thấp, cập nhật nhanh ở tầng cao & head ($5\\times\\eta_{\\text{top}}$).
                4. **Label Smoothing ($\\epsilon=0.05$)**: Kiềm chế overconfidence, giảm **Validation NLL**, **ECE** và **Brier Score**.
                """
            )

    has_improved = model_available("sst2_improved")
    metrics = load_all_saved_metrics()

    if not has_improved:
        st.warning(
            "⏳ **Chưa tìm thấy mô hình cải tiến tại `BERT_SST2_improved_model_and_results/final_model/`.**\n\n"
            "Để kích hoạt chế độ so sánh trực tiếp **BERT gốc vs BERT cải tiến**:\n"
            "1. Mở và chạy notebook `notebook/BERT_SST2_Improved_Colab.ipynb` trên Google Colab (T4 GPU).\n"
            "2. Tải file `BERT_SST2_improved_model_and_results.zip` từ Google Drive.\n"
            "3. Giải nén vào thư mục gốc dự án thành `BERT_SST2_improved_model_and_results/` rồi tải lại trang này!"
        )
        st.info(
            f"Đường dẫn dự kiến: `{IMPROVED_SST2_ROOT}` (chứa `final_model/` và `results/`)."
        )

        # Vẫn cho phép kiểm tra trực tiếp hiện tượng confidence/logits của model gốc ngay tại đây
        st.subheader("🔎 Minh họa hiện tượng độ tự tin (Logits/Confidence) trên BERT-base gốc")
        sample_text = st.text_input(
            "Thử nhập một câu khó / mơ hồ / mỉa mai để quan sát độ tự tin của BERT gốc:",
            value="It tries very hard to be clever, but never quite earns its emotional payoff.",
        )
        if sample_text.strip() and model_available("sst2"):
            tok, mod, dev = load_sst2_model()
            base_res = predict_sst2(sample_text.strip(), tok, mod, dev)
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("BERT gốc dự đoán", base_res["label"])
            col_b.metric("Độ tự tin (Softmax Max)", f"{base_res['confidence'] * 100:.2f}%")
            col_c.metric("Biên độ Logit |z1 - z0|", f"{abs(base_res['logits'][1] - base_res['logits'][0]):.2f}")
            st.caption(
                "Nhận xét: Cross-entropy chuẩn thường đẩy biên độ logit rất lớn (xác suất sát 99.x%), khiến chỉ vài câu khó đoán sai cũng làm Validation Loss tăng vọt ở Epoch 3."
            )
        return

    # --- CHẾ ĐỘ SO SÁNH SONG SONG TRỰC QUAN KHI ĐÃ CÓ MODEL CẢI TIẾN ---
    st.success("✅ Đã nạp thành công mô hình **BERT Cải tiến**! Chọn 4 góc nhìn so sánh trực quan bên dưới.")

    imp_seeds = metrics.get("improved_seeds") or {}
    imp_final = metrics.get("improved_final") or {}
    base_cal = metrics.get("improved_baseline_cal") or {}
    sst2_seeds = metrics.get("sst2_seeds") or {}
    base_history = metrics.get("sst2_history")
    imp_history = metrics.get("improved_history")

    # Dải KPI tóm tắt nhanh ở đầu trang
    if imp_final and base_cal:
        m1, m2, m3, m4 = st.columns(4)
        base_nll = base_cal["nll"]
        imp_nll = imp_final["nll"]
        m1.metric(
            "Validation NLL ↓",
            f"{imp_nll:.4f}",
            f"{(imp_nll - base_nll) / base_nll * 100:+.1f}% vs gốc ({base_nll:.4f})",
            delta_color="inverse",
        )
        base_ece = base_cal["ece"]
        imp_ece = imp_final["ece"]
        m2.metric(
            "ECE Hiệu chuẩn ↓",
            f"{imp_ece:.4f}",
            f"{(imp_ece - base_ece) / base_ece * 100:+.1f}% vs gốc ({base_ece:.4f})",
            delta_color="inverse",
        )
        base_mce = base_cal["mce"]
        imp_mce = imp_final["mce"]
        m3.metric(
            "MCE Cực đại ↓",
            f"{imp_mce:.4f}",
            f"{(imp_mce - base_mce) / base_mce * 100:+.1f}% vs gốc ({base_mce:.4f})",
            delta_color="inverse",
        )
        base_sd = sst2_seeds.get("std_accuracy", 0.003304) * 100
        imp_sd = imp_seeds.get("std_accuracy", 0.002615) * 100
        m4.metric(
            "Độ ổn định 5 seeds (SD ↓)",
            f"±{imp_sd:.2f}%",
            f"{(imp_sd - base_sd) / base_sd * 100:+.1f}% vs gốc (±{base_sd:.2f}%)",
            delta_color="inverse",
        )

    sub_single, sub_batch, sub_cal, sub_ablation = st.tabs(
        [
            "⚔️ Đối đầu Trực tiếp (Từng câu)",
            "🧪 Đấu trường 6 Câu Khó (Batch Live)",
            "📊 Dashboard Hiệu chuẩn & Epoch 3",
            "🔬 Ablation (A0→A3) & Sửa lỗi",
        ]
    )

    # ===== SUB-TAB 1: ĐỐI ĐẦU TRỰC TIẾP TỪNG CÂU =====
    with sub_single:
        preset_titles = [p["title"] for p in COMPARISON_PRESETS] + ["✍️ Nhập câu tự do..."]
        selected_title = st.selectbox("Chọn nhanh kịch bản đối đầu (đã kiểm chứng live):", preset_titles, index=0)

        matched_preset = next((p for p in COMPARISON_PRESETS if p["title"] == selected_title), None)
        if matched_preset is not None:
            st.info(
                f"**Nhãn thật (Ground Truth):** `{matched_preset['gold_label']}` — {matched_preset['note']}"
            )
            default_sentence = matched_preset["text"]
            gold_label = matched_preset["gold_label"]
        else:
            default_sentence = "The acting is genuinely brilliant, though the story is dull and forgettable."
            gold_label = None

        test_sentence = st.text_area("Câu tiếng Anh kiểm thử:", value=default_sentence, height=85)
        viz_choice = st.radio(
            "Chế độ giải thích nguyên nhân khác biệt:",
            [
                "Đóng góp có dấu từng từ — Word Occlusion (Khuyên dùng: Xanh = Positive, Đỏ = Negative)",
                "Gradient × Input Saliency (Độ lớn không dấu)",
                "Raw Self-Attention (Lớp 12)",
            ],
            horizontal=True,
            key="cmp_viz_mode",
        )

        if test_sentence.strip():
            base_tok, base_mod, base_dev = load_sst2_model()
            imp_tok, imp_mod, imp_dev = load_improved_sst2_model()

            need_sal = viz_choice.startswith("Gradient")
            need_occ = viz_choice.startswith("Đóng góp")
            base_res = predict_sst2(
                test_sentence.strip(), base_tok, base_mod, base_dev,
                compute_saliency=need_sal, compute_occlusion=need_occ,
            )
            imp_res = predict_sst2_improved(
                test_sentence.strip(), imp_tok, imp_mod, imp_dev,
                compute_saliency=need_sal, compute_occlusion=need_occ,
            )

            # Bảng phán quyết trực quan (Verdict Banner)
            if gold_label is not None and test_sentence.strip() == default_sentence.strip():
                base_ok = base_res["label"] == gold_label
                imp_ok = imp_res["label"] == gold_label
                if (not base_ok) and imp_ok:
                    render_verdict_banner(
                        f"🏆 BERT CẢI TIẾN SỬA ĐÚNG LỖI CỦA BERT GỐC! (Nhãn thật: {gold_label})",
                        f"BERT gốc đoán SAI ({base_res['label']} — {base_res['confidence']*100:.2f}%), "
                        f"trong khi BERT cải tiến đảo chiều đúng thành {imp_res['label']} ({imp_res['confidence']*100:.2f}%).",
                        style="win",
                    )
                elif (not base_ok) and (not imp_ok) and (base_res["confidence"] - imp_res["confidence"] > 0.05):
                    drop_pp = (base_res["confidence"] - imp_res["confidence"]) * 100
                    render_verdict_banner(
                        f"🎯 GIẢM MẠNH BỆNH QUÁ TỰ TIN KHI GẶP CÂU CỰC KHÓ (-{drop_pp:.1f} điểm % tự tin sai!)",
                        f"Cả hai cùng bị đánh lừa trên câu châm biếm này (Nhãn thật: {gold_label}), "
                        f"nhưng BERT gốc tự tin mù quáng {base_res['confidence']*100:.2f}% (Entropy {base_res['entropy']:.4f}), "
                        f"còn BERT cải tiến thận trọng hơn hẳn ({imp_res['confidence']*100:.2f}%, Entropy {imp_res['entropy']:.4f}).",
                        style="cal",
                    )
                else:
                    render_verdict_banner(
                        f"🤝 So sánh trên nhãn thật: {gold_label}",
                        f"BERT gốc: {base_res['label']} ({base_res['confidence']*100:.2f}%) | "
                        f"BERT cải tiến: {imp_res['label']} ({imp_res['confidence']*100:.2f}%).",
                        style="neutral",
                    )
            else:
                if base_res["label"] != imp_res["label"]:
                    render_verdict_banner(
                        "⚡ HAI MÔ HÌNH ĐƯA RA DỰ ĐOÁN TRÁI NGƯỢC NHAU!",
                        f"BERT gốc chọn {base_res['label']} ({base_res['confidence']*100:.2f}%) "
                        f"còn BERT cải tiến chọn {imp_res['label']} ({imp_res['confidence']*100:.2f}%).",
                        style="win",
                    )
                else:
                    render_verdict_banner(
                        f"🤝 Cả hai cùng dự đoán: {imp_res['label']}",
                        f"Chênh lệch độ tự tin: BERT gốc {base_res['confidence']*100:.2f}% (Entropy {base_res['entropy']:.4f}) "
                        f"vs BERT cải tiến {imp_res['confidence']*100:.2f}% (Entropy {imp_res['entropy']:.4f}).",
                        style="cal",
                    )

            # Biểu đồ cột ghép trực tiếp + chỉ số chênh lệch
            st.plotly_chart(build_head_to_head_prob_chart(base_res, imp_res), width="stretch")

            col_l, col_r = st.columns(2)
            shared_occ_scale = None
            if need_occ and base_res["word_occlusion"] and imp_res["word_occlusion"]:
                shared_occ_scale = max(
                    max(abs(d) for _, d in base_res["word_occlusion"]),
                    max(abs(d) for _, d in imp_res["word_occlusion"]),
                )

            with col_l:
                st.markdown("#### 1️⃣ BERT-base Gốc (Fine-tune chuẩn)")
                render_sentiment_badge(base_res["label"], base_res["confidence"])
                c_a, c_b, c_c = st.columns(3)
                c_a.metric("Độ tự tin", f"{base_res['confidence']*100:.2f}%")
                c_b.metric("Entropy", f"{base_res['entropy']:.4f}")
                c_c.metric("Độ trễ", f"{base_res['latency_ms']:.1f} ms")
                st.caption("Chiều tác động từng từ trên **BERT gốc**:")
                if need_occ:
                    render_signed_word_heatmap(base_res["word_occlusion"], shared_scale=shared_occ_scale)
                elif need_sal:
                    render_attention_heatmap(base_res["word_saliency"], is_positive=(base_res["label"] == "Positive"))
                else:
                    render_attention_heatmap(base_res["word_attentions"], is_positive=(base_res["label"] == "Positive"))

            with col_r:
                st.markdown("#### 2️⃣ BERT Cải tiến (WL4P + MSD + LLRD + LS)")
                render_sentiment_badge(imp_res["label"], imp_res["confidence"])
                c_d, c_e, c_f = st.columns(3)
                c_d.metric("Độ tự tin", f"{imp_res['confidence']*100:.2f}%")
                c_e.metric("Entropy", f"{imp_res['entropy']:.4f}")
                c_f.metric("Độ trễ", f"{imp_res['latency_ms']:.1f} ms")
                st.caption("Chiều tác động từng từ trên **BERT cải tiến**:")
                if need_occ:
                    render_signed_word_heatmap(imp_res["word_occlusion"], shared_scale=shared_occ_scale)
                elif need_sal:
                    render_attention_heatmap(imp_res["word_saliency"], is_positive=(imp_res["label"] == "Positive"))
                else:
                    render_attention_heatmap(imp_res["word_attentions"], is_positive=(imp_res["label"] == "Positive"))

            if need_occ and base_res["word_occlusion"] and imp_res["word_occlusion"]:
                b_occ = base_res["word_occlusion"]
                i_occ = imp_res["word_occlusion"]
                n_cmp = min(len(b_occ), len(i_occ))
                diffs = [(b_occ[k][0], b_occ[k][1] * 100.0, i_occ[k][1] * 100.0, abs(b_occ[k][1] - i_occ[k][1]) * 100.0) for k in range(n_cmp)]
                top_diff = sorted(diffs, key=lambda x: -x[3])[:3]
                summary_parts = [
                    f"`{w}` (Gốc: **{bd:+.1f}%** → Cải tiến: **{id_:+.1f}%**)"
                    for w, bd, id_, _ in top_diff
                ]
                st.info(
                    "🔎 **Lý do 2 mô hình khác nhau (Top 3 từ có sự thay đổi lực kéo lớn nhất):** "
                    + " · ".join(summary_parts)
                )
                st.plotly_chart(build_word_tug_of_war_chart(b_occ, i_occ), width="stretch")

    # ===== SUB-TAB 2: ĐẤU TRƯỜNG 6 CÂU KHÓ CÙNG LÚC =====
    with sub_batch:
        st.markdown(
            "Chạy suy luận trực tiếp (live trên GPU/CPU) cùng lúc **6 câu châm biếm / phủ định kép / tương phản** "
            "để so sánh tỷ số và xác suất gán cho **nhãn thật** giữa 2 mô hình (kết quả được cache để không làm chậm lúc nhập câu ở tab 1)."
        )
        batch_rows = _run_batch_arena_cached()

        base_score = sum(1 for r in batch_rows if r["base_ok"])
        imp_score = sum(1 for r in batch_rows if r["imp_ok"])
        avg_base_gold = sum(r["base_gold_prob"] for r in batch_rows) / len(batch_rows) * 100
        avg_imp_gold = sum(r["imp_gold_prob"] for r in batch_rows) / len(batch_rows) * 100

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Tỷ số BERT-base Gốc", f"{base_score} / {len(batch_rows)} đúng")
        sc2.metric("Tỷ số BERT Cải tiến", f"{imp_score} / {len(batch_rows)} đúng", f"+{imp_score - base_score} câu đúng")
        sc3.metric("P(Nhãn đúng) TB — Gốc", f"{avg_base_gold:.1f}%")
        sc4.metric("P(Nhãn đúng) TB — Cải tiến", f"{avg_imp_gold:.1f}%", f"{avg_imp_gold - avg_base_gold:+.1f} pp")

        st.plotly_chart(build_batch_arena_chart(batch_rows), width="stretch")

        display_df = pd.DataFrame(
            [
                {
                    "Câu #": r["STT"],
                    "Nội dung câu": r["Câu kiểm thử"],
                    "Nhãn thật": r["gold_label"],
                    "BERT Gốc": f"{'✅' if r['base_ok'] else '❌'} {r['base_label']} ({r['base_conf']*100:.1f}%)",
                    "BERT Cải tiến": f"{'✅' if r['imp_ok'] else '❌'} {r['imp_label']} ({r['imp_conf']*100:.1f}%)",
                }
                for r in batch_rows
            ]
        )
        st.dataframe(display_df, hide_index=True, width="stretch")

    # ===== SUB-TAB 3: DASHBOARD HIỆU CHUẨN & EPOCH 3 =====
    with sub_cal:
        st.markdown(
            "Tổng hợp bằng chứng định lượng trên toàn bộ **872 mẫu SST-2 Validation** và **5 seeds**, "
            "chứng minh phần cải tiến giải quyết triệt để hiện tượng **overconfidence / tăng validation loss ở Epoch 3**."
        )
        if base_cal and imp_final:
            base_sd = sst2_seeds.get("std_accuracy", 0.003304)
            imp_sd = imp_seeds.get("std_accuracy", 0.002615)
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(
                    build_error_reduction_chart(base_cal, imp_final, base_sd, imp_sd),
                    width="stretch",
                )
            with c_right:
                st.plotly_chart(
                    build_epoch_loss_comparison_chart(base_history, imp_history),
                    width="stretch",
                )

        pred_csv = RESULTS_PATHS["sst2_improved"] / "validation_predictions_with_logits.csv"
        c_bot1, c_bot2 = st.columns(2)
        with c_bot1:
            if pred_csv.exists():
                pred_df = pd.read_csv(pred_csv)
                if {"baseline_correct", "baseline_confidence", "improved_correct", "improved_confidence"}.issubset(pred_df.columns):
                    st.plotly_chart(build_wrong_confidence_histogram(pred_df), width="stretch")
        with c_bot2:
            if base_cal and imp_final:
                st.plotly_chart(build_interactive_reliability_diagram(base_cal, imp_final), width="stretch")

    # ===== SUB-TAB 4: ABLATION STUDY & PHÂN TÍCH LỖI =====
    with sub_ablation:
        ablation_csv = RESULTS_PATHS["sst2_improved"] / "ablation_summary.csv"
        if ablation_csv.exists():
            ablation_df = pd.read_csv(ablation_csv)
            st.markdown("#### Biểu đồ Ablation Study (Cố định Seed 42 — Bật cộng dồn từng thành phần `A0 → A3`)")
            st.plotly_chart(build_ablation_chart(ablation_df), width="stretch")
            st.info(
                "**Kết luận từ Ablation:** Riêng cải tiến kiến trúc **`A1` (WL4P + Multi-Sample Dropout)** tăng trực tiếp "
                "**+0.46 điểm % Accuracy** (`93.00% → 93.46%`) và đạt Brier tốt nhất (`0.0570`). "
                "Khi bổ sung **Label Smoothing ở `A3`**, **ECE giảm gần một nửa (`0.0537 → 0.0286`)** và **Validation NLL giảm sâu nhất (`0.2331`)**."
            )
            st.dataframe(ablation_df, hide_index=True, width="stretch")

        col_lw, col_fx = st.columns([1.0, 1.35])
        with col_lw:
            meta = metrics.get("improved_meta") or {}
            lw = meta.get("best_layer_weights")
            if lw:
                st.markdown("#### Trọng số học được trên 4 tầng cuối (WL4P)")
                layer_names = [f"Layer {12 - len(lw) + 1 + i}" for i in range(len(lw))]
                fig_lw = go.Figure(
                    data=[
                        go.Bar(
                            x=layer_names,
                            y=lw,
                            marker_color=["#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8"][-len(lw):],
                            text=[f"{w:.3f}" for w in lw],
                            textposition="outside",
                        )
                    ]
                )
                fig_lw.add_hline(y=0.25, line_dash="dash", line_color="#64748b", annotation_text="Đều (0.25)")
                fig_lw.update_layout(
                    yaxis=dict(title="Trọng số Softmax α", range=[0.20, max(lw) + 0.03]),
                    height=320,
                    margin=dict(l=20, r=20, t=25, b=25),
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_lw, width="stretch")
                st.caption("Mô hình tận dụng cân bằng cả 4 tầng cuối (Lớp 9–12) thay vì chỉ dùng Lớp 12.")

        with col_fx:
            fixed_csv = RESULTS_PATHS["sst2_improved"] / "fixed_errors_examples.csv"
            if fixed_csv.exists():
                st.markdown("#### Các câu SST-2 Dev mà Baseline A0 đoán SAI nhưng Cải tiến sửa ĐÚNG")
                fixed_df = pd.read_csv(fixed_csv)
                compact_fx = pd.DataFrame(
                    {
                        "Câu SST-2 Validation": fixed_df["sentence"],
                        "Nhãn thật": fixed_df["gold_label"].map({0: "Negative", 1: "Positive"}),
                        "Baseline A0 (SAI)": fixed_df.apply(
                            lambda r: f"{'Positive' if r['baseline_pred']==1 else 'Negative'} ({r['baseline_confidence']*100:.1f}%)",
                            axis=1,
                        ),
                        "Cải tiến (ĐÚNG)": fixed_df.apply(
                            lambda r: f"{'Positive' if r['improved_pred']==1 else 'Negative'} ({r['improved_confidence']*100:.1f}%)",
                            axis=1,
                        ),
                    }
                )
                st.dataframe(compact_fx, hide_index=True, width="stretch", height=320)


def render_english_exam_page() -> None:
    render_page_banner(
        "Giải Đề Thi Tiếng Anh Tổng Hợp (Kết hợp BERT-SQuAD v1.1 + BERT-SWAG)",
        "Minh họa kiến trúc hệ thống đa mô hình (Multi-Model Pipeline): tự động định tuyến 5 Part (20 câu hỏi) tới đúng mô hình BERT chuyên biệt và chấm điểm tự động.",
    )

    if not (model_available("squad") and model_available("swag")):
        st.error("Cần đủ cả 2 mô hình `BERT-SQuAD v1.1` và `BERT-SWAG` để chạy bài thi tổng hợp.")
        return

    total_q = get_exam_total_questions()
    st.markdown(
        f"""
        **Cấu trúc đề thi ({len(ENGLISH_EXAM_PARTS)} Parts — {total_q} câu hỏi, 0.5 điểm/câu, thang điểm 10):**
        - **Part 1 (4 câu — `BERT-SQuAD v1.1`):** Đọc hiểu Khoa học & Vũ trụ (*International Space Station*)
        - **Part 2 (4 câu — `BERT-SWAG`):** Hoàn thành tình huống đời sống hàng ngày (Trắc nghiệm A/B/C/D)
        - **Part 3 (4 câu — `BERT-SQuAD v1.1`):** Đọc hiểu Địa lý & Di sản (*Vịnh Hạ Long — UNESCO*)
        - **Part 4 (4 câu — `BERT-SWAG`):** Suy luận ngữ cảnh học đường & công việc (Trắc nghiệm A/B/C/D)
        - **Part 5 (4 câu — Kết hợp `SQuAD v1.1` + `SWAG`):** 1 bài đọc sự kiện (*Apollo 11*) gồm **2 câu trích xuất thông tin (`SQuAD`)** + **2 câu suy luận diễn biến tiếp theo (`SWAG`)**
        """
    )

    col_btn1, col_btn2 = st.columns([1.4, 2.0])
    solve_clicked = col_btn1.button(
        f"🚀 Cho BERT giải toàn bộ đề thi ({total_q} câu)",
        type="primary",
    )
    show_key = col_btn2.checkbox("Hiển thị đáp án chuẩn (Answer Key) khi xem trước đề", value=False)

    if solve_clicked:
        squad_bundle = load_squad_model()
        swag_bundle = load_swag_model()
        progress_bar = st.progress(0.0, text="Đang khởi chạy pipeline SQuAD + SWAG...")

        def _on_progress(done: int, total: int, label: str) -> None:
            progress_bar.progress(done / total, text=f"Đang giải ({done}/{total}): {label}")

        exam_res = solve_english_exam(squad_bundle, swag_bundle, progress_callback=_on_progress)
        progress_bar.empty()
        st.session_state["english_exam_result"] = exam_res

    exam_res = st.session_state.get("english_exam_result")

    if exam_res is None:
        st.info("👆 Bấm nút **🚀 Cho BERT giải toàn bộ đề thi** ở trên để chạy live cả 2 mô hình và chấm điểm tự động. Bạn cũng có thể xem trước nội dung đề thi bên dưới:")
        preview_tabs = st.tabs([f"Part {p['part_id']}" for p in ENGLISH_EXAM_PARTS])
        for tab, part in zip(preview_tabs, ENGLISH_EXAM_PARTS):
            with tab:
                st.subheader(part["title"])
                st.caption(part["subtitle"])
                if part["passage"]:
                    render_highlighted_context(part["passage"], 0, 0)
                    st.write("")
                for q in part["questions"]:
                    if q["type"] == "squad":
                        st.markdown(f"**Câu {q['id']}** *(SQuAD v1.1)*: {q['question']}")
                        if show_key:
                            st.caption(f"🔑 Đáp án chuẩn: `{q['accepted_answers'][0]}`")
                    else:
                        st.markdown(f"**Câu {q['id']}** *(SWAG)*: {q['sent1']} **{q['sent2']} ___**")
                        for idx, opt in enumerate(q["endings"]):
                            letter = chr(ord("A") + idx)
                            mark = " ✅" if (show_key and idx == q["gold_idx"]) else ""
                            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;**{letter}.** {opt}{mark}")
        return

    # --- HIỂN THỊ KẾT QUẢ CHẤM ĐIỂM TỔNG HỢP ---
    st.divider()
    render_verdict_banner(
        f"🏆 KẾT QUẢ BÀI THI: {exam_res['total_correct']} / {exam_res['total_questions']} câu đúng — Điểm quy đổi: {exam_res['score_10']:.2f} / 10",
        f"BERT-SQuAD v1.1 đạt {exam_res['squad_correct']}/{exam_res['squad_total']} câu (F1 trung bình {exam_res['squad_avg_f1_pct']:.1f}%) · "
        f"BERT-SWAG đạt {exam_res['swag_correct']}/{exam_res['swag_total']} câu · "
        f"Tổng thời gian giải toàn bộ đề thi: {exam_res['total_latency_ms']:.0f} ms.",
        style="win" if exam_res["accuracy_pct"] >= 80 else "cal",
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng số câu đúng", f"{exam_res['total_correct']} / {exam_res['total_questions']}", f"{exam_res['accuracy_pct']:.1f}%")
    k2.metric("Điểm thang 10", f"{exam_res['score_10']:.2f} / 10")
    k3.metric("SQuAD v1.1 (Đọc hiểu)", f"{exam_res['squad_correct']} / {exam_res['squad_total']}", f"Avg F1: {exam_res['squad_avg_f1_pct']:.1f}%")
    k4.metric("SWAG (Suy luận)", f"{exam_res['swag_correct']} / {exam_res['swag_total']}", f"{exam_res['total_latency_ms']:.0f} ms tổng")

    st.plotly_chart(build_exam_part_score_chart(exam_res["parts"]), width="stretch")

    # Bảng tổng hợp 20 câu
    with st.expander("📋 Bảng chấm điểm tổng hợp toàn bộ 20 câu", expanded=False):
        all_rows = []
        for p in exam_res["parts"]:
            for q in p["questions"]:
                all_rows.append(
                    {
                        "Part": f"Part {p['part_id']}",
                        "Câu": q["id"],
                        "Mô hình định tuyến": q["model_used"],
                        "BERT trả lời": q["pred_display"],
                        "Đáp án chuẩn": q["gold_display"],
                        "Chi tiết": q["score_detail"],
                        "Kết quả": "✅ Đúng" if q["is_correct"] else "❌ Sai",
                    }
                )
        st.dataframe(pd.DataFrame(all_rows), hide_index=True, width="stretch")

    # Chi tiết từng Part
    st.subheader("🔍 Bài làm chi tiết của BERT theo từng Part")
    part_tabs = st.tabs([f"Part {p['part_id']} ({p['correct']}/{p['total']})" for p in exam_res["parts"]])
    for tab, part in zip(part_tabs, exam_res["parts"]):
        with tab:
            st.markdown(f"### {part['title']} — `{part['correct']}/{part['total']} đúng`")
            st.caption(part["subtitle"])
            if part["passage"]:
                render_highlighted_context(part["passage"], 0, 0)
                st.write("")

            for q in part["questions"]:
                status_icon = "✅ ĐÚNG" if q["is_correct"] else "❌ SAI"
                badge_fn = st.success if q["is_correct"] else st.error
                with st.container(border=True):
                    c_head1, c_head2 = st.columns([3.2, 1.0])
                    c_head1.markdown(f"**Câu {q['id']}** (`{q['model_used']}`): {q['prompt']}")
                    c_head2.markdown(f"**{status_icon}** · `{q['latency_ms']:.1f} ms`")

                    if q["type"] == "squad":
                        badge_fn(
                            f"**BERT trích xuất:** `{q['pred_display']}`  |  "
                            f"**Đáp án chuẩn:** `{q['gold_display']}`  |  {q['score_detail']}"
                        )
                    else:
                        render_swag_exam_options(q["choices"], q["gold_idx"], q["pred_idx"])


def main() -> None:
    page = render_sidebar()
    if page == "📊 Tổng quan & Kết quả":
        render_overview_page()
    elif page == "💬 1. Phân loại cảm xúc (SST-2)":
        render_sst2_page()
    elif page == "❓ 2. Hỏi đáp trích xuất (SQuAD v1.1)":
        render_squad_page()
    elif page == "🧠 3. Suy luận chọn đáp án (SWAG)":
        render_swag_page()
    elif page == "🚀 4. Cải tiến BERT vs Bài báo gốc":
        render_improvement_page()
    elif page == "🎓 5. Giải Đề Thi Tiếng Anh (SQuAD + SWAG)":
        render_english_exam_page()


if __name__ == "__main__":
    main()
