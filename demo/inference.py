"""Inference pipelines matching the exact preprocessing & decoding of all 3 BERT experiments + improved BERT."""

from __future__ import annotations

import math
import re
import string
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_INFERENCE_LOCK = threading.Lock()


def _merge_subword_scores(
    tokens: List[str],
    token_scores: np.ndarray,
) -> List[Tuple[str, float]]:
    """Merge WordPiece subwords into full words and normalize scores into [0, 1]."""
    words: List[str] = []
    weights: List[float] = []
    special_tokens = {"[CLS]", "[SEP]", "[PAD]"}

    for tok, score in zip(tokens, token_scores):
        if tok in special_tokens:
            continue
        if tok.startswith("##") and words:
            words[-1] += tok[2:]
            weights[-1] += float(score)
        else:
            words.append(tok)
            weights.append(float(score))

    if not weights:
        return []

    max_w = max(weights)
    min_w = min(weights)
    if max_w > min_w:
        norm = [(w - min_w) / (max_w - min_w) for w in weights]
    else:
        norm = [0.0 for _ in weights]
    return list(zip(words, norm))


def _extract_word_attention_scores(
    tokens: List[str],
    attentions: Optional[Tuple[torch.Tensor, ...]],
) -> List[Tuple[str, float]]:
    """Aggregate last-layer [CLS]-to-token attention heads and merge WordPiece subwords into words."""
    if not attentions:
        return []
    last_layer_attn = attentions[-1][0].mean(dim=0)  # (seq_len, seq_len)
    cls_attn = last_layer_attn[0].detach().float().cpu().numpy()
    return _merge_subword_scores(tokens, cls_attn)


def _compute_input_grad_saliency(
    model: Any,
    inputs: Dict[str, torch.Tensor],
    tokens: List[str],
    pred_idx: int,
    is_improved: bool = False,
) -> List[Tuple[str, float]]:
    """Hook-free, thread-safe Gradient x Input saliency via torch.autograd.grad on inputs_embeds.

    Avoids allocating gradients for 110M model parameters and prevents hook races across Streamlit reruns.
    """
    embedding_layer = model.encoder.embeddings.word_embeddings if is_improved else model.bert.embeddings.word_embeddings
    with torch.no_grad():
        base_embeds = embedding_layer(inputs["input_ids"])

    inputs_embeds = base_embeds.detach().clone().requires_grad_(True)
    forward_kwargs = {k: v for k, v in inputs.items() if k != "input_ids"}
    forward_kwargs["inputs_embeds"] = inputs_embeds

    with torch.enable_grad():
        outputs = model(**forward_kwargs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        other_idx = 1 - pred_idx if logits.shape[-1] == 2 else pred_idx
        target_score = logits[0, pred_idx] - logits[0, other_idx] if logits.shape[-1] == 2 else logits[0, pred_idx]
        grad_embeds = torch.autograd.grad(target_score, inputs_embeds, retain_graph=False, create_graph=False)[0]

    token_imp = torch.norm(grad_embeds[0] * inputs_embeds[0].detach(), dim=-1).detach().float().cpu().numpy()
    return _merge_subword_scores(tokens, token_imp)


def _compute_word_occlusion_attribution(
    text: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    base_prob_pos: float,
    max_length: int = 128,
    max_words: int = 48,
) -> List[Tuple[str, float]]:
    """Compute exact signed leave-one-word-out contribution delta_i = P_orig(Pos) - P_mask_i(Pos).

    Positive delta (> 0): word pushes model TOWARD Positive.
    Negative delta (< 0): word pushes model TOWARD Negative.
    Runs in a single batched no_grad forward pass (~15-30ms on RTX 4050).
    """
    words = re.findall(r"\S+", text)
    if not words:
        return []
    words = words[:max_words]
    mask_tok = tokenizer.mask_token or "[MASK]"
    masked_texts = [
        " ".join(words[:i] + [mask_tok] + words[i + 1 :])
        for i in range(len(words))
    ]

    encoded = tokenizer(
        masked_texts,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        probs_pos = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()

    return [(w, float(base_prob_pos - p_masked)) for w, p_masked in zip(words, probs_pos)]


def predict_sst2(
    text: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_length: int = 128,
    compute_saliency: bool = False,
    compute_occlusion: bool = True,
) -> Dict[str, Any]:
    """Run SST-2 sentiment classification + signed Word Occlusion, optional Saliency & [CLS] attention."""
    t0 = time.perf_counter()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    inputs = {k: v.to(device) for k, v in encoded.items()}
    with _INFERENCE_LOCK:
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        logits = outputs.logits[0].detach().float().cpu().numpy()
        probs = torch.softmax(outputs.logits[0].detach().float(), dim=-1).cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        word_attentions = _extract_word_attention_scores(tokens, outputs.attentions)
        word_occlusion = (
            _compute_word_occlusion_attribution(text, tokenizer, model, device, float(probs[1]), max_length=max_length)
            if compute_occlusion
            else []
        )
        word_saliency = (
            _compute_input_grad_saliency(model, inputs, tokens, pred_idx, is_improved=False)
            if compute_saliency
            else []
        )

    label = "Positive" if pred_idx == 1 else "Negative"
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    return {
        "label": label,
        "label_idx": pred_idx,
        "prob_negative": float(probs[0]),
        "prob_positive": float(probs[1]),
        "confidence": float(probs[pred_idx]),
        "logits": [float(logits[0]), float(logits[1])],
        "entropy": entropy,
        "num_tokens": len(input_ids),
        "word_attentions": word_attentions,
        "word_saliency": word_saliency,
        "word_occlusion": word_occlusion,
        "latency_ms": latency_ms,
    }


def predict_sst2_improved(
    text: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_length: int = 128,
    compute_saliency: bool = False,
    compute_occlusion: bool = True,
) -> Dict[str, Any]:
    """Run improved SST-2 model inference returning probabilities, signed Word Occlusion, and learned layer weights."""
    t0 = time.perf_counter()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    inputs = {k: v.to(device) for k, v in encoded.items()}
    with _INFERENCE_LOCK:
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        logits = outputs.logits[0].detach().float().cpu().numpy()
        probs = torch.softmax(outputs.logits[0].detach().float(), dim=-1).cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        word_attentions = _extract_word_attention_scores(tokens, outputs.attentions)
        word_occlusion = (
            _compute_word_occlusion_attribution(text, tokenizer, model, device, float(probs[1]), max_length=max_length)
            if compute_occlusion
            else []
        )
        word_saliency = (
            _compute_input_grad_saliency(model, inputs, tokens, pred_idx, is_improved=True)
            if compute_saliency
            else []
        )
        layer_weights = model.get_normalized_layer_weights()

    label = "Positive" if pred_idx == 1 else "Negative"
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    return {
        "label": label,
        "label_idx": pred_idx,
        "prob_negative": float(probs[0]),
        "prob_positive": float(probs[1]),
        "confidence": float(probs[pred_idx]),
        "logits": [float(logits[0]), float(logits[1])],
        "entropy": entropy,
        "num_tokens": len(input_ids),
        "layer_weights": layer_weights,
        "word_attentions": word_attentions,
        "word_saliency": word_saliency,
        "word_occlusion": word_occlusion,
        "latency_ms": latency_ms,
    }


def _normalize_span_key(text: str) -> str:
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_articles.split())


@torch.no_grad()
def predict_squad(
    question: str,
    context: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_length: int = 384,
    doc_stride: int = 128,
    max_answer_length: int = 30,
    n_best_size: int = 20,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run extractive QA with sliding-window decoding matching BERT_SQuAD_v1.1_Colab.ipynb."""
    t0 = time.perf_counter()
    tokenized = tokenizer(
        question.lstrip(),
        context,
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )

    offsets_batch = tokenized.pop("offset_mapping").tolist()
    tokenized.pop("overflow_to_sample_mapping", None)
    num_windows = tokenized["input_ids"].size(0)

    model_inputs = {k: v.to(device) for k, v in tokenized.items()}
    with _INFERENCE_LOCK:
        outputs = model(**model_inputs)
    start_logits_batch = outputs.start_logits.detach().float().cpu().numpy()
    end_logits_batch = outputs.end_logits.detach().float().cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    candidates: List[Dict[str, Any]] = []
    for win_idx in range(num_windows):
        seq_ids = tokenized.sequence_ids(win_idx)
        offsets = offsets_batch[win_idx]
        s_logits = start_logits_batch[win_idx]
        e_logits = end_logits_batch[win_idx]

        top_starts = np.argsort(s_logits)[-n_best_size:][::-1]
        top_ends = np.argsort(e_logits)[-n_best_size:][::-1]

        for si in top_starts:
            if seq_ids[si] != 1:
                continue
            for ei in top_ends:
                if seq_ids[ei] != 1:
                    continue
                if ei < si or (ei - si + 1) > max_answer_length:
                    continue
                start_char, end_char = offsets[si][0], offsets[ei][1]
                if end_char <= start_char:
                    continue
                text_span = context[start_char:end_char].strip()
                if not text_span:
                    continue
                score = float(s_logits[si] + e_logits[ei])
                candidates.append(
                    {
                        "text": text_span,
                        "score": score,
                        "start_char": int(start_char),
                        "end_char": int(end_char),
                        "window_idx": win_idx,
                    }
                )

    candidates.sort(key=lambda item: item["score"], reverse=True)

    # Deduplicate overlapping normalized spans while preserving best score
    deduped: List[Dict[str, Any]] = []
    seen_keys = set()
    for cand in candidates:
        key = _normalize_span_key(cand["text"]) or cand["text"]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(cand)
        if len(deduped) >= top_k:
            break

    if deduped:
        raw_scores = np.array([c["score"] for c in deduped], dtype=np.float64)
        exp_s = np.exp(raw_scores - np.max(raw_scores))
        probs = exp_s / np.sum(exp_s)
        for cand, prob in zip(deduped, probs):
            cand["probability"] = float(prob)
        best = deduped[0]
    else:
        best = {"text": "", "score": 0.0, "start_char": 0, "end_char": 0, "probability": 0.0, "window_idx": 0}

    return {
        "best_answer": best,
        "candidates": deduped,
        "num_windows": num_windows,
        "latency_ms": latency_ms,
    }


@torch.no_grad()
def predict_swag(
    sent1: str,
    sent2: str,
    endings: List[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_length: int = 128,
) -> Dict[str, Any]:
    """Run SWAG 4-choice commonsense inference matching BERT_SWAG_Colab.ipynb."""
    if len(endings) != 4:
        raise ValueError("SWAG requires exactly 4 candidate endings.")

    t0 = time.perf_counter()
    num_choices = len(endings)
    first_sentences = [sent1.strip()] * num_choices
    second_sentences = [f"{sent2.strip()} {end.strip()}".strip() for end in endings]

    encoded = tokenizer(
        first_sentences,
        second_sentences,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    # Reshape to (batch_size=1, num_choices=4, seq_len)
    model_inputs = {k: v.unsqueeze(0).to(device) for k, v in encoded.items()}
    with _INFERENCE_LOCK:
        outputs = model(**model_inputs)
    logits = outputs.logits[0].detach().float().cpu().numpy()
    probs = torch.softmax(outputs.logits[0].detach().float(), dim=-1).cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    best_idx = int(np.argmax(probs))
    choices = [
        {
            "index": idx,
            "letter": chr(ord("A") + idx),
            "ending": endings[idx],
            "full_continuation": second_sentences[idx],
            "logit": float(logits[idx]),
            "probability": float(probs[idx]),
        }
        for idx in range(num_choices)
    ]

    return {
        "best_idx": best_idx,
        "best_letter": chr(ord("A") + best_idx),
        "best_ending": endings[best_idx],
        "confidence": float(probs[best_idx]),
        "choices": choices,
        "latency_ms": latency_ms,
    }
