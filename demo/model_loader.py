"""Cached model & artifact loaders for the local BERT Streamlit Demo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st
import torch
from transformers import (
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from demo.config import MODEL_PATHS, RESULTS_PATHS, SST2_ROOT
from src.improved_bert import BertImprovedForSequenceClassification


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_label() -> str:
    if torch.cuda.is_available():
        return f"CUDA — {torch.cuda.get_device_name(0)}"
    return "CPU"


def model_available(key: str) -> bool:
    model_dir = MODEL_PATHS[key]
    if key == "sst2_improved":
        return (model_dir / "improved_config.json").exists() and (
            (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()
        )
    return (model_dir / "config.json").exists() and (
        (model_dir / "model.safetensors").exists() or (model_dir / "pytorch_model.bin").exists()
    )


def _prepare_eval_model(model: Any, device: torch.device) -> Any:
    """Move model to device, set eval mode, and freeze all weights for thread-safe low-VRAM inference."""
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@st.cache_resource(show_spinner="Đang nạp mô hình BERT-base (SST-2)...")
def load_sst2_model() -> Tuple[Any, Any, torch.device]:
    device = get_device()
    model_dir = str(MODEL_PATHS["sst2"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        attn_implementation="eager",
    )
    model = _prepare_eval_model(model, device)
    return tokenizer, model, device


@st.cache_resource(show_spinner="Đang nạp mô hình BERT-base (SQuAD v1.1)...")
def load_squad_model() -> Tuple[Any, Any, torch.device]:
    device = get_device()
    model_dir = str(MODEL_PATHS["squad"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir)
    model = _prepare_eval_model(model, device)
    return tokenizer, model, device


@st.cache_resource(show_spinner="Đang nạp mô hình BERT-base (SWAG)...")
def load_swag_model() -> Tuple[Any, Any, torch.device]:
    device = get_device()
    model_dir = str(MODEL_PATHS["swag"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMultipleChoice.from_pretrained(model_dir)
    model = _prepare_eval_model(model, device)
    return tokenizer, model, device


@st.cache_resource(show_spinner="Đang nạp mô hình BERT cải tiến (SST-2 Improved)...")
def load_improved_sst2_model() -> Tuple[Any, BertImprovedForSequenceClassification, torch.device]:
    device = get_device()
    model_dir = MODEL_PATHS["sst2_improved"]
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = BertImprovedForSequenceClassification.from_pretrained(model_dir, device=device)
    model = _prepare_eval_model(model, device)
    return tokenizer, model, device


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_all_saved_metrics() -> Dict[str, Any]:
    """Read saved experiment metrics from the three baseline folders + optional improved folder."""
    return {
        "sst2_final": _read_json_safe(RESULTS_PATHS["sst2"] / "final_validation_metrics.json"),
        "sst2_seeds": _read_json_safe(RESULTS_PATHS["sst2"] / "seed_summary.json"),
        "sst2_meta": _read_json_safe(MODEL_PATHS["sst2"] / "experiment_metadata.json"),
        "sst2_history": _read_json_safe(SST2_ROOT / "selected_run" / "history.json"),
        "squad_dev": _read_json_safe(RESULTS_PATHS["squad"] / "squad_v1_1_dev_metrics.json"),
        "squad_cfg": _read_json_safe(RESULTS_PATHS["squad"] / "training_config.json"),
        "swag_dev": _read_json_safe(RESULTS_PATHS["swag"] / "swag_dev_metrics.json"),
        "swag_cfg": _read_json_safe(RESULTS_PATHS["swag"] / "training_config.json"),
        "improved_final": _read_json_safe(RESULTS_PATHS["sst2_improved"] / "final_validation_metrics.json"),
        "improved_seeds": _read_json_safe(RESULTS_PATHS["sst2_improved"] / "seed_summary.json"),
        "improved_baseline_cal": _read_json_safe(RESULTS_PATHS["sst2_improved"] / "baseline_calibration_metrics.json"),
        "improved_history": _read_json_safe(RESULTS_PATHS["sst2_improved"] / "selected_history.json"),
        "improved_meta": _read_json_safe(MODEL_PATHS["sst2_improved"] / "experiment_metadata.json"),
    }
