"""Shared improved BERT architecture, LLRD optimizer builder, and calibration utilities.

Designed for SST-2 sentiment classification as a focused, scientifically grounded
improvement over standard BERT-base fine-tuning (Devlin et al., 2019):
  1. Weighted Last-4-Layer Pooling + [CLS]/Mean Concatenation (WL4P)
  2. Multi-Sample Dropout (MSD)
  3. Layer-wise Learning Rate Decay (LLRD)
  4. Label Smoothing Cross-Entropy + Calibration Evaluation (NLL, ECE, Brier)

Used identically by both the Google Colab training notebook and the local Streamlit demo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoConfig, AutoModel


@dataclass
class ImprovedBertConfig:
    """Configuration for BertImprovedForSequenceClassification."""

    base_model_name: str = "google-bert/bert-base-uncased"
    num_labels: int = 2
    num_pooling_layers: int = 4
    use_weighted_layer_pooling: bool = True
    use_mean_cls_concat: bool = True
    dropout_rates: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)
    label_smoothing: float = 0.05
    llrd_decay: float = 0.90
    head_lr_multiplier: float = 5.0
    label_names: Tuple[str, ...] = ("negative", "positive")

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["dropout_rates"] = list(self.dropout_rates)
        data["label_names"] = list(self.label_names)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ImprovedBertConfig":
        normalized = dict(data)
        if "dropout_rates" in normalized:
            normalized["dropout_rates"] = tuple(float(x) for x in normalized["dropout_rates"])
        if "label_names" in normalized:
            normalized["label_names"] = tuple(str(x) for x in normalized["label_names"])
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in normalized.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class ImprovedBertOutput:
    """Structured forward output compatible with training and demo inference."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    layer_weights: Optional[torch.Tensor] = None
    attentions: Optional[Tuple[torch.Tensor, ...]] = None


class BertImprovedForSequenceClassification(nn.Module):
    """BERT-base with Weighted Last-K-Layer Pooling, [CLS]+Mean Concat, and Multi-Sample Dropout."""

    def __init__(
        self,
        config: ImprovedBertConfig,
        bert_config: Optional[AutoConfig] = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.improved_config = config

        if bert_config is not None:
            bert_config.output_hidden_states = True
            bert_config._attn_implementation = "eager"
            self.encoder = AutoModel.from_config(bert_config)
        elif pretrained:
            loaded_cfg = AutoConfig.from_pretrained(config.base_model_name)
            loaded_cfg.output_hidden_states = True
            loaded_cfg._attn_implementation = "eager"
            self.encoder = AutoModel.from_pretrained(config.base_model_name, config=loaded_cfg)
        else:
            loaded_cfg = AutoConfig.from_pretrained(config.base_model_name)
            loaded_cfg.output_hidden_states = True
            loaded_cfg._attn_implementation = "eager"
            self.encoder = AutoModel.from_config(loaded_cfg)

        hidden_size = int(self.encoder.config.hidden_size)
        num_layers = int(self.encoder.config.num_hidden_layers)
        if config.num_pooling_layers < 1 or config.num_pooling_layers > num_layers:
            raise ValueError(
                f"num_pooling_layers ({config.num_pooling_layers}) must be in [1, {num_layers}]"
            )

        if config.use_weighted_layer_pooling:
            self.layer_weights = nn.Parameter(torch.zeros(config.num_pooling_layers))
        else:
            self.register_parameter("layer_weights", None)

        pooled_dim = hidden_size * 2 if config.use_mean_cls_concat else hidden_size
        self.layer_norm = nn.LayerNorm(pooled_dim) if config.use_mean_cls_concat else nn.Identity()
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in config.dropout_rates])
        self.classifier = nn.Linear(pooled_dim, config.num_labels)

        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def get_normalized_layer_weights(self) -> Optional[List[float]]:
        """Return softmax-normalized weights for the pooled Transformer layers (lowest -> highest)."""
        if self.layer_weights is None:
            return None
        with torch.no_grad():
            weights = torch.softmax(self.layer_weights.detach().float(), dim=0)
            return [float(w) for w in weights.cpu().tolist()]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        apply_label_smoothing: Optional[bool] = None,
    ) -> ImprovedBertOutput:
        encoder_kwargs: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "output_attentions": output_attentions,
            "return_dict": True,
        }
        if inputs_embeds is not None:
            encoder_kwargs["inputs_embeds"] = inputs_embeds
        else:
            encoder_kwargs["input_ids"] = input_ids
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)

        norm_weights: Optional[torch.Tensor] = None
        if self.improved_config.use_weighted_layer_pooling and self.layer_weights is not None:
            k = self.improved_config.num_pooling_layers
            selected_layers = outputs.hidden_states[-k:]  # tuple of K tensors: (B, L, H)
            norm_weights = torch.softmax(self.layer_weights, dim=0)
            stacked = torch.stack(selected_layers, dim=0)  # (K, B, L, H)
            weighted_hidden = torch.sum(norm_weights.view(k, 1, 1, 1) * stacked, dim=0)
        else:
            weighted_hidden = outputs.last_hidden_state

        cls_vec = weighted_hidden[:, 0, :]
        if self.improved_config.use_mean_cls_concat:
            if attention_mask is None:
                mean_vec = weighted_hidden.mean(dim=1)
            else:
                mask = attention_mask.unsqueeze(-1).type_as(weighted_hidden)
                denom = mask.sum(dim=1).clamp(min=1e-9)
                mean_vec = (weighted_hidden * mask).sum(dim=1) / denom
            pooled = self.layer_norm(torch.cat([cls_vec, mean_vec], dim=-1))
        else:
            pooled = cls_vec

        logits_branches = [self.classifier(dropout(pooled)) for dropout in self.dropouts]
        logits = torch.stack(logits_branches, dim=0).mean(dim=0)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            use_smooth = self.training if apply_label_smoothing is None else apply_label_smoothing
            smoothing = self.improved_config.label_smoothing if use_smooth else 0.0
            loss = F.cross_entropy(logits, labels, label_smoothing=smoothing)

        return ImprovedBertOutput(
            logits=logits,
            loss=loss,
            layer_weights=norm_weights,
            attentions=outputs.attentions if output_attentions else None,
        )

    def save_pretrained(self, save_directory: str | Path) -> None:
        """Save encoder config, improved config, and safetensors weights locally."""
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(str(out_dir))
        (out_dir / "improved_config.json").write_text(
            json.dumps(self.improved_config.to_dict(), indent=2),
            encoding="utf-8",
        )
        state_dict = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state_dict, str(out_dir / "model.safetensors"))

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str | Path,
        device: Optional[torch.device | str] = None,
    ) -> "BertImprovedForSequenceClassification":
        """Load saved model completely offline from local directory."""
        model_dir = Path(load_directory)
        improved_cfg_path = model_dir / "improved_config.json"
        if not improved_cfg_path.exists():
            raise FileNotFoundError(f"Missing improved_config.json in {model_dir}")

        improved_cfg = ImprovedBertConfig.from_dict(
            json.loads(improved_cfg_path.read_text(encoding="utf-8"))
        )
        bert_cfg = AutoConfig.from_pretrained(str(model_dir))
        model = cls(config=improved_cfg, bert_config=bert_cfg, pretrained=False)

        safetensors_path = model_dir / "model.safetensors"
        bin_path = model_dir / "pytorch_model.bin"
        if safetensors_path.exists():
            state_dict = load_file(str(safetensors_path))
        elif bin_path.exists():
            state_dict = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {model_dir}")

        model.load_state_dict(state_dict, strict=True)
        if device is not None:
            model.to(device)
        return model


def build_llrd_optimizer_grouped_parameters(
    model: BertImprovedForSequenceClassification,
    top_lr: float = 2e-5,
    weight_decay: float = 0.01,
    llrd_decay: float = 0.90,
    head_lr_multiplier: float = 5.0,
) -> List[Dict[str, Any]]:
    """Build AdamW parameter groups with Layer-wise Learning Rate Decay (LLRD).

    Learning rate schedule by depth (for 12-layer BERT):
      - Task head (classifier, layer_norm, layer_weights): top_lr * head_lr_multiplier
      - Transformer layer l (l = 12 down to 1):            top_lr * (llrd_decay ** (12 - l))
      - Embeddings:                                        top_lr * (llrd_decay ** 12)
    """
    no_decay_keywords = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm", "layer_weights")
    num_layers = int(model.encoder.config.num_hidden_layers)

    grouped: Dict[Tuple[float, float], List[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        wd = 0.0 if any(kw in name for kw in no_decay_keywords) else weight_decay

        if not name.startswith("encoder."):
            lr = top_lr * head_lr_multiplier
        elif name.startswith("encoder.embeddings."):
            lr = top_lr * (llrd_decay ** num_layers)
        elif name.startswith("encoder.encoder.layer."):
            parts = name.split(".")
            layer_idx = int(parts[3])  # 0 .. num_layers-1
            lr = top_lr * (llrd_decay ** (num_layers - 1 - layer_idx))
        else:
            # e.g. encoder.pooler.*
            lr = top_lr

        key = (round(lr, 12), wd)
        grouped.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(grouped.items(), key=lambda item: (-item[0][0], item[0][1]))
    ]


def compute_calibration_metrics(
    logits: np.ndarray | Iterable[Iterable[float]],
    labels: np.ndarray | Iterable[int],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute classification metrics + probability calibration (NLL, ECE, MCE, Brier)."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    # Numerically stable softmax & log-softmax
    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(exp_logits, axis=1, keepdims=True))

    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    correct = (preds == labels_arr).astype(np.float64)

    nll = float(-np.mean(log_probs[np.arange(len(labels_arr)), labels_arr]))

    # Brier score (multiclass formulation / binary positive class MSE)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels_arr)), labels_arr] = 1.0
    brier_multiclass = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    brier_binary = float(np.mean((probs[:, 1] - labels_arr) ** 2)) if probs.shape[1] == 2 else brier_multiclass

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs: List[Optional[float]] = []
    bin_confs: List[Optional[float]] = []
    bin_counts: List[int] = []
    ece = 0.0
    mce = 0.0
    n_total = len(labels_arr)

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        bin_counts.append(count)
        if count > 0:
            acc_bin = float(np.mean(correct[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            gap = abs(acc_bin - conf_bin)
            ece += (count / n_total) * gap
            mce = max(mce, gap)
            bin_accs.append(acc_bin)
            bin_confs.append(conf_bin)
        else:
            bin_accs.append(None)
            bin_confs.append(None)

    wrong_mask = preds != labels_arr
    correct_mask = preds == labels_arr

    return {
        "n_examples": int(n_total),
        "accuracy": float(accuracy_score(labels_arr, preds)),
        "precision": float(precision_score(labels_arr, preds, zero_division=0)),
        "recall": float(recall_score(labels_arr, preds, zero_division=0)),
        "f1": float(f1_score(labels_arr, preds, zero_division=0)),
        "macro_f1": float(f1_score(labels_arr, preds, average="macro", zero_division=0)),
        "nll": nll,
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier_binary,
        "brier_multiclass": brier_multiclass,
        "mean_confidence": float(np.mean(confidences)),
        "mean_confidence_correct": float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0,
        "mean_confidence_wrong": float(np.mean(confidences[wrong_mask])) if np.any(wrong_mask) else 0.0,
        "n_errors": int(np.sum(wrong_mask)),
        "reliability_bins": {
            "n_bins": n_bins,
            "edges": [float(x) for x in bin_edges],
            "accuracies": bin_accs,
            "confidences": bin_confs,
            "counts": bin_counts,
        },
    }
