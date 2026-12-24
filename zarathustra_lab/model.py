from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .utils import ensure_dir


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if attention_mask is not None:
            causal = torch.ones((t, t), dtype=torch.bool, device=x.device).tril()
            key_valid = attention_mask[:, None, None, :].to(dtype=torch.bool)
            attn_mask = key_valid & causal[None, None, :, :]
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=attn_mask is None,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.drop(F.gelu(self.fc1(x)))
        out = self.drop(self.fc2(hidden))
        return hidden, out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.drop_attn = nn.Dropout(cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop_mlp = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        attn_out = self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.drop_attn(attn_out)
        mlp_hidden, mlp_out = self.mlp(self.ln2(x))
        x = x + self.drop_mlp(mlp_out)
        parts = {
            "attn_out": attn_out,
            "mlp_hidden": mlp_hidden,
            "mlp_out": mlp_out,
        }
        return x, parts


class TinyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = int(vocab_size)
        self._mlp_mode_value = "hidden"
        self.tok_emb = nn.Embedding(self.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, self.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_activations: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        b, t = idx.shape
        if t > self.cfg.context_length:
            idx = idx[:, -self.cfg.context_length :]
            t = idx.shape[1]
        pos = torch.arange(0, t, device=idx.device, dtype=torch.long)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)

        acts: Dict[str, Any] = {}
        if return_activations:
            acts["residual"] = [x]
            acts["attention"] = []
            acts["mlp"] = []

        for block in self.blocks:
            x, parts = block(
                x,
                return_activations=return_activations,
                attention_mask=attention_mask,
            )
            if return_activations:
                acts["residual"].append(x)
                acts["attention"].append(parts["attn_out"])
                acts["mlp"].append(
                    parts["mlp_hidden"] if self._mlp_mode == "hidden" else parts["mlp_out"]
                )

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
                label_smoothing=float(getattr(self.cfg, "label_smoothing", 0.0)),
            )

        if return_activations:
            acts["logits"] = [logits]
            return logits, acts, loss
        return logits, loss

    @property
    def _mlp_mode(self) -> str:
        return getattr(self, "_mlp_mode_value", "hidden")

    @_mlp_mode.setter
    def _mlp_mode(self, value: str) -> None:
        self._mlp_mode_value = value

    def set_mlp_mode(self, mode: str) -> None:
        self._mlp_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(cfg: ModelConfig, vocab_size: int) -> TinyGPT:
    return TinyGPT(cfg, vocab_size)


def save_model(
    path: str | Path,
    model: TinyGPT,
    step: int,
    val_loss: Optional[float],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        "vocab_size": model.vocab_size,
        "step": int(step),
        "val_loss": None if val_loss is None else float(val_loss),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> Tuple[TinyGPT, Dict[str, Any]]:
    path = Path(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = TinyGPT(cfg, int(payload["vocab_size"]))
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model, payload
