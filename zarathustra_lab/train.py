from __future__ import annotations

import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import Config
from .model import TinyGPT, load_model, save_model
from .utils import (
    auto_batch_plan,
    configure_device_backend,
    format_bytes,
    ensure_dir,
    now_iso,
    set_seed,
    write_json,
)


def _ids_tensor(ids: Sequence[int] | np.ndarray) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        return ids.to(dtype=torch.long)
    return torch.as_tensor(np.asarray(ids, dtype=np.int64), dtype=torch.long)


def get_batch(
    ids: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
    loss_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = ids.numel()
    max_start = n - context_length - 1
    if max_start <= 0:
        raise ValueError("Sequenz ist kuerzer als context_length + 1.")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([ids[s : s + context_length] for s in starts])
    y = torch.stack([ids[s + 1 : s + 1 + context_length] for s in starts])
    if loss_mask is not None:
        mask_y = torch.stack(
            [loss_mask[s + 1 : s + 1 + context_length] for s in starts]
        )
        y = y.masked_fill(mask_y <= 0, -100)
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_loss(
    model: TinyGPT,
    ids: torch.Tensor,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
    loss_mask: Optional[torch.Tensor] = None,
) -> float:
    model.eval()
    losses: List[float] = []
    for _ in range(eval_batches):
        x, y = get_batch(ids, batch_size, context_length, device, generator, loss_mask)
        _, loss = model(x, targets=y)
        if loss is not None:
            losses.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def _prepare_examples(examples: Sequence[Any], context_length: int) -> List[Tuple[List[int], List[int]]]:
    prepared: List[Tuple[List[int], List[int]]] = []
    max_len = int(context_length) + 1
    for item in examples:
        if isinstance(item, dict):
            ids = item.get("ids", [])
            mask = item.get("mask", [])
        else:
            ids, mask = item[0], item[1]
        ids = [int(x) for x in ids]
        mask = [int(x) for x in mask]
        if not ids or len(ids) != len(mask):
            continue
        if len(ids) > max_len:
            answer_start = next((i for i in range(1, len(mask)) if mask[i] > 0), None)
            if answer_start is None:
                continue
            answer_len = len(ids) - answer_start
            if answer_len > max_len - 1:
                continue
            keep_prompt = max_len - 1 - answer_len
            if keep_prompt > 0:
                prompt_tail = ids[max(1, answer_start - keep_prompt) : answer_start]
                ids = [ids[0]] + prompt_tail + ids[answer_start:]
                mask = [0] + [0] * len(prompt_tail) + mask[answer_start:]
            else:
                ids = ids[answer_start:]
                mask = mask[answer_start:]
            if len(ids) > max_len:
                ids = ids[-max_len:]
                mask = mask[-max_len:]
        if len(ids) >= 2 and any(m > 0 for m in mask[1:]):
            prepared.append((ids, mask))
    return prepared


def _collate_prepared_examples(
    batch: Sequence[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    x = torch.full((len(batch), max_len - 1), int(pad_id), dtype=torch.long)
    y = torch.full((len(batch), max_len - 1), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.bool)
    for row, (ids, mask) in enumerate(batch):
        length = len(ids)
        x[row, : length - 1] = torch.as_tensor(ids[:-1], dtype=torch.long)
        targets = torch.as_tensor(ids[1:], dtype=torch.long)
        target_mask = torch.as_tensor(mask[1:], dtype=torch.bool)
        y[row, : length - 1] = torch.where(
            target_mask,
            targets,
            torch.full_like(targets, -100),
        )
        attention_mask[row, : length - 1] = True
    return x.to(device), y.to(device), attention_mask.to(device)


class FlatWindowSampler:
    def __init__(
        self,
        ids: torch.Tensor,
        batch_size: int,
        context_length: int,
        device: torch.device,
        generator: Optional[torch.Generator] = None,
        loss_mask: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
    ) -> None:
        self.ids = ids
        self.batch_size = int(batch_size)
        self.context_length = int(context_length)
        self.device = device
        self.generator = generator
        self.loss_mask = loss_mask
        self.max_start = int(ids.numel()) - self.context_length - 1
        if self.max_start <= 0:
            raise ValueError("Sequenz ist kuerzer als context_length + 1.")
        self.stride = max(1, int(stride or self.context_length))
        self.order: List[int] = []
        self.pos = 0
        self.epoch = 0
        self._refill()

    def _refill(self) -> None:
        starts = list(range(0, self.max_start + 1, self.stride))
        if not starts or starts[-1] != self.max_start:
            starts.append(self.max_start)
        if self.generator is not None:
            perm = torch.randperm(len(starts), generator=self.generator).tolist()
            starts = [starts[i] for i in perm]
        else:
            random.shuffle(starts)
        self.order = starts
        self.pos = 0
        self.epoch += 1

    def set_batch_size(self, batch_size: int) -> None:
        self.batch_size = max(1, int(batch_size))

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor, None]:
        starts: List[int] = []
        while len(starts) < self.batch_size:
            if self.pos >= len(self.order):
                self._refill()
            take = min(self.batch_size - len(starts), len(self.order) - self.pos)
            starts.extend(self.order[self.pos : self.pos + take])
            self.pos += take
        if self.ids.device.type == "cuda":
            idx = torch.as_tensor(starts, dtype=torch.long, device=self.ids.device)
            offsets = torch.arange(self.context_length, device=self.ids.device)
            base = idx[:, None] + offsets[None, :]
            x = self.ids[base]
            y = self.ids[base + 1]
            if self.loss_mask is not None:
                mask_y = self.loss_mask[base + 1]
                y = y.masked_fill(mask_y <= 0, -100)
            return x, y, None
        x = torch.stack([self.ids[s : s + self.context_length] for s in starts])
        y = torch.stack(
            [self.ids[s + 1 : s + 1 + self.context_length] for s in starts]
        )
        if self.loss_mask is not None:
            mask_y = torch.stack(
                [self.loss_mask[s + 1 : s + 1 + self.context_length] for s in starts]
            )
            y = y.masked_fill(mask_y <= 0, -100)
        return x.to(self.device), y.to(self.device), None

    def state_dict(self) -> Dict[str, Any]:
        return {"order": list(self.order), "pos": int(self.pos), "epoch": int(self.epoch)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("order"):
            self.order = [int(x) for x in state["order"]]
            self.pos = int(state.get("pos", 0))
            self.epoch = int(state.get("epoch", 1))


class ExampleBatchSampler:
    def __init__(
        self,
        examples: Sequence[Any],
        batch_size: int,
        context_length: int,
        device: torch.device,
        pad_id: int = 0,
        generator: Optional[torch.Generator] = None,
        curriculum: bool = False,
    ) -> None:
        self.examples = _prepare_examples(examples, context_length)
        if not self.examples:
            raise ValueError("Keine QA-Beispiele passen in den Kontext.")
        self.device_examples = [
            (
                torch.as_tensor(ids, dtype=torch.long, device=device),
                torch.as_tensor(mask, dtype=torch.bool, device=device),
            )
            for ids, mask in self.examples
        ]
        self.batch_size = int(batch_size)
        self.pad_id = int(pad_id)
        self.device = device
        self.generator = generator
        self.curriculum = bool(curriculum)
        self.order: List[int] = []
        self.pos = 0
        self.epoch = 0
        self._refill()

    def _refill(self) -> None:
        indices = list(range(len(self.examples)))
        if self.curriculum and self.epoch == 0:
            indices.sort(key=lambda i: len(self.examples[i][0]))
        elif self.generator is not None:
            perm = torch.randperm(len(indices), generator=self.generator).tolist()
            indices = [indices[i] for i in perm]
        else:
            random.shuffle(indices)
        self.order = indices
        self.pos = 0
        self.epoch += 1

    def set_batch_size(self, batch_size: int) -> None:
        self.batch_size = max(1, int(batch_size))

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        selected: List[int] = []
        while len(selected) < self.batch_size:
            if self.pos >= len(self.order):
                self._refill()
            take = min(self.batch_size - len(selected), len(self.order) - self.pos)
            selected.extend(self.order[self.pos : self.pos + take])
            self.pos += take
        batch = [self.device_examples[i] for i in selected]
        max_len = max(int(ids.numel()) for ids, _ in batch)
        x = torch.full((len(batch), max_len - 1), self.pad_id, dtype=torch.long, device=self.device)
        y = torch.full((len(batch), max_len - 1), -100, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(batch), max_len - 1), dtype=torch.bool, device=self.device)
        for row, (ids, mask_t) in enumerate(batch):
            length = int(ids.numel())
            x[row, : length - 1] = ids[:-1]
            targets = ids[1:]
            target_mask = mask_t[1:]
            y[row, : length - 1] = torch.where(
                target_mask, targets, torch.full_like(targets, -100)
            )
            attn[row, : length - 1] = True
        return x, y, attn

    def state_dict(self) -> Dict[str, Any]:
        return {"order": list(self.order), "pos": int(self.pos), "epoch": int(self.epoch)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("order"):
            self.order = [int(x) for x in state["order"]]
            self.pos = int(state.get("pos", 0))
            self.epoch = int(state.get("epoch", 1))


@torch.no_grad()
def evaluate_examples_loss(
    model: TinyGPT,
    examples: Sequence[Any],
    batch_size: int,
    context_length: int,
    device: torch.device,
    pad_id: int = 0,
) -> float:
    prepared = _prepare_examples(examples, context_length)
    if not prepared:
        return float("nan")
    model.eval()
    losses: List[float] = []
    step = max(1, int(batch_size))
    for start in range(0, len(prepared), step):
        x, y, attn_mask = _collate_prepared_examples(
            prepared[start : start + step], pad_id, device
        )
        _, loss = model(x, targets=y, attention_mask=attn_mask)
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def _set_state(state: Any, **kwargs: Any) -> None:
    if state is not None and hasattr(state, "update"):
        state.update(**kwargs)


def _log(state: Any, message: str) -> None:
    if state is not None and hasattr(state, "log"):
        state.log(message)
    else:
        print(message)


def train_model(
    config: Config,
    model: TinyGPT,
    train_ids: Sequence[int] | np.ndarray,
    val_ids: Sequence[int] | np.ndarray,
    device: torch.device,
    state: Any = None,
    on_checkpoint: Optional[Callable[[Path, int, Optional[float]], None]] = None,
    stop_event: Any = None,
    max_steps: Optional[int] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    warmup_steps: Optional[int] = None,
    eval_interval: Optional[int] = None,
    checkpoint_best_name: str = "model_best.pt",
    checkpoint_last_name: str = "model_last.pt",
    summary_name: str = "training_history.json",
    log_label: str = "Training",
    extra_summary: Optional[Dict[str, Any]] = None,
    resume_state: Optional[Dict[str, Any]] = None,
    stage_name: str = "pretrain",
    autosave_meta: Optional[Dict[str, Any]] = None,
    train_loss_mask: Optional[Sequence[int] | np.ndarray] = None,
    val_loss_mask: Optional[Sequence[int] | np.ndarray] = None,
    train_examples: Optional[Sequence[Any]] = None,
    val_examples: Optional[Sequence[Any]] = None,
    pad_id: int = 0,
    extra_steps: int = 0,
    reset_optimizer: bool = False,
    allow_auto_extension: bool = False,
) -> Dict[str, Any]:
    cfg = config.train
    run_dir = ensure_dir(config.data.run_dir)
    configure_device_backend(device)
    set_seed(cfg.seed)
    if cfg.num_threads > 0 and device.type == "cpu":
        torch.set_num_threads(cfg.num_threads)

    steps_total = int(cfg.max_steps if max_steps is None else max_steps)
    start_step_hint = int((resume_state or {}).get("step", 0))
    if start_step_hint > 0 and int(extra_steps or 0) > 0:
        steps_total = start_step_hint + int(extra_steps)
    elif start_step_hint > 0 and start_step_hint >= steps_total:
        steps_total = start_step_hint + max(1, int(getattr(cfg, "resume_extra_steps_when_done", 500)))
    learning_rate_base = float(cfg.learning_rate if learning_rate is None else learning_rate)
    auto_batch_used = batch_size is None and bool(getattr(cfg, "auto_batch_size", False))
    if batch_size is None:
        if auto_batch_used:
            batch_plan = auto_batch_plan(config)
            batch_size = int(batch_plan["batch_size"])
        else:
            batch_plan = None
            batch_size = int(cfg.batch_size)
    else:
        batch_plan = None
        batch_size = int(batch_size)
    warmup = int(cfg.warmup_steps if warmup_steps is None else warmup_steps)
    eval_every = int(cfg.eval_interval if eval_interval is None else eval_interval)
    eval_every = max(1, min(eval_every, max(1, steps_total)))
    best_path = run_dir / checkpoint_best_name
    last_path = run_dir / checkpoint_last_name
    autosave_enabled = bool(getattr(cfg, "autosave", True))
    autosave_every = max(1, int(getattr(cfg, "autosave_interval", 50)))
    autosave_path = run_dir / f"autosave_{stage_name}.pt"
    autosave_sidecar = run_dir / f"autosave_{stage_name}.json"

    train_t = _ids_tensor(train_ids).to(device)
    val_t = _ids_tensor(val_ids).to(device)
    train_mask_t = (
        _ids_tensor(train_loss_mask).to(device) if train_loss_mask is not None else None
    )
    val_mask_t = (
        _ids_tensor(val_loss_mask).to(device) if val_loss_mask is not None else None
    )
    gen = torch.Generator().manual_seed(cfg.seed)
    resume = resume_state or {}
    start_step = int(resume.get("step", 0)) if resume else 0
    if resume:
        model.load_state_dict(resume["model"])
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate_base,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    if resume and reset_optimizer:
        # Keep model weights/step/history, but start a fresh optimizer + LR state.
        pass
    elif resume and resume.get("optimizer"):
        optimizer.load_state_dict(resume["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = float(resume.get("lr_current", learning_rate_base))
        # Optimizer states loaded from CPU (autosave) must live on the model device.
        for opt_state in optimizer.state.values():
            for key, value in list(opt_state.items()):
                if isinstance(value, torch.Tensor):
                    opt_state[key] = value.to(device)

    use_example_batches = train_examples is not None
    epoch_sampler = bool(getattr(cfg, "epoch_sampler", True))
    train_sampler: Optional[Any] = None
    if use_example_batches:
        train_sampler = ExampleBatchSampler(
            train_examples or [],
            batch_size,
            config.model.context_length,
            device,
            pad_id=pad_id,
            generator=gen,
            curriculum=bool(getattr(cfg, "qa_curriculum", False)),
        )
        have_val = bool(val_examples and _prepare_examples(val_examples, config.model.context_length))
    else:
        if epoch_sampler:
            train_sampler = FlatWindowSampler(
                train_t,
                batch_size,
                config.model.context_length,
                device,
                generator=gen,
                loss_mask=train_mask_t,
            )
        have_val = val_t.numel() > config.model.context_length + 2
    if resume and resume.get("sampler_state") and train_sampler is not None:
        try:
            train_sampler.load_state_dict(resume["sampler_state"])
        except Exception:
            pass

    if use_example_batches and train_sampler is not None:
        n_examples = len(getattr(train_sampler, "examples", []))
        if n_examples > 0 and batch_size > n_examples:
            batch_size = n_examples
            if hasattr(train_sampler, "set_batch_size"):
                train_sampler.set_batch_size(batch_size)

    if batch_size and auto_batch_used and not use_example_batches:
        # Avoid gigantic full-dataset batches that leave too few optimizer updates.
        try:
            min_steps_cap = max(1, int(getattr(cfg, "min_steps_pretrain", 300)))
            target_ep = max(0.1, float(getattr(cfg, "target_epochs_pretrain", 120.0)))
            n_tok = max(1, int(train_t.numel()))
            ctx_len = max(1, int(config.model.context_length))
            max_batch_for_steps = max(1, int((target_ep * n_tok) / (min_steps_cap * ctx_len)))
            if batch_size > max_batch_for_steps:
                _log(
                    state,
                    f"{log_label}: Batch auf {max_batch_for_steps} begrenzt "
                    f"(VRAM-Auto war {batch_size}), um mindestens {min_steps_cap} "
                    f"Optimizer-Steps bei {target_ep:g} Epochen zu ermöglichen.",
                )
                batch_size = max_batch_for_steps
                if train_sampler is not None and hasattr(train_sampler, "set_batch_size"):
                    train_sampler.set_batch_size(batch_size)
        except Exception:
            pass

    auto_steps_used = bool(getattr(cfg, "auto_steps_from_batch", False))
    convergence_stop = bool(getattr(cfg, "convergence_stop", False)) and (
        not resume or int(extra_steps or 0) == 0
    )
    auto_target_steps: Optional[int] = None
    if auto_steps_used:
        if use_example_batches and train_sampler is not None:
            n_examples = max(1, len(getattr(train_sampler, "examples", [])))
            eff_batch = max(1, min(batch_size, n_examples))
            steps_per_epoch = max(1, int(math.ceil(n_examples / eff_batch)))
            auto_steps = max(1, int(math.ceil(float(getattr(cfg, "target_epochs_posttrain", 100.0)) * steps_per_epoch)))
        else:
            n_train_tokens = max(1, int(train_t.numel()))
            tokens_per_step = max(1, int(batch_size) * int(config.model.context_length))
            auto_steps = max(1, int(math.ceil(float(getattr(cfg, "target_epochs_pretrain", 40.0)) * n_train_tokens / tokens_per_step)))
        auto_target_steps = auto_steps
        if not resume and int(extra_steps or 0) == 0:
            if convergence_stop:
                _log(
                    state,
                    f"{log_label}: Konvergenzmodus — Ziel-Budget {auto_steps} Steps aus Batch/Epoch-Ziel, "
                    f"harte Obergrenze {steps_total} Steps; stoppt bei fehlender signifikanter Verbesserung.",
                )
            elif auto_steps < steps_total:
                _log(
                    state,
                    f"{log_label}: Auto-Steps aus Batch/Epoch-Ziel: {auto_steps} statt {steps_total} "
                    f"(Batch {batch_size}, Ziel-Epochen "
                    f"{getattr(cfg, 'target_epochs_posttrain', 100.0) if use_example_batches else getattr(cfg, 'target_epochs_pretrain', 40.0)}).",
                )
                steps_total = auto_steps
        basis_steps = auto_target_steps if auto_target_steps else steps_total
        eval_every = max(1, min(int(cfg.eval_interval), max(1, basis_steps // 10)))
        warmup = min(warmup, max(1, min(basis_steps, steps_total) // 10))

    adaptive_lr = bool(getattr(cfg, "adaptive_lr", False))
    lr_current = learning_rate_base
    lr_min = learning_rate_base * float(getattr(cfg, "lr_min_factor", 0.05))
    lr_decay = float(getattr(cfg, "lr_decay", 0.7))
    lr_patience = max(1, int(getattr(cfg, "lr_patience", 30)))
    lr_stagnation_threshold = float(getattr(cfg, "lr_stagnation_threshold", 5e-4))
    lr_ema_alpha = min(1.0, max(1e-6, float(getattr(cfg, "lr_ema_alpha", 0.05))))
    loss_ema: Optional[float] = None
    loss_slope_ema = 0.0
    stagnation_steps = 0
    lr_cooldown = 0
    lr_reductions = 0
    val_ema: Optional[float] = None
    val_slope_ema = 0.0
    val_stagnation = 0
    val_lr_patience = max(1, int(getattr(cfg, "val_lr_patience", 3)))
    val_lr_threshold = float(getattr(cfg, "val_lr_stagnation_threshold", 2e-3))
    if resume and not reset_optimizer:
        lr_current = float(resume.get("lr_current", learning_rate_base))
        loss_ema = resume.get("loss_ema", None)
        loss_slope_ema = float(resume.get("loss_slope_ema", 0.0))
        stagnation_steps = int(resume.get("stagnation_steps", 0))
        lr_cooldown = int(resume.get("lr_cooldown", 0))
        lr_reductions = int(resume.get("lr_reductions", 0))
        val_ema = resume.get("val_ema", None)
        val_slope_ema = float(resume.get("val_slope_ema", 0.0))
        val_stagnation = int(resume.get("val_stagnation", 0))

    def lr_at(step: int) -> float:
        if warmup > 0 and step < warmup:
            return learning_rate_base * max(1e-8, step / warmup)
        if adaptive_lr:
            return lr_current
        progress = min(1.0, max(0.0, (step - warmup) / max(1, steps_total - warmup)))
        return learning_rate_base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    use_amp = device.type == "cuda"
    amp_dtype = None
    if use_amp:
        try:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    model.train()

    history: List[Dict[str, Any]] = list(resume.get("history", []))
    best_val = float(resume.get("best_val", float("inf")))
    best_step = int(resume.get("best_step", 0))
    best_train = float(resume.get("best_train", float("nan")))
    best_train_eval = float(resume.get("best_train_eval", float("inf")))
    # On explicit resume give convergence detection a fresh patience window.
    stale = 0 if resume else int(resume.get("stale", 0))
    start_time = time.time()
    elapsed_base = float(resume.get("elapsed", 0.0))
    running_loss: List[float] = list(resume.get("running_loss", []))
    last_val: Optional[float] = resume.get("last_val", None)
    last_lr = lr_current if adaptive_lr else learning_rate_base
    stopped_early = False
    stopped = False
    converged = False
    significant_improvements = 0
    convergence_patience = max(1, int(getattr(cfg, "convergence_patience", 8)))
    min_improvement_abs = float(getattr(cfg, "min_improvement_abs", 0.002))
    min_improvement_rel = float(getattr(cfg, "min_improvement_rel", 0.001))
    min_train_improvement_abs = float(getattr(cfg, "min_train_improvement_abs", 0.01))
    min_train_improvement_rel = float(getattr(cfg, "min_train_improvement_rel", 0.01))
    min_train_loss_slope = float(getattr(cfg, "min_train_loss_slope", 5e-5))
    extend_steps_chunk = max(1, int(getattr(cfg, "extend_steps_chunk", 500)))

    if resume:
        def _byte_cpu(value: Any) -> Optional[torch.Tensor]:
            if not isinstance(value, torch.Tensor):
                return None
            return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()

        gen_state = _byte_cpu(resume.get("gen_state"))
        if gen_state is not None:
            try:
                gen.set_state(gen_state)
            except Exception as exc:  # noqa: BLE001
                _log(state, f"{log_label}: Generator-RNG konnte nicht geladen werden: {exc}")
        torch_state = _byte_cpu(resume.get("torch_rng_state"))
        if torch_state is not None:
            try:
                torch.set_rng_state(torch_state)
            except Exception as exc:  # noqa: BLE001
                _log(state, f"{log_label}: Torch-RNG konnte nicht geladen werden: {exc}")
        numpy_state = resume.get("numpy_rng_state")
        if numpy_state is not None:
            try:
                np.random.set_state(numpy_state)
            except Exception as exc:  # noqa: BLE001
                _log(state, f"{log_label}: NumPy-RNG konnte nicht geladen werden: {exc}")
        python_state = resume.get("python_rng_state")
        if python_state is not None:
            try:
                random.setstate(python_state)
            except Exception as exc:  # noqa: BLE001
                _log(state, f"{log_label}: Python-RNG konnte nicht geladen werden: {exc}")
        cuda_states = resume.get("cuda_rng_state")
        if device.type == "cuda" and isinstance(cuda_states, (list, tuple)):
            try:
                cpu_states = [_byte_cpu(item) for item in cuda_states]
                cpu_states = [item for item in cpu_states if item is not None]
                if cpu_states:
                    torch.cuda.set_rng_state_all(cpu_states)
            except Exception as exc:  # noqa: BLE001
                _log(state, f"{log_label}: CUDA-RNG konnte nicht geladen werden: {exc}")
        _log(
            state,
            f"{log_label}: Autosave wiederhergestellt (Step {start_step}/{steps_total}, "
            f"LR {last_lr:.2e}, Best Val {best_val:.4f}).",
        )

    def elapsed_now() -> float:
        return elapsed_base + (time.time() - start_time)

    def make_summary(step_now: int, stopped_early_flag: bool, stopped_flag: bool) -> Dict[str, Any]:
        summary_now = {
            "stage_label": log_label,
            "checkpoint_best": checkpoint_best_name,
            "checkpoint_last": checkpoint_last_name,
            "steps": int(step_now),
            "max_steps": steps_total,
            "best_step": best_step,
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "best_train_loss": best_train,
            "last_val_loss": last_val,
            "stopped_early": bool(stopped_early_flag),
            "converged": bool(converged) if step_now >= steps_total else False,
            "significant_improvements": int(significant_improvements),
            "stopped": bool(stopped_flag),
            "elapsed": elapsed_now(),
            "history": history,
            "running_loss": running_loss[-2000:],
            "live_history": [
                dict(item) for item in (getattr(state, "live_history", []) or [])
            ] if state is not None and hasattr(state, "live_history") else [],
            "device": str(device),
            "num_parameters": model.num_parameters(),
            "tokens_seen": int(tokens_seen),
            "have_val": have_val,
            "effective_batch_size": int(batch_size),
            "batch_size_auto": bool(auto_batch_used),
            "lr_schedule": "adaptive_derivative" if adaptive_lr else "cosine_by_step",
            "answer_only_loss": bool(train_mask_t is not None),
            "lr_reductions": int(lr_reductions),
            "final_lr": float(lr_current),
            "batch_plan": batch_plan,
        }
        if extra_summary:
            summary_now.update(extra_summary)
        return summary_now

    def save_autosave(
        step_now: int,
        val_loss_now: Optional[float],
        stopped_early_flag: bool = False,
        stopped_flag: bool = False,
        run_status: Optional[str] = None,
    ) -> None:
        if not autosave_enabled:
            return
        status_now = run_status or (
            "stopped" if stopped_flag else ("finished" if step_now >= steps_total else "running")
        )
        summary_now = make_summary(step_now, stopped_early_flag, stopped_flag)
        summary_now["run_status"] = status_now
        write_json(run_dir / summary_name, summary_now)
        payload: Dict[str, Any] = {
            "format": 1,
            "stage": stage_name,
            "step": int(step_now),
            "max_steps": steps_total,
            "model": model.state_dict(),
            "model_config": dict(model.cfg.__dict__),
            "vocab_size": int(model.vocab_size),
            "val_loss": val_loss_now,
            "optimizer": optimizer.state_dict(),
            "lr_current": float(lr_current),
            "loss_ema": loss_ema,
            "loss_slope_ema": float(loss_slope_ema),
            "stagnation_steps": int(stagnation_steps),
            "lr_cooldown": int(lr_cooldown),
            "lr_reductions": int(lr_reductions),
            "val_ema": val_ema,
            "val_slope_ema": float(val_slope_ema),
            "val_stagnation": int(val_stagnation),
            "sampler_state": train_sampler.state_dict() if train_sampler is not None and hasattr(train_sampler, "state_dict") else None,
            "gen_state": gen.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "history": history,
            "running_loss": running_loss[-2000:],
            "tokens_seen": int(tokens_seen),
            "best_train_eval": best_train_eval,
            "live_history": [
                dict(item) for item in (getattr(state, "live_history", []) or [])
            ] if state is not None and hasattr(state, "live_history") else [],
            "best_val": best_val,
            "best_step": best_step,
            "best_train": best_train,
            "stale": stale,
            "last_val": last_val,
            "elapsed": elapsed_now(),
            "config_fingerprint": config.model_fingerprint(),
            "stage_label": log_label,
            "effective_batch_size": int(batch_size),
            "seed": cfg.seed,
            "meta": dict(autosave_meta or {}),
        }
        if device.type == "cuda":
            payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        keep = max(1, int(getattr(cfg, "autosave_keep", 3)))
        if autosave_path.exists() and keep > 1:
            for idx in range(keep - 1, 0, -1):
                for suffix in (".pt", ".json"):
                    src = run_dir / f"autosave_{stage_name}_prev{idx}{suffix}"
                    dst = run_dir / f"autosave_{stage_name}_prev{idx + 1}{suffix}"
                    if src.exists():
                        if dst.exists():
                            try:
                                dst.unlink()
                            except OSError:
                                pass
                        try:
                            src.replace(dst)
                        except OSError:
                            pass
            for suffix in (".pt", ".json"):
                src = run_dir / f"autosave_{stage_name}{suffix}"
                dst = run_dir / f"autosave_{stage_name}_prev1{suffix}"
                if src.exists():
                    try:
                        if dst.exists():
                            dst.unlink()
                        shutil.copy2(src, dst)
                    except OSError:
                        pass
        tmp = autosave_path.with_suffix(autosave_path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(autosave_path)
        sidecar = {
            "stage": stage_name,
            "stage_label": log_label,
            "step": int(step_now),
            "max_steps": steps_total,
            "best_step": best_step,
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "last_val_loss": val_loss_now,
            "stopped": bool(stopped_flag),
            "stopped_early": bool(stopped_early_flag),
            "converged": bool(converged) if step_now >= steps_total else False,
            "status": status_now,
            "completed": bool(status_now == "finished" and step_now >= steps_total),
            "elapsed": elapsed_now(),
            "updated_at": now_iso(),
            "saved_at_ts": time.time(),
            "history": history,
            "config_fingerprint": config.model_fingerprint(),
            "qa_fingerprint": (autosave_meta or {}).get("qa_fp"),
            "tokenizer_sha": (autosave_meta or {}).get("tokenizer_sha"),
            "model_config": dict(model.cfg.__dict__),
            "vocab_size": int(model.vocab_size),
            "meta": dict(autosave_meta or {}),
        }
        write_json(autosave_sidecar, sidecar)

    _log(
        state,
        f"{log_label}: "
        f"{model.num_parameters():,} Parameter, device={device}, "
        f"{steps_total} Schritte, batch={batch_size}{' (auto)' if auto_batch_used else ''}, "
        f"ctx={config.model.context_length}, eval_every={eval_every}, warmup={warmup}.",
    )
    try:
        device_desc = str(device)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            free_b, total_b = torch.cuda.mem_get_info(device)
            device_desc += (
                f" [{props.name}, {props.total_memory / 1024**3:.1f} GiB, "
                f"frei {free_b / 1024**3:.1f} GiB, bf16={bool(amp_dtype == torch.bfloat16)}]"
            )
        _log(
            state,
            f"{log_label} [DEBUG config]: "
            f"L={config.model.n_layers} H={config.model.n_heads} D={config.model.d_model} "
            f"FF={config.model.d_ff} ctx={config.model.context_length} vocab={model.vocab_size}, "
            f"dropout={config.model.dropout} label_smooth={getattr(config.model, 'label_smoothing', 0.0)} "
            f"tie={config.model.tie_weights}, wd={cfg.weight_decay} grad_clip={cfg.grad_clip}.",
        )
        _log(
            state,
            f"{log_label} [DEBUG device]: {device_desc}, torch={torch.__version__}, "
            f"threads={torch.get_num_threads() if device.type == 'cpu' else 'n/a'}.",
        )
        _log(
            state,
            f"{log_label} [DEBUG batching]: "
            f"batch={batch_size}{' (VRAM/RAM auto)' if auto_batch_used else ' (fixed)'}, "
            f"max_batch_cfg={getattr(cfg, 'batch_size_max', '?')}, "
            f"sampler={'example' if use_example_batches else ('flat-epoch' if train_sampler is not None else 'flat-random')}, "
            f"train_examples={len(getattr(train_sampler, 'examples', [])) if use_example_batches and train_sampler is not None else '-'}, "
            f"train_tokens={int(train_t.numel())}, val_tokens={int(val_t.numel())}, "
            f"rand_steps={steps_total}, auto_target_steps={auto_target_steps}, "
            f"eval_every={eval_every}, warmup={warmup}.",
        )
        _log(
            state,
            f"{log_label} [DEBUG schedule]: "
            f"lr_base={learning_rate_base:.3e}, adaptive_lr={adaptive_lr} "
            f"(min_factor={getattr(cfg, 'lr_min_factor', 0.05)}, decay={lr_decay}, "
            f"patience={lr_patience}, slope_threshold={lr_stagnation_threshold}, ema_alpha={lr_ema_alpha}), "
            f"val_lr_patience={val_lr_patience}, val_lr_threshold={val_lr_threshold}, "
            f"convergence_stop={convergence_stop} (patience={convergence_patience}, "
            f"min_abs={min_improvement_abs}, min_rel={min_improvement_rel}, "
            f"train_min_slope={min_train_loss_slope:g}).",
        )
        if batch_plan:
            _log(
                state,
                f"{log_label} [DEBUG memory]: device={batch_plan.get('device_type')}, "
                f"GPU={batch_plan.get('gpu_name')}, VRAM frei/gesamt="
                f"{format_bytes(batch_plan.get('gpu_free_bytes', 0))}/"
                f"{format_bytes(batch_plan.get('gpu_total_bytes', 0))}, "
                f"GPU-Budget={format_bytes(batch_plan.get('gpu_usable_bytes', 0))}, "
                f"RAM frei/gesamt={format_bytes(batch_plan.get('ram_available_bytes', 0))}/"
                f"{format_bytes(batch_plan.get('ram_total_bytes', 0))}, "
                f"RAM-Budget={format_bytes(batch_plan.get('usable_bytes', 0))}, "
                f"est/sample={format_bytes(batch_plan.get('activation_bytes_per_sample', 0))}, "
                f"est/batch={format_bytes(batch_plan.get('batch_memory_estimate_bytes', 0))}.",
            )
        if resume:
            _log(
                state,
                f"{log_label} [DEBUG resume]: start_step={start_step}, "
                f"lr_restored={lr_current:.3e}, optimizer_restored={not reset_optimizer}, "
                f"best_val={best_val:.5f}, best_step={best_step}, stale={stale}, "
                f"history_entries={len(history)}, running_loss_len={len(running_loss)}, "
                f"reset_optimizer={reset_optimizer}.",
            )
    except Exception as exc:  # noqa: BLE001
        _log(state, f"{log_label} [DEBUG]: Diagnoseausgabe teilweise fehlgeschlagen: {exc}")

    if resume and state is not None and hasattr(state, "live_history"):
        prev_live = resume.get("live_history")
        if not prev_live:
            prev_live = [
                {
                    "step": e.get("step"),
                    "train_loss": e.get("train_loss"),
                    "val_loss": e.get("val_loss"),
                    "lr": e.get("lr"),
                    "elapsed": e.get("elapsed"),
                }
                for e in history
                if e.get("step") is not None and e.get("train_loss") is not None
            ]
        if prev_live:
            try:
                lock = getattr(state, "lock", None)
                if lock is not None:
                    with lock:
                        state.live_history.clear()
                        for item in prev_live:
                            state.live_history.append(dict(item))
                else:
                    state.live_history.clear()
                    for item in prev_live:
                        state.live_history.append(dict(item))
            except Exception:
                pass

    tokens_seen = int(resume.get("tokens_seen", 0)) if resume else 0
    tokens_since_start = 0
    rel_slope_now = 0.0
    step = start_step
    while step < steps_total:
        step += 1
        if stop_event is not None and stop_event.is_set():
            stopped = True
            _log(state, f"{log_label}: Stop angefordert bei Schritt {step}. Breche ab.")
            break
        lr = lr_at(step)
        last_lr = lr
        for group in optimizer.param_groups:
            group["lr"] = lr

        while True:
            grad_norm: Optional[float] = None
            try:
                attention_mask = None
                if train_sampler is not None:
                    x, y, attention_mask = train_sampler.next_batch()
                else:
                    x, y = get_batch(
                        train_t,
                        batch_size,
                        config.model.context_length,
                        device,
                        gen,
                        train_mask_t,
                    )
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(x, targets=y, attention_mask=attention_mask)
                if loss is None:
                    raise RuntimeError("Modell lieferte keinen Loss.")
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                scaler.step(optimizer)
                scaler.update()
                batch_tokens = int(x.numel())
                tokens_seen += batch_tokens
                tokens_since_start += batch_tokens
                break
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda" or batch_size <= 1:
                    raise
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                if train_sampler is not None and hasattr(train_sampler, "set_batch_size"):
                    train_sampler.set_batch_size(batch_size)
                optimizer.zero_grad(set_to_none=True)
                _log(
                    state,
                    f"{log_label}: CUDA OOM — Batch auf {batch_size} reduziert, "
                    "versuche Schritt erneut.",
                )

        loss_value = float(loss.detach().cpu())
        running_loss.append(loss_value)
        if adaptive_lr:
            if loss_ema is None:
                loss_ema = loss_value
            else:
                previous_ema = loss_ema
                loss_ema = lr_ema_alpha * loss_value + (1.0 - lr_ema_alpha) * loss_ema
                delta_ema = loss_ema - previous_ema
                loss_slope_ema = lr_ema_alpha * delta_ema + (1.0 - lr_ema_alpha) * loss_slope_ema
                if step > warmup:
                    rel_slope = loss_slope_ema / max(loss_ema, 1e-6)
                    rel_slope_now = rel_slope
                    if rel_slope > -lr_stagnation_threshold:
                        stagnation_steps += 1
                    else:
                        stagnation_steps = max(0, stagnation_steps - 2)
                    if lr_cooldown > 0:
                        lr_cooldown -= 1
                    if (
                        stagnation_steps >= lr_patience
                        and lr_cooldown <= 0
                        and lr_current > lr_min * 1.001
                    ):
                        new_lr = max(lr_min, lr_current * lr_decay)
                        lr_reductions += 1
                        _log(
                            state,
                            f"{log_label}: LR adaptiv reduziert auf {new_lr:.2e} "
                            f"(Loss-Slope {rel_slope:.2e}, Stagnation {stagnation_steps} Steps).",
                        )
                        lr_current = new_lr
                        stagnation_steps = 0
                        lr_cooldown = max(1, lr_patience // 2)
        elapsed = elapsed_now()
        if step == 1:
            save_model(
                last_path,
                model,
                step,
                None,
                extra={"early_checkpoint": True, "stage_label": log_label},
            )
            if on_checkpoint is not None:
                try:
                    on_checkpoint(last_path, step, None)
                except Exception as exc:  # noqa: BLE001
                    _log(state, f"Early-Checkpoint-Callback fehlgeschlagen: {exc}")
            _log(state, f"Early-Checkpoint nach Step 1 gespeichert ({log_label}): Generator ist ab jetzt nutzbar.")
        if step % cfg.log_interval == 0 or step == 1:
            avg = float(np.mean(running_loss[-cfg.log_interval :]))
            tok_s = tokens_since_start / max(elapsed - elapsed_base, 1e-6)
            stale_limit = convergence_patience if convergence_stop else max(1, cfg.patience)
            _log(
                state,
                f"{log_label}: step {step}/{steps_total} "
                f"loss={loss_value:.4f} avg{cfg.log_interval}={avg:.4f} "
                f"ema={loss_ema if loss_ema is not None else float('nan'):.4f} "
                f"slope_rel={rel_slope_now:.2e} lr={lr:.2e} "
                f"grad={grad_norm if grad_norm is not None else float('nan'):.3f} "
                f"tok/s={tok_s:.0f} tokens={tokens_seen} "
                f"best_val={best_val if math.isfinite(best_val) else float('nan'):.4f} "
                f"stale={stale}/{stale_limit} elapsed={elapsed:.1f}s",
            )
        _set_state(
            state,
            stage="training",
            stage_progress=step / steps_total,
            message=f"{log_label}: step {step}/{steps_total}",
            extra={
                "step": step,
                "train_loss": float(np.mean(running_loss[-cfg.log_interval :])),
                "lr": lr,
                "lr_reductions": lr_reductions,
                "loss_slope": loss_slope_ema,
                "elapsed": elapsed,
                "batch_size": batch_size,
                "batch_size_auto": auto_batch_used,
            },
        )

        should_eval = step % eval_every == 0 or step == steps_total
        if should_eval:
            if val_examples is not None:
                val_loss = evaluate_examples_loss(
                    model,
                    val_examples,
                    batch_size,
                    config.model.context_length,
                    device,
                    pad_id=pad_id,
                )
            else:
                eval_source = val_t if have_val else train_t
                val_loss = evaluate_loss(
                    model,
                    eval_source,
                    batch_size,
                    config.model.context_length,
                    cfg.eval_batches,
                    device,
                    gen,
                    val_mask_t,
                )
            last_val = val_loss
            if adaptive_lr and have_val and math.isfinite(val_loss):
                if val_ema is None:
                    val_ema = val_loss
                else:
                    previous_val_ema = val_ema
                    val_ema = 0.3 * val_loss + 0.7 * val_ema
                    delta_val = val_ema - previous_val_ema
                    val_slope_ema = 0.3 * delta_val + 0.7 * val_slope_ema
                    rel_val = val_slope_ema / max(val_ema, 1e-6)
                    if rel_val > -val_lr_threshold:
                        val_stagnation += 1
                    else:
                        val_stagnation = max(0, val_stagnation - 1)
                    if (
                        val_stagnation >= val_lr_patience
                        and lr_current > lr_min * 1.001
                    ):
                        new_lr = max(lr_min, lr_current * lr_decay)
                        lr_reductions += 1
                        _log(
                            state,
                            f"{log_label}: LR adaptiv reduziert auf {new_lr:.2e} "
                            f"(Val-Loss stagniert, Slope {rel_val:.2e}).",
                        )
                        lr_current = new_lr
                        val_stagnation = 0
                        stagnation_steps = 0
                        lr_cooldown = max(1, lr_patience // 2)
            train_avg = float(np.mean(running_loss[-eval_every :]))
            if not math.isfinite(best_train_eval):
                best_train_eval = train_avg
                train_significant = True
            else:
                required_train = max(
                    min_train_improvement_abs,
                    min_train_improvement_rel * max(abs(best_train_eval), 1e-6),
                )
                train_improvement = best_train_eval - train_avg
                if train_avg < best_train_eval:
                    best_train_eval = train_avg
                # Primary signal: actual smoothed train-loss slope is still clearly negative.
                if adaptive_lr:
                    train_significant = rel_slope_now < -min_train_loss_slope
                else:
                    train_significant = train_improvement > required_train
            entry = {
                "step": step,
                "train_loss": train_avg,
                "val_loss": val_loss,
                "val_is_train": not have_val,
                "lr": lr,
                "elapsed": elapsed_now(),
            }
            history.append(entry)
            _log(
                state,
                f"Eval: step {step} train_avg={train_avg:.4f} "
                f"{'val' if have_val else 'train-eval'}={val_loss:.4f} "
                f"val_ppl={math.exp(val_loss) if math.isfinite(val_loss) and val_loss < 50 else float('nan'):.2f} "
                f"best_val={best_val if math.isfinite(best_val) else float('nan'):.4f} "
                f"best_step={best_step} lr={lr:.2e} stale_before={stale} "
                f"val_slope_rel={val_slope_ema / max(val_ema, 1e-6) if val_ema else 0.0:.2e}",
            )
            _set_state(
                state,
                stage="training",
                stage_progress=step / steps_total,
                message=f"{log_label}: step {step}/{steps_total} (eval)",
                extra={
                    "step": step,
                    "train_loss": train_avg,
                    "val_loss": val_loss,
                    "lr": lr,
                    "lr_reductions": lr_reductions,
                    "loss_slope": loss_slope_ema,
                    "elapsed": elapsed_now(),
                    "batch_size": batch_size,
                    "batch_size_auto": auto_batch_used,
                },
            )
            score = val_loss if not math.isnan(val_loss) else train_avg
            previous_best = best_val if math.isfinite(best_val) else None
            improved_strict = score < best_val - 1e-6
            if improved_strict:
                best_val = score
                best_train = train_avg
                best_step = step
                save_model(
                    best_path,
                    model,
                    step,
                    val_loss if have_val else None,
                    extra={"history_entry": entry, "stage_label": log_label},
                )
                if on_checkpoint is not None:
                    try:
                        on_checkpoint(best_path, step, val_loss if have_val else None)
                    except Exception as exc:  # noqa: BLE001
                        _log(state, f"Checkpoint-Callback fehlgeschlagen: {exc}")
                _log(state, f"Checkpoint: neues bestes Modell bei step {step} (loss={score:.4f}).")
            if previous_best is None:
                significant = True
                stale = 0
            elif convergence_stop:
                required = max(
                    min_improvement_abs,
                    min_improvement_rel * max(abs(previous_best), 1e-6),
                )
                improvement = previous_best - score
                val_significant = improvement > required
                # Continue while either val loss generalizes better OR train loss is
                # still improving clearly; only stop when both really stagnate.
                significant = bool(val_significant or train_significant)
                if significant:
                    stale = 0
                    significant_improvements += 1
                    _log(
                        state,
                        f"{log_label}: signifikante Verbesserung "
                        f"(val Δ {improvement:.5f}/{required:.5f}, train_sig={train_significant}).",
                    )
                else:
                    stale += 1
                    _log(
                        state,
                        f"{log_label}: weder Val- noch Train-Loss signifikant besser "
                        f"(stale={stale}/{convergence_patience}).",
                    )
            else:
                significant = improved_strict
                if significant:
                    stale = 0
                    significant_improvements += 1
                else:
                    stale += 1
            if convergence_stop:
                if stale >= convergence_patience:
                    stopped_early = True
                    converged = True
                    _log(
                        state,
                        f"{log_label}: Konvergenz-Stopp — seit {stale} Evals keine signifikante "
                        f"Verbesserung (Schwelle abs={min_improvement_abs}, rel={min_improvement_rel}).",
                    )
                    break
            elif cfg.patience > 0 and stale >= cfg.patience:
                stopped_early = True
                _log(state, f"{log_label}: Early Stopping nach {stale} Evals ohne Verbesserung.")
                break
            save_autosave(step, last_val)
        elif step % autosave_every == 0 or step == 1:
            save_autosave(step, last_val)

        if (
            convergence_stop
            and not stopped
            and not stopped_early
            and not converged
            and step >= steps_total
            and allow_auto_extension
        ):
            chunk = max(1, int(extend_steps_chunk))
            steps_total += chunk
            _log(
                state,
                f"{log_label}: Loss verbessert sich noch — verlängere Training um "
                f"{chunk} Steps (neue Obergrenze {steps_total}).",
            )

    save_model(
        last_path,
        model,
        step,
        last_val if have_val else None,
        extra={"stopped_early": stopped_early, "stage_label": log_label},
    )
    if not best_path.exists():
        save_model(
            best_path,
            model,
            step,
            last_val if have_val else None,
            extra={"fallback": True, "stage_label": log_label},
        )

    summary = make_summary(step, stopped_early, stopped)
    write_json(run_dir / summary_name, summary)
    save_autosave(
        step,
        last_val,
        stopped_early_flag=stopped_early,
        stopped_flag=stopped,
        run_status=("stopped" if stopped else "finished"),
    )
    _log(
        state,
        f"{log_label}: fertig nach {step}/{steps_total} Schritten — "
        f"best_step={best_step}, best_val={best_val:.5f}, "
        f"last_val={last_val if last_val is not None else float('nan'):.5f}, "
        f"final_lr={lr_current:.2e}, lr_reductions={lr_reductions}, "
        f"signifikante_verbesserungen={significant_improvements}, "
        f"converged={converged}, stopped_early={stopped_early}, stopped={stopped}, "
        f"tokens={tokens_seen}, elapsed={elapsed_now():.1f}s.",
    )
    return summary


def load_best_model(config: Config, device: torch.device) -> Tuple[TinyGPT, Dict[str, Any]]:
    run_dir = Path(config.data.run_dir)
    preferred = "model_last.pt" if config.train.checkpoint_selection == "last" else "model_best.pt"
    fallback = "model_best.pt" if preferred == "model_last.pt" else "model_last.pt"
    path = run_dir / preferred
    if not path.exists():
        path = run_dir / fallback
    if not path.exists():
        raise FileNotFoundError(f"Kein Modell-Checkpoint gefunden in {run_dir}")
    model, payload = load_model(path, device=device)
    model.set_mlp_mode(config.activations.mlp_mode)
    return model, payload
