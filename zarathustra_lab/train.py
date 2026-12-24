from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import Config
from .model import TinyGPT, load_model, save_model
from .utils import ensure_dir, set_seed, write_json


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
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = ids.numel()
    max_start = n - context_length - 1
    if max_start <= 0:
        raise ValueError("Sequenz ist kuerzer als context_length + 1.")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([ids[s : s + context_length] for s in starts])
    y = torch.stack([ids[s + 1 : s + 1 + context_length] for s in starts])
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
) -> float:
    model.eval()
    losses: List[float] = []
    for _ in range(eval_batches):
        x, y = get_batch(ids, batch_size, context_length, device, generator)
        _, loss = model(x, targets=y)
        if loss is not None:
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
) -> Dict[str, Any]:
    cfg = config.train
    run_dir = ensure_dir(config.data.run_dir)
    set_seed(cfg.seed)
    if cfg.num_threads > 0 and device.type == "cpu":
        torch.set_num_threads(cfg.num_threads)

    steps_total = int(cfg.max_steps if max_steps is None else max_steps)
    learning_rate_base = float(cfg.learning_rate if learning_rate is None else learning_rate)
    batch_size = int(cfg.batch_size if batch_size is None else batch_size)
    warmup = int(cfg.warmup_steps if warmup_steps is None else warmup_steps)
    eval_every = int(cfg.eval_interval if eval_interval is None else eval_interval)
    eval_every = max(1, min(eval_every, max(1, steps_total)))
    best_path = run_dir / checkpoint_best_name
    last_path = run_dir / checkpoint_last_name

    train_t = _ids_tensor(train_ids)
    val_t = _ids_tensor(val_ids)
    have_val = val_t.numel() > config.model.context_length + 2
    gen = torch.Generator().manual_seed(cfg.seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate_base,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )

    def lr_at(step: int) -> float:
        if warmup > 0 and step < warmup:
            return learning_rate_base * max(1e-8, step / warmup)
        progress = min(1.0, max(0.0, (step - warmup) / max(1, steps_total - warmup)))
        return learning_rate_base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.to(device)
    model.train()

    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    best_step = 0
    best_train = float("nan")
    stale = 0
    start_time = time.time()
    running_loss: List[float] = []
    last_val: Optional[float] = None
    last_lr = learning_rate_base
    stopped_early = False
    stopped = False

    _log(
        state,
        f"{log_label}: "
        f"{model.num_parameters():,} Parameter, device={device}, "
        f"{steps_total} Schritte, batch={batch_size}, ctx={config.model.context_length}.",
    )

    for step in range(1, steps_total + 1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            _log(state, f"{log_label}: Stop angefordert bei Schritt {step}. Breche ab.")
            break
        lr = lr_at(step)
        last_lr = lr
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(
            train_t, batch_size, config.model.context_length, device, gen
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss = model(x, targets=y)
        if loss is None:
            raise RuntimeError("Modell lieferte keinen Loss.")
        scaler.scale(loss).backward()
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.detach().cpu())
        running_loss.append(loss_value)
        elapsed = time.time() - start_time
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
            _log(
                state,
                f"{log_label}: step {step}/{steps_total} "
                f"loss={avg:.4f} lr={lr:.2e} elapsed={elapsed:.1f}s",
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
                "elapsed": elapsed,
            },
        )

        should_eval = step % eval_every == 0 or step == steps_total
        if should_eval:
            eval_source = val_t if have_val else train_t
            val_loss = evaluate_loss(
                model,
                eval_source,
                batch_size,
                config.model.context_length,
                cfg.eval_batches,
                device,
                gen,
            )
            last_val = val_loss
            train_avg = float(np.mean(running_loss[-eval_every :]))
            entry = {
                "step": step,
                "train_loss": train_avg,
                "val_loss": val_loss,
                "val_is_train": not have_val,
                "lr": lr,
                "elapsed": time.time() - start_time,
            }
            history.append(entry)
            _log(
                state,
                f"Eval: step {step} train={train_avg:.4f} "
                f"{'val' if have_val else 'train-eval'}={val_loss:.4f}",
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
                    "elapsed": time.time() - start_time,
                },
            )
            score = val_loss if not math.isnan(val_loss) else train_avg
            if score < best_val - 1e-6:
                best_val = score
                best_train = train_avg
                best_step = step
                stale = 0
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
            else:
                stale += 1
            if cfg.patience > 0 and stale >= cfg.patience:
                stopped_early = True
                _log(state, f"{log_label}: Early Stopping nach {stale} Evals ohne Verbesserung.")
                break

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

    summary = {
        "stage_label": log_label,
        "checkpoint_best": checkpoint_best_name,
        "checkpoint_last": checkpoint_last_name,
        "steps": step,
        "max_steps": steps_total,
        "best_step": best_step,
        "best_val_loss": best_val if math.isfinite(best_val) else None,
        "best_train_loss": best_train,
        "last_val_loss": last_val,
        "stopped_early": stopped_early,
        "stopped": stopped,
        "elapsed": time.time() - start_time,
        "history": history,
        "device": str(device),
        "num_parameters": model.num_parameters(),
        "have_val": have_val,
    }
    if extra_summary:
        summary.update(extra_summary)
    write_json(run_dir / summary_name, summary)
    _log(
        state,
        f"{log_label}: fertig nach {step} Schritten, bestes Modell step {best_step}, "
        f"loss={best_val:.4f}.",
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
