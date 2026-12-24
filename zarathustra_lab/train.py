from __future__ import annotations

import math
import random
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
) -> Dict[str, Any]:
    cfg = config.train
    run_dir = ensure_dir(config.data.run_dir)
    configure_device_backend(device)
    set_seed(cfg.seed)
    if cfg.num_threads > 0 and device.type == "cpu":
        torch.set_num_threads(cfg.num_threads)

    steps_total = int(cfg.max_steps if max_steps is None else max_steps)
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

    train_t = _ids_tensor(train_ids)
    val_t = _ids_tensor(val_ids)
    train_mask_t = _ids_tensor(train_loss_mask) if train_loss_mask is not None else None
    val_mask_t = _ids_tensor(val_loss_mask) if val_loss_mask is not None else None
    have_val = val_t.numel() > config.model.context_length + 2
    gen = torch.Generator().manual_seed(cfg.seed)
    resume = resume_state or {}
    start_step = int(resume.get("step", 0)) if resume else 0
    if resume:
        model.load_state_dict(resume["model"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate_base,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    if resume and resume.get("optimizer"):
        optimizer.load_state_dict(resume["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = float(resume.get("lr_current", learning_rate_base))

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
    if resume:
        lr_current = float(resume.get("lr_current", learning_rate_base))
        loss_ema = resume.get("loss_ema", None)
        loss_slope_ema = float(resume.get("loss_slope_ema", 0.0))
        stagnation_steps = int(resume.get("stagnation_steps", 0))
        lr_cooldown = int(resume.get("lr_cooldown", 0))
        lr_reductions = int(resume.get("lr_reductions", 0))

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
    model.to(device)
    model.train()

    history: List[Dict[str, Any]] = list(resume.get("history", []))
    best_val = float(resume.get("best_val", float("inf")))
    best_step = int(resume.get("best_step", 0))
    best_train = float(resume.get("best_train", float("nan")))
    stale = int(resume.get("stale", 0))
    start_time = time.time()
    elapsed_base = float(resume.get("elapsed", 0.0))
    running_loss: List[float] = list(resume.get("running_loss", []))
    last_val: Optional[float] = resume.get("last_val", None)
    last_lr = lr_current if adaptive_lr else learning_rate_base
    stopped_early = False
    stopped = False

    if resume:
        try:
            gen_state = resume.get("gen_state")
            if gen_state is not None:
                gen.set_state(gen_state.cpu().to(torch.uint8))
            torch_state = resume.get("torch_rng_state")
            if torch_state is not None:
                torch.set_rng_state(torch_state.cpu().to(torch.uint8))
            numpy_state = resume.get("numpy_rng_state")
            if numpy_state is not None:
                np.random.set_state(numpy_state)
            python_state = resume.get("python_rng_state")
            if python_state is not None:
                random.setstate(python_state)
            if device.type == "cuda" and resume.get("cuda_rng_state"):
                torch.cuda.set_rng_state_all(resume["cuda_rng_state"])
        except Exception as exc:  # noqa: BLE001
            _log(state, f"{log_label}: RNG-Zustand konnte nicht vollständig geladen werden: {exc}")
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
            "stopped": bool(stopped_flag),
            "elapsed": elapsed_now(),
            "history": history,
            "running_loss": running_loss[-2000:],
            "device": str(device),
            "num_parameters": model.num_parameters(),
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
    ) -> None:
        if not autosave_enabled:
            return
        summary_now = make_summary(step_now, stopped_early_flag, stopped_flag)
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
            "gen_state": gen.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "history": history,
            "running_loss": running_loss[-2000:],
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
        f"ctx={config.model.context_length}.",
    )

    step = start_step
    for step in range(start_step + 1, steps_total + 1):
        if stop_event is not None and stop_event.is_set():
            stopped = True
            _log(state, f"{log_label}: Stop angefordert bei Schritt {step}. Breche ab.")
            break
        lr = lr_at(step)
        last_lr = lr
        for group in optimizer.param_groups:
            group["lr"] = lr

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
                "lr_reductions": lr_reductions,
                "loss_slope": loss_slope_ema,
                "elapsed": elapsed,
                "batch_size": batch_size,
                "batch_size_auto": auto_batch_used,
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
                val_mask_t,
            )
            last_val = val_loss
            train_avg = float(np.mean(running_loss[-eval_every :]))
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
                    "lr_reductions": lr_reductions,
                    "loss_slope": loss_slope_ema,
                    "elapsed": elapsed_now(),
                    "batch_size": batch_size,
                    "batch_size_auto": auto_batch_used,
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
            save_autosave(step, last_val)
        elif step % autosave_every == 0 or step == 1:
            save_autosave(step, last_val)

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
    save_autosave(step, last_val, stopped_early_flag=stopped_early, stopped_flag=stopped)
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
