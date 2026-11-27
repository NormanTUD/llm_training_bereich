from __future__ import annotations

import hashlib
import html
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .config import Config
from .utils import ensure_dir, read_json, write_json


CLEAN_REVISION = 2

START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
    re.IGNORECASE,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*",
    re.IGNORECASE,
)
WHITESPACE_RE = re.compile(r"[ \t]+\n")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
TAG_RE = re.compile(r"<[^>]+>")


def download_text(config: Config, log=print) -> str:
    """Try the configured mirrors and return raw text."""
    raw_path = Path(config.data.raw_path)
    ensure_dir(raw_path.parent)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "Chrome/120 Safari/537.36 zarathustra-feature-space-lab/1.0"
        )
    }
    errors: List[str] = []
    for url in config.data.urls:
        try:
            log(f"Daten: lade {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 5000:
                raise RuntimeError(f"zu klein ({len(data)} Bytes)")
            raw_path.write_bytes(data)
            log(f"Daten: {len(data)} Bytes gespeichert in {raw_path}")
            return data.decode("utf-8-sig", errors="replace")
        except Exception as exc:  # noqa: BLE001 - we want to try every mirror
            errors.append(f"{url}: {exc}")
            log(f"Daten: Fehler bei {url}: {exc}")
    raise RuntimeError(
        "Konnte den Zarathustra-Text nicht herunterladen. "
        "Lege die Datei manuell unter "
        f"'{config.data.text_path}' ab oder setze data.download=false.\n"
        + "\n".join(errors)
    )


def clean_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "")
    text = html.unescape(text)

    start = START_RE.search(text)
    end = END_RE.search(text)
    if start and end and end.start() > start.end():
        text = text[start.end() : end.start()]
    else:
        # Some mirrors only ship the body; try a softer cleanup.
        text = re.sub(
            r"^\s*The Project Gutenberg eBook of.*?\*\*\*", "", text, flags=re.S | re.I
        )

    text = TAG_RE.sub("", text)
    # Remove the table of contents, which otherwise dominates the beginning
    # and makes small models repeat "Von der ..." instead of learning prose.
    toc = re.search(r"Inhaltsverzeichnis", text, re.IGNORECASE)
    if toc:
        body = re.search(r"^Erster Theil\s*$", text[toc.end() :], re.MULTILINE)
        if body:
            body_start = toc.end() + body.start()
            text = text[: toc.start()] + text[body_start:]
    text = WHITESPACE_RE.sub("\n", text)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip() + "\n"


def split_paragraphs(text: str, min_chars: int = 20) -> List[str]:
    parts = re.split(r"\n\s*\n", text)
    paragraphs: List[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) < min_chars:
            continue
        paragraphs.append(part)
    return paragraphs


def split_train_val(
    n_paragraphs: int,
    val_fraction: float,
    split_mode: str,
    seed: int,
) -> Tuple[List[int], List[int]]:
    if n_paragraphs <= 0:
        return [], []
    if split_mode == "none" or val_fraction <= 0.0:
        return list(range(n_paragraphs)), []
    n_val = max(1, int(round(n_paragraphs * val_fraction)))
    n_val = min(n_val, n_paragraphs - 1)
    if split_mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_paragraphs)
        val = sorted(int(i) for i in perm[:n_val])
        val_set = set(val)
        train = [i for i in range(n_paragraphs) if i not in val_set]
        return train, val
    # contiguous: hold out the tail of the book
    split = n_paragraphs - n_val
    return list(range(split)), list(range(split, n_paragraphs))


def ensure_dataset(config: Config, log=print, refresh: bool = False) -> Dict[str, Any]:
    """Load, download, clean and split the text. Caches paragraphs in run_dir."""
    data_cfg = config.data
    run_dir = ensure_dir(data_cfg.run_dir)
    text_path = Path(data_cfg.text_path)
    raw_path = Path(data_cfg.raw_path)

    clean_meta_path = text_path.with_suffix(".meta.json")
    clean_meta = read_json(clean_meta_path, default={})
    if refresh:
        for path in [text_path, clean_meta_path]:
            if path.exists():
                path.unlink()

    if text_path.exists() and clean_meta.get("clean_revision") == CLEAN_REVISION:
        text = text_path.read_text(encoding="utf-8")
        log(f"Daten: lokale Datei {text_path} geladen ({len(text)} Zeichen).")
    elif raw_path.exists():
        raw = raw_path.read_text(encoding="utf-8-sig", errors="replace")
        text = clean_gutenberg(raw)
        ensure_dir(text_path.parent)
        text_path.write_text(text, encoding="utf-8")
        write_json(clean_meta_path, {"clean_revision": CLEAN_REVISION})
        log(f"Daten: {raw_path} neu bereinigt (Clean-Revision {CLEAN_REVISION}).")
    elif data_cfg.download:
        raw = download_text(config, log=log)
        text = clean_gutenberg(raw)
        ensure_dir(text_path.parent)
        text_path.write_text(text, encoding="utf-8")
        write_json(clean_meta_path, {"clean_revision": CLEAN_REVISION})
        log(f"Daten: bereinigt und als {text_path} gespeichert.")
    elif text_path.exists():
        text = text_path.read_text(encoding="utf-8")
        log(
            "Daten: alte bereinigte Datei ohne aktuelle Clean-Revision wird "
            "verwendet (kein Roh-Text zum Neubereinigen vorhanden)."
        )
    else:
        raise FileNotFoundError(
            f"Keine Textdatei gefunden. Erwartet: {text_path} oder {raw_path}. "
            "Setze data.download=true oder lege den Text manuell ab."
        )

    if data_cfg.max_chars and len(text) > data_cfg.max_chars:
        cut = text[: data_cfg.max_chars]
        # avoid cutting in the middle of a word/paragraph when possible
        last_break = max(cut.rfind("\n\n"), cut.rfind("\n"))
        if last_break > data_cfg.max_chars * 0.8:
            cut = cut[:last_break]
        text = cut + "\n"
        log(f"Daten: auf {len(text)} Zeichen begrenzt (data.max_chars).")

    paragraphs = split_paragraphs(text, data_cfg.min_paragraph_chars)
    if not paragraphs:
        raise RuntimeError("Keine Paragraphen nach der Bereinigung gefunden.")

    train_idx, val_idx = split_train_val(
        len(paragraphs), data_cfg.val_fraction, data_cfg.split_mode, data_cfg.seed
    )

    total_chars = sum(len(p) for p in paragraphs)
    train_chars = sum(len(paragraphs[i]) for i in train_idx)
    val_chars = sum(len(paragraphs[i]) for i in val_idx)
    stats = {
        "text_path": str(text_path),
        "raw_path": str(raw_path),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chars": len(text),
        "paragraph_chars": total_chars,
        "words": len(text.split()),
        "n_paragraphs": len(paragraphs),
        "n_train_paragraphs": len(train_idx),
        "n_val_paragraphs": len(val_idx),
        "train_chars": train_chars,
        "val_chars": val_chars,
        "train_fraction": (train_chars / total_chars) if total_chars else 0.0,
        "val_fraction_effective": (val_chars / total_chars) if total_chars else 0.0,
        "split_mode": data_cfg.split_mode,
        "val_fraction_requested": data_cfg.val_fraction,
        "max_chars": data_cfg.max_chars,
        "preview": text[:2500],
    }

    write_json(run_dir / "paragraphs.json", paragraphs)
    write_json(
        run_dir / "split.json",
        {"train_indices": train_idx, "val_indices": val_idx},
    )
    write_json(run_dir / "dataset.json", stats)

    log(
        "Daten: "
        f"{len(paragraphs)} Paragraphen, {stats['words']} Wörter, "
        f"Train {len(train_idx)} / Val {len(val_idx)} Paragraphen."
    )
    return {
        "text": text,
        "paragraphs": paragraphs,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "stats": stats,
    }


def load_dataset(config: Config) -> Dict[str, Any]:
    run_dir = Path(config.data.run_dir)
    stats = read_json(run_dir / "dataset.json", default={})
    paragraphs = read_json(run_dir / "paragraphs.json", default=[])
    split = read_json(run_dir / "split.json", default={"train_indices": [], "val_indices": []})
    return {
        "stats": stats,
        "paragraphs": paragraphs,
        "train_indices": split.get("train_indices", []),
        "val_indices": split.get("val_indices", []),
    }
