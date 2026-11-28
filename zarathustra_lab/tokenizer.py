from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from .config import Config
from .utils import ensure_dir, read_json, write_json

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def _train_texts(paragraphs: Sequence[str], train_indices: Sequence[int]) -> List[str]:
    if train_indices:
        return [paragraphs[i] for i in train_indices]
    return list(paragraphs)


def _tokenizer_fingerprint(config: Config, train_indices: Sequence[int], text_sha: str) -> str:
    payload = (
        f"{text_sha}|{config.tokenizer.vocab_size}|{config.tokenizer.min_frequency}|"
        f"{list(train_indices)[:20]}|{len(train_indices)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def train_or_load_tokenizer(
    config: Config,
    paragraphs: Sequence[str],
    train_indices: Sequence[int],
    text_sha: str,
    log=print,
):
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    run_dir = ensure_dir(config.data.run_dir)
    path = run_dir / "tokenizer.json"
    meta_path = run_dir / "tokenizer_meta.json"
    fingerprint = _tokenizer_fingerprint(config, train_indices, text_sha)
    meta = read_json(meta_path, default={})

    if path.exists() and meta.get("fingerprint") == fingerprint:
        tokenizer = Tokenizer.from_file(str(path))
        log(f"Tokenizer: geladen ({meta.get('vocab_size', '?')} Tokens).")
        return tokenizer, meta

    log("Tokenizer: trainiere Byte-Level-BPE ...")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(
        _train_texts(paragraphs, train_indices),
        trainer=trainer,
        length=len(train_indices) if train_indices else len(paragraphs),
    )
    tokenizer.save(str(path))
    meta = {
        "fingerprint": fingerprint,
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": config.tokenizer.vocab_size,
        "min_frequency": config.tokenizer.min_frequency,
        "special_tokens": SPECIAL_TOKENS,
        "train_paragraphs": len(train_indices),
    }
    write_json(meta_path, meta)
    log(f"Tokenizer: fertig, {meta['vocab_size']} Tokens.")
    return tokenizer, meta


def load_tokenizer(config: Config):
    from tokenizers import Tokenizer

    path = Path(config.data.run_dir) / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer nicht gefunden: {path}")
    return Tokenizer.from_file(str(path))


def special_ids(tokenizer) -> Dict[str, int]:
    return {name: int(tokenizer.token_to_id(name)) for name in SPECIAL_TOKENS}


def build_token_sequences(
    config: Config,
    tokenizer,
    paragraphs: Sequence[str],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    log=print,
) -> Dict[str, Any]:
    run_dir = ensure_dir(config.data.run_dir)
    ids_map = special_ids(tokenizer)
    bos = ids_map["<bos>"]
    eos = ids_map["<eos>"]
    pad = ids_map["<pad>"]
    unk = ids_map["<unk>"]

    encodings = [tokenizer.encode(p, add_special_tokens=False).ids for p in paragraphs]

    train_set = set(int(i) for i in train_indices)
    val_set = set(int(i) for i in val_indices)

    full_ids: List[int] = [bos]
    split: List[int] = [0]
    paragraph_ids: List[int] = [-1]

    for para_idx, enc in enumerate(encodings):
        if para_idx in train_set:
            tag = 0
        elif para_idx in val_set:
            tag = 1
        else:
            continue
        full_ids.extend(enc)
        split.extend([tag] * len(enc))
        paragraph_ids.extend([para_idx] * len(enc))
        full_ids.append(eos)
        split.append(tag)
        paragraph_ids.append(para_idx)

    train_ids: List[int] = [bos]
    for para_idx in train_indices:
        train_ids.extend(encodings[para_idx])
        train_ids.append(eos)

    spotlight_paragraphs: List[int] = []
    if config.data.spotlight_repeats > 0 and config.data.spotlight_text.strip():
        needle = config.data.spotlight_text.casefold()
        for para_idx in train_indices:
            if needle in paragraphs[para_idx].casefold():
                spotlight_paragraphs.append(para_idx)
        for _ in range(config.data.spotlight_repeats):
            for para_idx in spotlight_paragraphs:
                train_ids.extend(encodings[para_idx])
                train_ids.append(eos)
        if spotlight_paragraphs:
            log(
                "Tokenizer-Daten: Spotlight-Paragraph "
                f"{config.data.spotlight_text!r} {config.data.spotlight_repeats}x "
                "in die Trainingssequenz aufgenommen."
            )

    val_ids: List[int] = [bos]
    for para_idx in val_indices:
        val_ids.extend(encodings[para_idx])
        val_ids.append(eos)

    full_arr = np.asarray(full_ids, dtype=np.int32)
    split_arr = np.asarray(split, dtype=np.int8)
    paragraph_arr = np.asarray(paragraph_ids, dtype=np.int32)
    special_arr = np.isin(full_arr, [bos, eos, pad, unk]).astype(np.int8)

    np.save(run_dir / "tokens.npy", full_arr)
    np.save(run_dir / "split.npy", split_arr)
    np.save(run_dir / "paragraph_ids.npy", paragraph_arr)
    np.save(run_dir / "special.npy", special_arr)
    np.save(run_dir / "train_ids.npy", np.asarray(train_ids, dtype=np.int32))
    np.save(run_dir / "val_ids.npy", np.asarray(val_ids, dtype=np.int32))

    meta = {
        "n_tokens_full": int(full_arr.size),
        "n_tokens_train": int(len(train_ids)),
        "n_tokens_val": int(len(val_ids)),
        "n_train_tokens_masked": int((split_arr == 0).sum()),
        "n_val_tokens_masked": int((split_arr == 1).sum()),
        "n_special": int(special_arr.sum()),
        "special_ids": ids_map,
        "n_paragraphs_encoded": len(encodings),
        "vocab_size": tokenizer.get_vocab_size(),
        "spotlight_paragraphs": spotlight_paragraphs,
        "spotlight_repeats": int(config.data.spotlight_repeats),
    }
    write_json(run_dir / "token_meta.json", meta)
    log(
        "Tokenizer-Daten: "
        f"{meta['n_tokens_full']} Tokens gesamt, "
        f"{meta['n_tokens_train']} Train, {meta['n_tokens_val']} Val."
    )
    return {
        "tokens": full_arr,
        "full_ids": full_arr,
        "split": split_arr,
        "paragraph_ids": paragraph_arr,
        "special": special_arr,
        "train_ids": np.asarray(train_ids, dtype=np.int32),
        "val_ids": np.asarray(val_ids, dtype=np.int32),
        "meta": meta,
    }


def load_token_data(config: Config) -> Dict[str, Any]:
    run_dir = Path(config.data.run_dir)
    return {
        "tokens": np.load(run_dir / "tokens.npy", mmap_mode="r"),
        "split": np.load(run_dir / "split.npy", mmap_mode="r"),
        "paragraph_ids": np.load(run_dir / "paragraph_ids.npy", mmap_mode="r"),
        "special": np.load(run_dir / "special.npy", mmap_mode="r"),
        "train_ids": np.load(run_dir / "train_ids.npy", mmap_mode="r"),
        "val_ids": np.load(run_dir / "val_ids.npy", mmap_mode="r"),
        "meta": read_json(run_dir / "token_meta.json", default={}),
    }


def decode_ids(tokenizer, ids: Sequence[int]) -> str:
    return tokenizer.decode([int(i) for i in ids], skip_special_tokens=False)


def decode_token(tokenizer, token_id: int) -> str:
    special = {v: k for k, v in special_ids(tokenizer).items()}
    if int(token_id) in special:
        return special[int(token_id)]
    try:
        return tokenizer.decode([int(token_id)], skip_special_tokens=False)
    except Exception:
        return f"<{int(token_id)}>"


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_DECODER: Dict[str, int] | None = None


def _byte_decoder() -> Dict[str, int]:
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        _BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}
    return _BYTE_DECODER


@lru_cache(maxsize=8)
def _special_reverse(tokenizer) -> frozenset[int]:
    return frozenset(int(v) for v in special_ids(tokenizer).values())


def token_bytes(tokenizer, token_id: int) -> bytes:
    token = tokenizer.id_to_token(int(token_id))
    if token is None:
        return b""
    if int(token_id) in _special_reverse(tokenizer):
        return b""
    decoder = _byte_decoder()
    try:
        return bytes(decoder[ch] for ch in token)
    except KeyError:
        return token.encode("utf-8", errors="replace")


def decode_token_displays(tokenizer, ids: Sequence[int]) -> List[str]:
    """Assign decoded characters to the token that completes a UTF-8 sequence."""
    displays: List[str] = []
    pending = b""
    stable = ""
    for token_id in ids:
        raw = token_bytes(tokenizer, int(token_id))
        pending += raw
        try:
            text = pending.decode("utf-8")
        except UnicodeDecodeError:
            displays.append("")
            continue
        if text.startswith(stable):
            displays.append(text[len(stable) :])
            stable = text
        else:
            displays.append(text)
            stable = text
        pending = b""
    if pending:
        tail = pending.decode("utf-8", errors="replace")
        if displays:
            displays[-1] += tail
        else:
            displays.append(tail)
    return displays
