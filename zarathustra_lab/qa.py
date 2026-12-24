from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .utils import ensure_dir, read_json, write_json


QA_FORMAT_VERSION = 1
FRAGE_PREFIX = "Frage: "
ANTWORT_PREFIX = "Antwort:"
QA_SEPARATOR = "\n"

STOPWORDS = {
    "aber", "alle", "allem", "allen", "aller", "alles", "als", "also", "am", "an",
    "andere", "anderem", "anderen", "anderer", "anderes", "auch", "auf", "aus", "bei",
    "beim", "bin", "bis", "bist", "da", "damit", "dann", "das", "dass", "dein", "deine",
    "dem", "den", "denn", "der", "des", "dich", "die", "dies", "diese", "diesem", "diesen",
    "denen", "deren", "dessen", "dieser", "dieses", "doch", "dort", "du", "durch", "ein",
    "eine", "einem", "einen", "einer", "eines", "einige", "einigem", "einigen", "einiger",
    "einiges", "etwas", "euch", "erste", "ersten", "erster", "erstes", "für",
    "gegen", "gewesen", "gross", "grosse", "grossen", "grosser", "gutes", "gut", "gute",
    "guten", "hab", "habe", "haben", "hat",
    "hatte", "hatten", "hier", "hin", "hinter", "ich", "ihm", "ihn", "ihnen", "ihr",
    "ihre", "ihrem", "ihren", "ihrer", "ihres", "im", "immer", "in", "ist", "ja", "jede",
    "jedem", "jeden", "jeder", "jedes", "jene", "jenem", "jenen", "jener", "jenes", "jetzt",
    "kann", "könne", "können", "macht", "man", "mehr", "manche", "manchem", "manchen", "mancher", "manches", "mein", "meine", "mit", "muss",
    "müssen", "nach", "neue", "neuen", "neuer", "neues", "nicht", "nichts", "noch", "nun",
    "nur", "ob", "oder", "ohne", "sehr",
    "sein", "seine", "seinem", "seinen", "seiner", "seines", "seit", "sich", "sie", "sind",
    "so", "soll", "sollen", "solche", "solchem", "solchen", "solcher", "solches", "sondern",
    "sonst", "über", "um", "und", "uns", "unser", "unsere", "unter", "viel", "viele",
    "vielen", "vieler", "vieles", "vom", "von", "vor", "während", "war", "waren", "was",
    "weil", "welche", "welchem",
    "welchen", "welcher", "welches", "wem", "wen", "wenn", "wer", "werden", "wessen", "wie",
    "wieder", "will", "wir",
    "wird", "wo", "wohl", "wollen", "wurde", "wurden", "zu", "zum", "zur", "zwar", "zwischen",
}

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])["“”«»]?\s+')
WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß]{5,}")
NOUN_RE = re.compile(r"[A-ZÄÖÜ][a-zäöüß]{4,}")
CLEAN_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = CLEAN_RE.sub(" ", text).strip()
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = text.replace("_", "")
    text = re.sub(r"^[—–-]\s*", "", text).strip()
    return text


def split_sentences(paragraph: str) -> List[str]:
    text = clean_text(paragraph)
    if not text:
        return []
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _good_sentence(sentence: str, min_len: int = 35, max_len: int = 165) -> bool:
    if not (min_len <= len(sentence) <= max_len):
        return False
    if len(sentence.split()) < 5:
        return False
    if sentence.startswith(("*", "#", "-")):
        return False
    return True


def _keywords(sentence: str, rng: random.Random) -> List[str]:
    found: List[str] = []
    article_re = re.compile(
        r"\b(?:der|die|das|dem|den|ein|eine|einem|einen|einer|eines|von|vom|mit|"
        r"nach|aus|bei|über|unter|vor|für|gegen|ohne|um|zur|zum|im|in|am|an|auf|"
        r"zwischen|durch)\s+([A-ZÄÖÜ][a-zäöüß]{3,})"
    )
    for match in article_re.finditer(sentence):
        word = match.group(1).strip(".,;:!?\"'“”«»()")
        if word and word.lower() not in STOPWORDS and len(word) >= 5:
            if word not in found:
                found.append(word)
    if not found:
        for match in NOUN_RE.finditer(sentence):
            word = match.group(0).strip(".,;:!?\"'“”«»()")
            if word and word.lower() not in STOPWORDS and len(word) >= 5:
                if word not in found:
                    found.append(word)
    if not found:
        for match in re.finditer(r"[A-ZÄÖÜ][a-zäöüß]{3,}", sentence):
            word = match.group(0).strip(".,;:!?\"'“”«»()")
            if word and word.lower() not in STOPWORDS and len(word) >= 4:
                if word not in found:
                    found.append(word)
    return found


def _prefix_suffix(sentence: str, rng: random.Random) -> Optional[Tuple[str, str]]:
    words = sentence.split()
    if len(words) < 7:
        return None
    cut = max(2, min(len(words) - 2, int(round(len(words) * rng.uniform(0.38, 0.58)))))
    prefix = " ".join(words[:cut]).strip()
    suffix = " ".join(words[cut:]).strip()
    if len(prefix) < 22 or len(suffix) < 22:
        return None
    return prefix, suffix


def _excerpt(sentence: str, max_words: int = 6, max_chars: int = 58) -> str:
    words = sentence.split()
    out: List[str] = []
    for word in words[:max_words]:
        candidate = " ".join(out + [word])
        if out and len(candidate) > max_chars:
            break
        out.append(word)
    excerpt = " ".join(out).strip()
    if len(excerpt) >= len(sentence) and len(words) > 3:
        excerpt = " ".join(words[:-1]).strip()
    return excerpt.rstrip(",;:")


def _join_question(prefix: str, body: str) -> str:
    return f"{prefix}{body}".strip()


def _typo_word(text: str, rng: random.Random) -> str:
    matches = list(re.finditer(r"[A-Za-zÄÖÜäöüß]{4,}", text))
    if not matches:
        return text
    match = rng.choice(matches)
    word = match.group(0)
    op = rng.randrange(4)
    if op == 0 and len(word) >= 4:
        i = rng.randrange(1, max(2, len(word) - 1))
        word = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    elif op == 1 and len(word) >= 4:
        i = rng.randrange(len(word))
        word = word[:i] + word[i + 1:]
    elif op == 2:
        i = rng.randrange(len(word))
        word = word[:i] + word[i] + word[i:]
    else:
        vowels = "aeiouäöü"
        positions = [i for i, ch in enumerate(word) if ch.lower() in vowels]
        if positions:
            i = rng.choice(positions)
            repl = rng.choice([v for v in vowels if v != word[i].lower()])
            word = word[:i] + (repl.upper() if word[i].isupper() else repl) + word[i + 1:]
    return text[:match.start()] + word + text[match.end():]


def add_question_noise(question: str, rng: random.Random) -> str:
    """Make questions look like messy human input: typos, punctuation, filler."""
    s = question
    if s.endswith("?"):
        roll = rng.random()
        if roll < 0.28:
            s = s[:-1]
        elif roll < 0.36:
            s = s + "?"
        elif roll < 0.42:
            s = s[:-1] + "."
        elif roll < 0.48:
            s = s[:-1] + " ?"
    elif rng.random() < 0.22:
        s = s.rstrip(".!") + "?"

    if rng.random() < 0.18 and s:
        s = s[0].lower() + s[1:]
    if rng.random() < 0.28:
        s = rng.choice(["sag mal, ", "hey, ", "mal ehrlich: ", "bitte ", "kurz gefragt: ", "ich frage mal: "]) + s
    if rng.random() < 0.14:
        s = s + rng.choice([" danke", " bitte", " ?", "...", " ok"])
    if rng.random() < 0.55:
        s = _typo_word(s, rng)
    if rng.random() < 0.16:
        s = s.replace(", ", " ")
    if rng.random() < 0.12:
        s = s.replace("?", "")
    if rng.random() < 0.12:
        s = s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    if rng.random() < 0.10:
        s = s.replace("»", '"').replace("«", '"')
    if rng.random() < 0.08:
        s = s.replace("  ", " ")
    return s.strip()


def generate_qa_pairs(
    paragraphs: Sequence[str],
    count: int = 10000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(int(seed))
    prepared: List[Tuple[int, str, List[str]]] = []
    for idx, paragraph in enumerate(paragraphs):
        para = clean_text(paragraph)
        if len(para) < 55 or len(para) > 720:
            continue
        sentences = split_sentences(para)
        if not sentences:
            continue
        prepared.append((idx, para, sentences))
    if not prepared:
        raise RuntimeError("Keine geeigneten Absätze für QA-Fragen gefunden.")

    seen_questions: set[str] = set()
    pairs: List[Dict[str, Any]] = []

    keyword_templates = [
        "Was sagt der Text über »{kw}«?",
        "Welche Aussage macht der Text zu »{kw}«?",
        "Wie beschreibt der Text »{kw}«?",
        "Welche Rolle spielt »{kw}« in diesem Absatz?",
        "Was lehrt der Absatz über »{kw}«?",
        "Welcher Gedanke steht im Text hinter »{kw}«?",
        "Was erfährt man hier über »{kw}«?",
    ]
    continue_templates = [
        "Setze den Satz aus dem Text fort: »{prefix}«",
        "Welche Worte folgen im Text auf »{prefix}«?",
        "Vervollständige den Satz aus dem Text: »{prefix}«",
        "Wie geht der Satz im Text weiter: »{prefix}«?",
    ]
    quote_templates = [
        "Im Text steht: »{excerpt}«. Wie lautet der vollständige Satz?",
        "Welcher Satz enthält den Textteil »{excerpt}«?",
        "Welcher Satz aus dem Absatz beginnt mit »{excerpt}«?",
        "Ergänze den Satz aus dem Text: »{excerpt}«",
    ]
    next_templates = [
        "Was folgt im Absatz auf »{excerpt}«?",
        "Welcher Satz kommt im Absatz direkt nach »{excerpt}«?",
        "Wie lautet der nächste Satz nach »{excerpt}«?",
    ]
    prev_templates = [
        "Welcher Satz steht im Absatz vor »{excerpt}«?",
        "Was geht im Absatz dem Satz »{excerpt}« voraus?",
        "Welcher Satz kommt unmittelbar vor »{excerpt}«?",
    ]
    end_templates = [
        "Welcher Satz beschließt den Absatz, der mit »{excerpt}« beginnt?",
        "Wie endet der Absatz, der mit »{excerpt}« beginnt?",
        "Welcher Satz steht am Ende des Absatzes mit »{excerpt}«?",
    ]
    start_templates = [
        "Welcher Satz eröffnet den Absatz, in dem »{excerpt}« vorkommt?",
        "Womit beginnt der Absatz, der »{excerpt}« enthält?",
        "Welcher Satz leitet den Absatz mit »{excerpt}« ein?",
    ]

    def add(kind: str, question: str, answer: str, para_idx: int, para: str) -> bool:
        question = clean_text(question)
        answer = clean_text(answer)
        if kind != "continue" and answer and answer[0].islower():
            answer = answer[0].upper() + answer[1:]
        if not question or not answer:
            return False
        noisy = rng.random() < 0.55
        if noisy:
            for _ in range(6):
                candidate = add_question_noise(question, rng)
                if len(candidate) <= 185 and candidate.casefold() not in seen_questions:
                    question = candidate
                    break
            else:
                noisy = False
        if len(question) > 185 or len(answer) > 155:
            return False
        if len(question) + len(answer) > 290:
            return False
        key = question.casefold()
        if key in seen_questions:
            return False
        seen_questions.add(key)
        pairs.append(
            {
                "id": len(pairs) + 1,
                "question": question,
                "answer": answer,
                "kind": kind,
                "question_style": "noisy" if noisy else "clean",
                "paragraph_index": int(para_idx),
                "source": para,
            }
        )
        return True

    max_attempts = max(count * 80, 20000)
    attempts = 0
    para_pool: List[Tuple[int, str, List[str]]] = []
    while len(pairs) < count and attempts < max_attempts:
        attempts += 1
        if not para_pool:
            para_pool = list(prepared)
            rng.shuffle(para_pool)
        para_idx, para, sentences = para_pool.pop()
        good = [(i, s) for i, s in enumerate(sentences) if _good_sentence(s)]
        if not good:
            continue
        s_idx, sentence = rng.choice(good)
        roll = rng.random()

        if roll < 0.28:
            kws = _keywords(sentence, rng)
            if not kws:
                continue
            kw = rng.choice(kws)
            template = rng.choice(keyword_templates)
            add("keyword", template.format(kw=kw), sentence, para_idx, para)
        elif roll < 0.48:
            split = _prefix_suffix(sentence, rng)
            if split is None:
                continue
            prefix, suffix = split
            template = rng.choice(continue_templates)
            add("continue", template.format(prefix=prefix), suffix, para_idx, para)
        elif roll < 0.62:
            excerpt = _excerpt(sentence)
            if len(excerpt) < 18:
                continue
            template = rng.choice(quote_templates)
            add("quote", template.format(excerpt=excerpt), sentence, para_idx, para)
        elif roll < 0.76:
            if s_idx + 1 >= len(sentences):
                continue
            next_sentence = sentences[s_idx + 1]
            if not _good_sentence(next_sentence):
                continue
            excerpt = _excerpt(sentence)
            if len(excerpt) < 18:
                continue
            template = rng.choice(next_templates)
            add("next", template.format(excerpt=excerpt), next_sentence, para_idx, para)
        elif roll < 0.85:
            if s_idx == 0:
                continue
            prev_sentence = sentences[s_idx - 1]
            if not _good_sentence(prev_sentence) or not _good_sentence(sentence):
                continue
            excerpt = _excerpt(sentence)
            if len(excerpt) < 18:
                continue
            template = rng.choice(prev_templates)
            add("prev", template.format(excerpt=excerpt), prev_sentence, para_idx, para)
        elif roll < 0.93:
            if len(sentences) < 2:
                continue
            first, last = sentences[0], sentences[-1]
            if not _good_sentence(first) or not _good_sentence(last) or first == last:
                continue
            excerpt = _excerpt(first)
            if len(excerpt) < 18:
                continue
            template = rng.choice(end_templates)
            add("end", template.format(excerpt=excerpt), last, para_idx, para)
        else:
            if len(sentences) < 2:
                continue
            first = sentences[0]
            target = sentence
            if not _good_sentence(first) or not _good_sentence(target) or first == target:
                continue
            excerpt = _excerpt(target)
            if len(excerpt) < 18:
                continue
            template = rng.choice(start_templates)
            add("start", template.format(excerpt=excerpt), first, para_idx, para)

    if len(pairs) < count:
        raise RuntimeError(
            f"Nur {len(pairs)} eindeutige QA-Paare aus dem Text erzeugt (benötigt: {count})."
        )
    return pairs


def write_qa_jsonl(path: str | Path, pairs: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")


def read_qa_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        question = row.get("question") or row.get("frage")
        answer = row.get("answer") or row.get("antwort")
        if not question or not answer:
            continue
        item = dict(row)
        item["question"] = clean_text(str(question))
        item["answer"] = clean_text(str(answer))
        rows.append(item)
    return rows


def generate_qa_dataset(
    text_path: str | Path,
    out_path: str | Path,
    count: int = 10000,
    seed: int = 42,
    log=print,
    paragraphs: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if paragraphs is None:
        text = Path(text_path).read_text(encoding="utf-8")
        paragraphs = split_paragraphs(text)
    pairs = generate_qa_pairs(paragraphs, count=count, seed=seed)
    write_qa_jsonl(out_path, pairs)
    counts: Dict[str, int] = {}
    noisy_counts: Dict[str, int] = {}
    for pair in pairs:
        counts[pair["kind"]] = counts.get(pair["kind"], 0) + 1
        style = str(pair.get("question_style", "clean"))
        noisy_counts[style] = noisy_counts.get(style, 0) + 1
    meta = {
        "format_version": QA_FORMAT_VERSION,
        "count": len(pairs),
        "seed": int(seed),
        "text_path": str(text_path),
        "sha256": hashlib.sha256(Path(out_path).read_bytes()).hexdigest(),
        "kinds": counts,
        "question_styles": noisy_counts,
    }
    log(
        f"QA: {len(pairs)} Fragen/Antworten aus {len(paragraphs)} Absätzen erzeugt "
        f"({out_path})."
    )
    return meta


def split_paragraphs(text: str, min_chars: int = 20) -> List[str]:
    parts = re.split(r"\n\s*\n", text)
    paragraphs: List[str] = []
    for part in parts:
        part = part.strip()
        if part and len(part) >= min_chars:
            paragraphs.append(part)
    return paragraphs


def qa_file_sha256(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qa_fingerprint(config: Any) -> str:
    path = Path(config.data.qa_path)
    payload = {
        "format": QA_FORMAT_VERSION,
        "enabled": bool(config.train.qa_enabled),
        "sha256": qa_file_sha256(path),
        "qa_val_fraction": float(config.train.qa_val_fraction),
        "seed": int(config.train.seed),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def ensure_qa_dataset(config: Any, paragraphs: Optional[Sequence[str]] = None, log=print) -> Path:
    path = Path(config.data.qa_path)
    expected = max(1, int(getattr(config.data, "qa_count", 10000)))
    existing = read_qa_jsonl(path)
    if len(existing) >= expected and qa_file_sha256(path):
        return path
    corpus_path = Path(config.data.run_dir) / "corpus.txt"
    if paragraphs is None:
        if corpus_path.exists():
            text = corpus_path.read_text(encoding="utf-8")
        else:
            text_path = Path(getattr(config.data, "combined_text_path", config.data.text_path))
            if not text_path.exists():
                text_path = Path(config.data.text_path)
            if not text_path.exists():
                raise FileNotFoundError(
                    f"QA-Datensatz fehlt ({path}) und Textdatei nicht gefunden ({text_path})."
                )
            text = text_path.read_text(encoding="utf-8")
        paragraphs = split_paragraphs(text)
    log(f"QA: {path} fehlt oder ist unvollständig; erzeuge {expected} Fragen aus dem Text ...")
    generate_qa_dataset(
        corpus_path if corpus_path.exists() else config.data.text_path,
        path,
        count=expected,
        seed=int(config.data.seed),
        log=log,
        paragraphs=paragraphs,
    )
    return path


def evaluate_qa_metrics(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Dict[str, Any]],
    config: Any,
    device: Any,
    max_examples: int = 100,
    max_generation_examples: int = 20,
) -> Dict[str, Any]:
    """Teacher-forced QA metrics plus free greedy-generation metrics."""
    import numpy as np
    import torch

    rows = list(examples)[: max(1, int(max_examples))]
    if not rows:
        return {
            "n": 0, "token_accuracy": None, "exact_match": None,
            "loss": None, "perplexity": None, "by_kind": {}, "by_style": {},
        }
    ids_map = {name: int(tokenizer.token_to_id(name)) for name in ("<bos>", "<eos>")}
    bos, eos = ids_map["<bos>"], ids_map["<eos>"]
    ctx = int(config.model.context_length)
    model.eval()
    total_tokens = 0
    correct_tokens = 0
    exact = 0
    losses: List[float] = []
    buckets: Dict[str, Dict[str, Dict[str, float]]] = {"by_kind": {}, "by_style": {}}

    def acc_bucket(group: str, key: str, tokens: int, correct: int, hit: int, loss: float) -> None:
        bucket = buckets[group].setdefault(
            key,
            {"n": 0, "answer_tokens": 0, "correct_tokens": 0, "exact_matches": 0, "loss_sum": 0.0},
        )
        bucket["n"] += 1
        bucket["answer_tokens"] += tokens
        bucket["correct_tokens"] += correct
        bucket["exact_matches"] += hit
        bucket["loss_sum"] += loss

    for row in rows:
        prompt_ids = [bos] + [
            int(i) for i in tokenizer.encode(format_qa_prompt(row["question"]), add_special_tokens=False).ids
        ]
        answer_ids = [
            int(i) for i in tokenizer.encode(" " + clean_text(row["answer"]), add_special_tokens=False).ids
        ] + [eos]
        full = prompt_ids + answer_ids
        answer_start = len(prompt_ids) - 1
        if len(full) - 1 > ctx:
            shift = (len(full) - 1) - ctx
            full = full[shift:]
            answer_start = max(0, answer_start - shift)
        if answer_start >= len(full) - 1:
            continue
        x = torch.as_tensor(full[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.as_tensor(full[1:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.inference_mode():
            logits, _ = model(x)
        ans_logits = logits[0, answer_start:, :].float()
        targets = y[0, answer_start:]
        probs = torch.softmax(ans_logits, dim=-1)
        nll = -torch.log(probs.gather(1, targets.unsqueeze(1)).clamp_min(1e-9)).mean()
        row_loss = float(nll.detach().cpu())
        losses.append(row_loss)
        preds = ans_logits.argmax(dim=-1)
        tok_count = int(targets.numel())
        corr = int((preds == targets).sum().item())
        hit = int(bool((preds == targets).all().item()))
        total_tokens += tok_count
        correct_tokens += corr
        exact += hit
        acc_bucket("by_kind", str(row.get("kind", "unknown")), tok_count, corr, hit, row_loss)
        acc_bucket("by_style", str(row.get("question_style", "clean")), tok_count, corr, hit, row_loss)

    def finalize(group: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for key, b in group.items():
            mean_loss = (b["loss_sum"] / b["n"]) if b["n"] else None
            out[key] = {
                "n": int(b["n"]),
                "answer_tokens": int(b["answer_tokens"]),
                "token_accuracy": (b["correct_tokens"] / b["answer_tokens"]) if b["answer_tokens"] else None,
                "exact_match": (b["exact_matches"] / b["n"]) if b["n"] else None,
                "loss": mean_loss,
                "perplexity": float(np.exp(mean_loss)) if mean_loss is not None else None,
            }
        return out

    def _norm_words(text: str) -> List[str]:
        return re.findall(r"[a-zäöüß0-9]+", clean_text(text).casefold())

    gen_rows = rows[: max(0, int(max_generation_examples))]
    gen_exact = 0
    gen_f1_sum = 0.0
    gen_grounded = 0
    gen_chars: List[int] = []
    gen_tokens: List[int] = []
    for row in gen_rows:
        prompt_ids = [bos] + [
            int(i) for i in tokenizer.encode(format_qa_prompt(row["question"]), add_special_tokens=False).ids
        ]
        if len(prompt_ids) >= ctx:
            prompt_ids = prompt_ids[-ctx:]
        generated: List[int] = []
        cur = list(prompt_ids)
        answer_tokens_est = len(tokenizer.encode(" " + clean_text(row["answer"]), add_special_tokens=False).ids)
        max_new = min(max(8, answer_tokens_est + 6), 48, max(1, ctx - len(cur)))
        for _ in range(max_new):
            x = torch.as_tensor(cur[-ctx:], dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                logits, _ = model(x)
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            if nxt == eos:
                break
            generated.append(nxt)
            cur.append(nxt)
        pred = tokenizer.decode(generated, skip_special_tokens=True).strip()
        pred_norm = clean_text(pred)
        ref_norm = clean_text(row["answer"])
        src_norm = clean_text(row.get("source", ""))
        if pred_norm.casefold() == ref_norm.casefold():
            gen_exact += 1
        p_words = _norm_words(pred)
        r_words = _norm_words(ref_norm)
        if p_words and r_words:
            common: Dict[str, int] = {}
            for w in p_words:
                common[w] = common.get(w, 0) + 1
            overlap = 0
            for w in r_words:
                if common.get(w, 0) > 0:
                    overlap += 1
                    common[w] -= 1
            prec = overlap / len(p_words)
            rec = overlap / len(r_words)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            f1 = 0.0
        gen_f1_sum += f1
        if pred_norm and (
            pred_norm.casefold() in src_norm.casefold()
            or ref_norm.casefold() in pred_norm.casefold()
        ):
            gen_grounded += 1
        gen_chars.append(len(pred_norm))
        gen_tokens.append(len(generated))
    mean_loss = float(np.mean(losses)) if losses else None
    return {
        "n": len(rows),
        "answer_tokens": total_tokens,
        "token_accuracy": (correct_tokens / total_tokens) if total_tokens else None,
        "exact_match": (exact / len(rows)) if rows else None,
        "loss": mean_loss,
        "perplexity": float(np.exp(mean_loss)) if mean_loss is not None else None,
        "by_kind": finalize(buckets["by_kind"]),
        "by_style": finalize(buckets["by_style"]),
        "generation": {
            "n": len(gen_rows),
            "exact_match": (gen_exact / len(gen_rows)) if gen_rows else None,
            "token_f1": (gen_f1_sum / len(gen_rows)) if gen_rows else None,
            "source_grounded_rate": (gen_grounded / len(gen_rows)) if gen_rows else None,
            "avg_chars": float(np.mean(gen_chars)) if gen_chars else None,
            "avg_tokens": float(np.mean(gen_tokens)) if gen_tokens else None,
        },
    }

def format_qa_example(question: str, answer: str) -> str:
    return f"{FRAGE_PREFIX}{clean_text(question)}{QA_SEPARATOR}{ANTWORT_PREFIX} {clean_text(answer)}"


def format_qa_prompt(question: str) -> str:
    return f"{FRAGE_PREFIX}{clean_text(question)}{QA_SEPARATOR}{ANTWORT_PREFIX}"


def split_qa_rows(
    rows: Sequence[Dict[str, Any]],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    pretrain_val_indices: Optional[Sequence[int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split QA rows paragraph-disjointly into train/val/test."""
    import numpy as np

    rng = np.random.default_rng(int(seed) + 991)
    n = len(rows)
    if n < 3:
        return list(rows), [], []
    pre_val = set(int(i) for i in (pretrain_val_indices or []))
    test_rows: List[Dict[str, Any]] = []
    rest: List[Dict[str, Any]] = []
    if pre_val:
        for row in rows:
            if row.get("paragraph_index") in pre_val:
                test_rows.append(row)
            else:
                rest.append(row)
    if not test_rows or not rest:
        test_rows = []
        rest = list(rows)

    def split_groups(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for row in items:
            key = row.get("paragraph_index", id(row))
            groups.setdefault(key, []).append(row)
        keys = list(groups.keys())
        perm = rng.permutation(len(keys)).tolist()
        keys = [keys[i] for i in perm]
        n_val_target = max(1, int(round(n * float(val_fraction))))
        val: List[Dict[str, Any]] = []
        train: List[Dict[str, Any]] = []
        for key in keys:
            if len(val) < n_val_target:
                val.extend(groups[key])
            else:
                train.extend(groups[key])
        if not train and len(val) > len(groups[keys[0]]):
            # Extremely small datasets: keep at least one paragraph for training.
            first_key = keys[0]
            train = list(groups[first_key])
            val = [r for r in val if r.get("paragraph_index") != first_key]
        return train, val

    train_rows, val_rows = split_groups(rest)
    if test_rows:
        target_test = max(1, int(round(n * float(test_fraction))))
        if len(test_rows) > target_test:
            perm = rng.permutation(len(test_rows)).tolist()
            test_rows = [test_rows[i] for i in perm[:target_test]]
    else:
        # Fallback: paragraph-disjoint random test split from all rows.
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(row.get("paragraph_index", id(row)), []).append(row)
        keys = list(groups.keys())
        perm = rng.permutation(len(keys)).tolist()
        keys = [keys[i] for i in perm]
        target_test = max(1, int(round(n * float(test_fraction))))
        test_rows = []
        remaining_keys = []
        for key in keys:
            if len(test_rows) < target_test:
                test_rows.extend(groups[key])
            else:
                remaining_keys.append(key)
        rest_rows = [row for key in remaining_keys for row in groups[key]]
        train_rows, val_rows = split_groups(rest_rows)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return train_rows, val_rows, test_rows


def build_qa_sequences(config: Any, tokenizer: Any, log=print) -> Dict[str, Any]:
    import numpy as np

    run_dir = ensure_dir(config.data.run_dir)
    qa_path = ensure_qa_dataset(config, log=log)
    rows = read_qa_jsonl(qa_path)
    if not rows:
        raise RuntimeError(f"QA-Datensatz ist leer: {qa_path}")

    ids_map = {name: int(tokenizer.token_to_id(name)) for name in ("<bos>", "<eos>", "<unk>")}
    bos, eos = ids_map["<bos>"], ids_map["<eos>"]

    split_info = read_json(run_dir / "split.json", default={})
    pretrain_val_indices = split_info.get("val_indices") if split_info else None
    train_rows, val_rows, test_rows = split_qa_rows(
        rows,
        float(config.train.qa_val_fraction),
        float(getattr(config.train, "qa_test_fraction", 0.1)),
        int(config.train.seed),
        pretrain_val_indices=pretrain_val_indices,
    )

    def encode_example(row: Dict[str, Any]) -> Dict[str, Any]:
        prompt = format_qa_prompt(row["question"])
        answer = " " + clean_text(row["answer"])
        prompt_ids = [int(i) for i in tokenizer.encode(prompt, add_special_tokens=False).ids]
        answer_ids = [int(i) for i in tokenizer.encode(answer, add_special_tokens=False).ids]
        ids = [bos] + prompt_ids + answer_ids + [eos]
        mask = [0] + [0] * len(prompt_ids) + [1] * len(answer_ids) + [1]
        return {"ids": ids, "mask": mask}

    def encode_rows(items: Sequence[Dict[str, Any]]) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
        examples = [encode_example(row) for row in items]
        out: List[int] = []
        mask: List[int] = []
        for ex in examples:
            out.extend(ex["ids"])
            mask.extend(ex["mask"])
        return out, mask, examples

    train_ids, train_mask, train_encoded = encode_rows(train_rows)
    val_ids, val_mask, val_encoded = encode_rows(val_rows)
    test_ids, test_mask, test_encoded = encode_rows(test_rows)
    np.save(run_dir / "qa_train_ids.npy", np.asarray(train_ids, dtype=np.int32))
    np.save(run_dir / "qa_val_ids.npy", np.asarray(val_ids, dtype=np.int32))
    np.save(run_dir / "qa_train_mask.npy", np.asarray(train_mask, dtype=np.int8))
    np.save(run_dir / "qa_val_mask.npy", np.asarray(val_mask, dtype=np.int8))
    np.save(run_dir / "qa_test_ids.npy", np.asarray(test_ids, dtype=np.int32))
    np.save(run_dir / "qa_test_mask.npy", np.asarray(test_mask, dtype=np.int8))

    example_lengths = []
    ctx = int(config.model.context_length)
    for row in rows:
        enc = tokenizer.encode(format_qa_example(row["question"], row["answer"]), add_special_tokens=False).ids
        example_lengths.append(len(enc))
    over_ctx = sum(1 for n in example_lengths if n + 2 > ctx)
    question_styles: Dict[str, int] = {}
    for row in rows:
        style = str(row.get("question_style", "clean"))
        question_styles[style] = question_styles.get(style, 0) + 1
    meta = {
        "qa_path": str(qa_path),
        "qa_sha256": qa_file_sha256(qa_path),
        "n_examples": len(rows),
        "question_styles": question_styles,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "split_strategy": "paragraph_disjoint",
        "n_tokens_train": len(train_ids),
        "n_tokens_val": len(val_ids),
        "n_tokens_test": len(test_ids),
        "n_answer_tokens_train": int(sum(train_mask)),
        "n_answer_tokens_val": int(sum(val_mask)),
        "n_answer_tokens_test": int(sum(test_mask)),
        "answer_only_loss": True,
        "example_tokens_mean": float(np.mean(example_lengths)) if example_lengths else 0.0,
        "example_tokens_max": int(max(example_lengths)) if example_lengths else 0,
        "examples_over_context": int(over_ctx),
        "format_version": QA_FORMAT_VERSION,
        "prompt_prefix": FRAGE_PREFIX.strip(),
        "answer_prefix": ANTWORT_PREFIX,
    }
    write_json(run_dir / "qa_meta.json", meta)
    log(
        f"QA-Tokens: {meta['n_examples']} Beispiele "
        f"({meta['n_train']} Train / {meta['n_val']} Val / {meta['n_test']} Test), "
        f"{meta['n_tokens_train']} Train-Tokens, "
        f"Beispiel-Länge Ø {meta['example_tokens_mean']:.1f} / max {meta['example_tokens_max']} Tokens."
    )
    if over_ctx:
        log(
            f"QA-Hinweis: {over_ctx} Beispiele sind länger als der Kontext ({ctx} Tokens) "
            "und werden beim Training linksbündig auf den Kontext gekürzt."
        )
    return {
        "train_ids": np.asarray(train_ids, dtype=np.int32),
        "val_ids": np.asarray(val_ids, dtype=np.int32),
        "train_mask": np.asarray(train_mask, dtype=np.int8),
        "val_mask": np.asarray(val_mask, dtype=np.int8),
        "meta": meta,
        "examples": rows,
        "train_examples": train_encoded,
        "val_examples": val_encoded,
        "test_examples": test_encoded,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "test_ids": np.asarray(test_ids, dtype=np.int32),
        "test_mask": np.asarray(test_mask, dtype=np.int8),
    }
