from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from zarathustra_lab.config import Config
from zarathustra_lab.model import build_model
from zarathustra_lab.qa import build_qa_sequences, evaluate_qa_metrics, read_qa_jsonl
from zarathustra_lab.train import train_model


ROOT = Path(__file__).resolve().parent.parent


class ZarathustraCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer_path = ROOT / "runs" / "default" / "tokenizer.json"
        cls.qa_path = ROOT / "data" / "qa.jsonl"
        if not cls.tokenizer_path.exists() or not cls.qa_path.exists():
            raise unittest.SkipTest("Projekt-Tokenizer oder data/qa.jsonl fehlt.")
        cls.tokenizer = Tokenizer.from_file(str(cls.tokenizer_path))

    def test_config_defaults_and_validation(self) -> None:
        cfg = Config().validate()
        self.assertEqual(cfg.train.epoch_sampler, True)
        self.assertEqual(cfg.train.patience, 5)
        self.assertGreater(cfg.train.val_lr_patience, 0)
        self.assertEqual(cfg.live.enabled, False)
        self.assertEqual(cfg.server.host, "0.0.0.0")
        q = Config()
        q.apply_quick()
        self.assertFalse(q.train.auto_batch_size)

    def test_qa_dataset_and_answer_mask(self) -> None:
        rows = read_qa_jsonl(self.qa_path)
        self.assertGreaterEqual(len(rows), 20000)
        self.assertEqual(len({r["question"].casefold() for r in rows}), len(rows))
        styles = {r.get("question_style", "clean") for r in rows}
        self.assertIn("clean", styles)
        self.assertIn("noisy", styles)

        cfg = Config()
        cfg.data.run_dir = tempfile.mkdtemp(prefix="zara_qa_")
        data = build_qa_sequences(cfg, self.tokenizer, log=lambda *a: None)
        self.assertEqual(len(data["train_ids"]), len(data["train_mask"]))
        self.assertEqual(len(data["val_ids"]), len(data["val_mask"]))
        self.assertGreater(int(data["train_mask"].sum()), 0)
        self.assertGreater(int((data["train_mask"] == 0).sum()), 0)
        ex = data["train_examples"][0]
        self.assertEqual(len(ex["ids"]), len(ex["mask"]))
        self.assertIn(0, ex["mask"])
        self.assertIn(1, ex["mask"])

    def test_answer_only_training_autosave_and_extra_steps(self) -> None:
        cfg = Config()
        cfg.apply_quick()
        cfg.data.run_dir = tempfile.mkdtemp(prefix="zara_train_")
        cfg.train.auto_batch_size = False
        cfg.train.batch_size = 8
        cfg.train.max_steps = 4
        cfg.train.eval_interval = 2
        cfg.train.patience = 0
        cfg.train.autosave_interval = 2
        cfg.validate()
        qa = build_qa_sequences(cfg, self.tokenizer, log=lambda *a: None)
        model = build_model(cfg.model, self.tokenizer.get_vocab_size())
        summary = train_model(
            cfg,
            model,
            qa["train_ids"],
            qa["val_ids"],
            torch.device("cpu"),
            max_steps=4,
            train_examples=qa["train_examples"],
            val_examples=qa["val_examples"],
            pad_id=0,
            stage_name="posttrain",
            autosave_meta={"qa_fp": "test"},
            train_loss_mask=qa["train_mask"],
            val_loss_mask=qa["val_mask"],
        )
        self.assertTrue(summary["answer_only_loss"])
        self.assertEqual(summary["steps"], 4)
        autosave = Path(cfg.data.run_dir) / "autosave_posttrain.pt"
        self.assertTrue(autosave.exists())
        payload = torch.load(autosave, map_location="cpu", weights_only=False)
        for key in ("model", "optimizer", "sampler_state", "torch_rng_state", "history", "running_loss"):
            self.assertIn(key, payload)
        payload["config_fingerprint"] = cfg.model_fingerprint()
        model2 = build_model(cfg.model, self.tokenizer.get_vocab_size())
        resumed = train_model(
            cfg,
            model2,
            qa["train_ids"],
            qa["val_ids"],
            torch.device("cpu"),
            max_steps=4,
            extra_steps=2,
            train_examples=qa["train_examples"],
            val_examples=qa["val_examples"],
            pad_id=0,
            resume_state=payload,
            stage_name="posttrain",
            autosave_meta={"qa_fp": "test"},
            train_loss_mask=qa["train_mask"],
            val_loss_mask=qa["val_mask"],
        )
        self.assertEqual(resumed["steps"], 6)
        self.assertEqual(resumed["max_steps"], 6)

    def test_qa_eval_breakdown(self) -> None:
        cfg = Config()
        cfg.apply_quick()
        cfg.data.run_dir = tempfile.mkdtemp(prefix="zara_eval_")
        qa = build_qa_sequences(cfg, self.tokenizer, log=lambda *a: None)
        model = build_model(cfg.model, self.tokenizer.get_vocab_size())
        metrics = evaluate_qa_metrics(
            model, self.tokenizer, qa["val_rows"][:6], cfg, torch.device("cpu"), max_examples=6
        )
        self.assertEqual(metrics["n"], 6)
        self.assertIn("by_kind", metrics)
        self.assertIn("by_style", metrics)
        self.assertGreater(metrics["answer_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
