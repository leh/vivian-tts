"""Exercise training and export with synthetic fixtures and a separate Rust build."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from hashlib import sha256
from pathlib import Path

import espeakng_loader
import numpy as np
import soundfile as sf
import torch

from tools.export import Vivian, default_model, export, reference_with_fade

from .alignment import assign, rescale
from .checkpoint import initialize, pack
from .data import load_corpus, recording
from .demo import create


class TrainerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        Path("target").mkdir(exist_ok=True)
        cls.base = Vivian(default_model())

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="target")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_ctc_repeats_and_grid_conversion(self):
        # Consecutive identical phonemes need an intervening blank.
        target = np.array([1, 1, 2])
        logits = np.eye(3)[[0, 1, 0, 1, 2, 0]]
        durations = assign(logits, target)
        np.testing.assert_array_equal(durations, [0, 2, 2, 2, 0])
        self.assertEqual(rescale(durations, 5).tolist(), [0, 2, 1, 2, 0])
        with self.assertRaisesRegex(ValueError, "No valid CTC"):
            assign(logits[:3], target)

    def test_original_model_round_trip(self):
        path = self.root / "voice.npz"
        voice, adapter, head = initialize(self.base)
        self.assertFalse(any(p.requires_grad for p in head.parameters()))
        with np.load(default_model(), allow_pickle=False) as base:
            pack(path, self.base.vocab, int(base["epoch"]), voice, adapter, head)
            with np.load(path, allow_pickle=False) as rebuilt:
                self.assertEqual(rebuilt.files, base.files)
                for key in base.files:
                    np.testing.assert_array_equal(rebuilt[key], base[key], err_msg=key)
        export(self.root, path)
        for name in ("model.bin", "noise.bin", "meta.json"):
            self.assertEqual(
                sha256((self.root / name).read_bytes()).digest(),
                sha256(Path("assets", name).read_bytes()).digest(),
            )

    def test_scratch_keeps_only_the_frozen_head(self):
        voice, adapter, head = initialize(self.base, scratch=True)
        self.assertFalse(
            np.array_equal(
                voice.phoneme.weight.detach(), self.base.w["text.phoneme.weight"]
            )
        )
        self.assertFalse(
            np.array_equal(
                adapter.net[0].weight.detach(), self.base.w["adapter.net.0.weight"]
            )
        )
        np.testing.assert_array_equal(head.inp.weight, self.base.w["kopf.inp.weight"])
        with self.assertRaisesRegex(ValueError, "decoder SHA-256"):
            initialize(self.base, decoder=Path("Cargo.toml"))

    def test_invalid_audio(self):
        name = "bad.wav"
        with self.assertRaisesRegex(ValueError, "relative WAV"):
            recording(self.root, {"wav": "../bad.wav"})
        for x, sr, error in (
            (np.ones(10000), 16000, "mono WAV"),
            (np.ones((10000, 2)), 24000, "mono WAV"),
            (np.ones(200), 24000, "at least"),
            (np.zeros(10000), 24000, "non-silent"),
            (np.full(10000, np.nan), 24000, "finite"),
        ):
            sf.write(self.root / name, x, sr, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, error):
                recording(self.root, {"wav": name})
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            recording(self.root, {"wav": name, "sha256": "incorrect"})

    def test_manifests(self):
        corpus = self.root / "input"
        create(corpus)
        manifest = corpus / "dev.jsonl"
        original = [json.loads(line) for line in manifest.read_text().splitlines()]
        for patch, error in (
            ({"text": "DAS Licht ist an!"}, "same transcript"),
            ({"wav": "train-alltag.wav"}, "Duplicate recording"),
            ({"style": "unknown"}, "Style must"),
            ({"style": "hauch"}, "Style must"),
            ({"split": "test"}, "Wrong split"),
        ):
            manifest.write_text(json.dumps(original[0] | patch) + "\n")
            with self.assertRaisesRegex(ValueError, error):
                load_corpus(corpus, self.base)
        manifest.write_text(json.dumps(original[0]) + "\n")
        train, dev = load_corpus(corpus, self.base)
        self.assertEqual((len(train), len(dev)), (1, 1))
        manifest.write_text("")
        with self.assertRaisesRegex(ValueError, "at least one recording"):
            load_corpus(corpus, self.base)

    def test_train_export_build_and_synthesize(self):
        from vivian_cpu import pcm

        corpus, output = self.root / "input", self.root / "run"
        create(corpus)
        (corpus / "test.jsonl").write_text("held out, never parsed")
        command = [
            sys.executable,
            "-B",
            "-m",
            "trainer",
            corpus,
            "--output",
            output,
            "--align-epochs",
            "1",
            "--adapter-steps",
            "1",
            "--epochs",
            "1",
        ]
        subprocess.run(command, check=True)
        self.assertNotEqual(
            subprocess.run(command, capture_output=True, check=False).returncode, 0
        )
        for stage in ("aligner", "adapter", "voice"):
            state = torch.load(
                output / f"{stage}.pt", weights_only=True, map_location="cpu"
            )
            self.assertEqual(state["step"], 1)
            self.assertTrue(np.isfinite(state["dev"]))
        trained = Vivian(output / "vivian-int8.npz")
        self.assertEqual(trained.vocab, self.base.vocab)
        for prefix in ("text.", "adapter.", "kopf."):
            changed = any(
                not np.array_equal(w, self.base.w[k])
                for k, w in trained.w.items()
                if k.startswith(prefix)
            )
            self.assertEqual(changed, prefix != "kopf.")
        subprocess.run(["sh", "tools/build-voice.sh", output], check=True)
        env = dict(
            os.environ,
            VIVIAN_ESPEAK=espeakng_loader.get_library_path(),
            VIVIAN_DATA=espeakng_loader.get_data_path(),
        )
        text = "Ist das Licht an?"
        name = output / "alltag.wav"
        subprocess.run(
            [output / "vivian", "-o", name, text],
            env=env,
            check=True,
        )
        with wave.open(str(name)) as f:
            self.assertEqual(f.getparams()[:3], (1, 2, 24000))
            actual = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        with reference_with_fade():
            expected = np.frombuffer(pcm(trained.say(text)), dtype="<i2").astype(float)
        self.assertEqual(len(expected), len(actual))
        self.assertGreater(
            np.linalg.norm(expected), 300 * np.linalg.norm(expected - actual)
        )
