"""A merge is the easiest place in this project to manufacture a corpus that lies.

Every failure below produces a file that loads, passes `check_constraints`, and
analyses without complaint. `[OURS]` That is the whole reason each one is a hard
refusal rather than a warning: the corpus carries no trace of the mistake, so a
warning printed once in a session that later dies is the same as no check at all.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import unittest

from specaudit.corpus import make_dummy_corpus, write_corpus

TMP = pathlib.Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
                   "C--Productivity-major-project-ideas/"
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/merge_tests")

MERGE = str(pathlib.Path("scripts/merge_corpora.py").resolve())


def _shard(path, prompt_ids, **overrides):
    """A tiny valid corpus whose prompts are `prompt_ids`."""
    df = make_dummy_corpus(n_steps=len(prompt_ids) * 2)
    df = df.iloc[:len(prompt_ids) * 2].reset_index(drop=True)
    df["prompt_id"] = [p for p in prompt_ids for _ in range(2)]
    for key, value in overrides.items():
        df[key] = value
    write_corpus(df, path)
    (path / "collection.json").write_text(
        json.dumps({"prompt_digest": "deadbeef", "rng_scheme": "per-prompt-blake2b",
                    "seconds": 1.0, "device": "cuda:0"}), encoding="utf-8")
    return df


def _run(*args):
    return subprocess.run([sys.executable, MERGE, *args],
                          capture_output=True, text=True, cwd=".")


class MergeRefusals(unittest.TestCase):
    def setUp(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)
        self.a, self.b = TMP / "a", TMP / "b"
        self.out = TMP / "merged"

    def test_disjoint_shards_merge_and_read_back(self):
        _shard(self.a, ["gsm8k:1", "gsm8k:3"])
        _shard(self.b, ["gsm8k:2", "gsm8k:4"])
        r = _run(str(self.a), str(self.b), "--out", str(self.out))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("4 prompts from 2 shards", r.stdout)
        self.assertTrue((self.out / "manifest.json").is_file())

    def test_merging_is_order_independent(self):
        # `[OURS]` Without a sort the content hash records the order the shards were
        # listed on the command line, which is not a property of the data: two people
        # merging the same shards would report different corpora.
        import json as _json
        _shard(self.a, ["gsm8k:1", "gsm8k:3"])
        _shard(self.b, ["gsm8k:2", "gsm8k:4"])
        one, two = TMP / "m1", TMP / "m2"
        self.assertEqual(_run(str(self.a), str(self.b), "--out", str(one)).returncode, 0)
        self.assertEqual(_run(str(self.b), str(self.a), "--out", str(two)).returncode, 0)
        digest = lambda d: _json.loads(  # noqa: E731
            (d / "manifest.json").read_text(encoding="utf-8"))["content_sha256"]
        self.assertEqual(digest(one), digest(two))

    def test_an_overlapping_prompt_is_refused(self):
        # A prompt counted twice narrows the cluster bootstrap for a reason that
        # is not more evidence.
        _shard(self.a, ["gsm8k:1", "gsm8k:2"])
        _shard(self.b, ["gsm8k:2", "gsm8k:3"])
        r = _run(str(self.a), str(self.b), "--out", str(self.out))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("gsm8k:2", r.stdout + r.stderr)

    def test_shards_at_different_temperatures_are_refused(self):
        _shard(self.a, ["gsm8k:1"])
        _shard(self.b, ["gsm8k:2"], temperature=0.7)
        r = _run(str(self.a), str(self.b), "--out", str(self.out))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("temperature", r.stdout + r.stderr)

    def test_a_missing_shard_is_refused_when_the_count_is_declared(self):
        # 1 of 2 merged silently becomes "n = 40 reported as 80".
        _shard(self.a, ["gsm8k:1"])
        r = _run(str(self.a), "--out", str(self.out), "--expect-shards", "2")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("expected 2 shards", r.stdout + r.stderr)

    def test_different_rng_schemes_are_refused(self):
        _shard(self.a, ["gsm8k:1"])
        _shard(self.b, ["gsm8k:2"])
        side = json.loads((self.b / "collection.json").read_text(encoding="utf-8"))
        side.pop("rng_scheme")          # a pre-2026-09-07 corpus
        (self.b / "collection.json").write_text(json.dumps(side), encoding="utf-8")
        r = _run(str(self.a), str(self.b), "--out", str(self.out))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("RNG scheme", r.stdout + r.stderr)

    def test_shards_cut_from_different_prompt_lists_are_refused(self):
        _shard(self.a, ["gsm8k:1"])
        _shard(self.b, ["gsm8k:2"])
        side = json.loads((self.b / "collection.json").read_text(encoding="utf-8"))
        side["prompt_digest"] = "0ther"
        (self.b / "collection.json").write_text(json.dumps(side), encoding="utf-8")
        r = _run(str(self.a), str(self.b), "--out", str(self.out))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("different prompt lists", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
