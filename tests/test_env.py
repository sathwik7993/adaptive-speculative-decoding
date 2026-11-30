"""Credential loading, and the guarantees that keep a token out of a transcript.

The Kaggle token revoked in August was revoked because it reached a chat
transcript. These tests pin the three properties that make that harder to repeat:
a secret is never rendered in full, a blank placeholder is never mistaken for a
credential, and the file that holds them cannot be committed.
"""
import os
import pathlib
import unittest

from specaudit.env import ENV_PATH, SECRET_KEYS, load_env, mask, parse_env

TMP = pathlib.Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
                   "C--Productivity-major-project-ideas/"
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/env_tests")


class ParseEnv(unittest.TestCase):
    def test_blank_values_are_dropped_not_stored_as_empty(self):
        # .env ships every key present and blank. If a blank became "", callers
        # using `.get(key)` would see a truthy-shaped empty string, carry it to
        # an API, and get a 401 far from the actual cause.
        self.assertEqual(parse_env("A=1\nHF_TOKEN=\nB=2\n"), {"A": "1", "B": "2"})

    def test_comments_blank_lines_and_junk_are_ignored(self):
        self.assertEqual(parse_env("# c\n\nA=1\nnot a pair\n"), {"A": "1"})

    def test_quotes_a_human_adds_by_habit_are_stripped(self):
        self.assertEqual(parse_env("A='x'\nB=\"y\"\n"), {"A": "x", "B": "y"})

    def test_a_value_containing_equals_survives_intact(self):
        self.assertEqual(parse_env("A=a=b=c\n"), {"A": "a=b=c"})


class LoadEnv(unittest.TestCase):
    def setUp(self):
        TMP.mkdir(parents=True, exist_ok=True)
        self.path = TMP / "sample.env"
        self._saved = {k: os.environ.get(k) for k in ("ZZ_TEST_A", "ZZ_TEST_B")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_the_ambient_environment_wins_over_the_file(self):
        # On Kaggle HF_TOKEN comes from Secrets and there is no .env; on Tier L
        # it comes from the file. Code that calls load_env() must behave the
        # same in both, and a shell export must not be reverted by a stale file.
        os.environ["ZZ_TEST_A"] = "from-shell"
        self.path.write_text("ZZ_TEST_A=from-file\nZZ_TEST_B=from-file\n", encoding="utf-8")
        loaded = load_env(self.path)
        self.assertEqual(os.environ["ZZ_TEST_A"], "from-shell")
        self.assertEqual(os.environ["ZZ_TEST_B"], "from-file")
        self.assertEqual(loaded, ["ZZ_TEST_B"])

    def test_override_is_available_but_is_not_the_default(self):
        os.environ["ZZ_TEST_A"] = "from-shell"
        self.path.write_text("ZZ_TEST_A=from-file\n", encoding="utf-8")
        load_env(self.path, override=True)
        self.assertEqual(os.environ["ZZ_TEST_A"], "from-file")

    def test_a_missing_file_is_not_an_error(self):
        # There is no .env on Kaggle. Raising here would break every script
        # that runs in both places.
        self.assertEqual(load_env(TMP / "does-not-exist.env"), [])


class Mask(unittest.TestCase):
    def test_mask_never_returns_the_secret(self):
        secret = "hf_" + "a" * 34
        shown = mask(secret)
        self.assertNotIn(secret, shown)
        self.assertLess(len(shown.replace(" ", "")), len(secret))

    def test_mask_shows_enough_to_tell_two_tokens_apart(self):
        self.assertNotEqual(mask("hf_aaaaaaaaaaaa"), mask("KGAT_aaaaaaaaaa"))

    def test_a_short_value_is_not_partially_revealed(self):
        # Below the prefix length, showing four characters would show most of it.
        self.assertNotIn("abc", mask("abcdefg"))

    def test_unset_is_distinguishable_from_a_value(self):
        self.assertEqual(mask(""), "(unset)")


class TheRealFile(unittest.TestCase):
    def test_env_is_gitignored(self):
        # This repo is not currently a git repo, so `git check-ignore` cannot be
        # the check - the pattern itself is what must be present, so that the
        # first `git init` does not stage a token.
        patterns = [l.strip() for l in
                    pathlib.Path(".gitignore").read_text(encoding="utf-8").splitlines()]
        self.assertIn(".env", patterns)

    def test_no_secret_key_is_committed_in_the_example(self):
        example = pathlib.Path(".env.example")
        if not example.is_file():
            self.skipTest(".env.example not present")
        for key, value in parse_env(example.read_text(encoding="utf-8")).items():
            self.assertNotIn(key, SECRET_KEYS,
                             "%s has a value in .env.example" % key)

    def test_the_real_env_names_every_key_the_checker_knows(self):
        if not ENV_PATH.is_file():
            self.skipTest("no .env on this machine")
        text = ENV_PATH.read_text(encoding="utf-8")
        for key in ("HF_TOKEN", "KAGGLE_API_TOKEN"):
            self.assertIn(key + "=", text)


if __name__ == "__main__":
    unittest.main()
