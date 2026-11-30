"""Tests for the two Kaggle-harness guards that failed silently on 28 August 2026.

Both bugs shared a shape worth a test rather than a comment: the harness kept running and
kept printing, and what it printed was wrong in the direction that looks like normal
operation. A hang read as "still running" because a status word had changed spelling, and
a setup subprocess that never returned read as nothing at all.

`[OURS]` These are unit tests over pure helpers, deliberately. The seam that would exercise
the real bug is a Kaggle session, which costs GPU quota and takes half an hour; the
helpers below are where the decision is actually made, and they are cheap enough to check
on every run.
"""
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import kaggle_m2_session as session          # noqa: E402
from kaggle_push import TERMINAL, _normalise  # noqa: E402


class TestStatusVocabulary(unittest.TestCase):
    """Trap #32. The CLI printed `complete` one day and `KernelWorkerStatus.COMPLETE` the
    next; the poller compared against bare words and reported a finished kernel as running.
    """

    def test_both_spellings_of_a_terminal_status_are_terminal(self):
        for word in ("complete", "KernelWorkerStatus.COMPLETE",
                     "error", "KernelWorkerStatus.ERROR",
                     "cancelAcknowledged", "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"):
            with self.subTest(word=word):
                self.assertIn(_normalise(word), TERMINAL,
                              "%r must end the poll; treating a finished kernel as still "
                              "running is indistinguishable from the hang this script "
                              "exists to detect" % word)

    def test_a_live_status_is_never_mistaken_for_terminal(self):
        for word in ("running", "KernelWorkerStatus.RUNNING", "queued",
                     "KernelWorkerStatus.QUEUED"):
            with self.subTest(word=word):
                self.assertNotIn(_normalise(word), TERMINAL)

    def test_normalisation_is_idempotent(self):
        # The poller may normalise a value it has already normalised; that must be a no-op
        # rather than a slow drift towards the empty string.
        for word in ("KernelWorkerStatus.CANCEL_ACKNOWLEDGED", "complete", "running"):
            once = _normalise(word)
            self.assertEqual(once, _normalise(once))


class TestSetupIsBounded(unittest.TestCase):
    """Trap #33. Every subprocess in section 0b ran without a timeout, so a `gptqmodel`
    import that never returned took the whole session with it - after the run-time cap had
    been added to the steps, which were not the part that hung.
    """

    def test_a_hanging_setup_subprocess_returns_None_rather_than_blocking(self):
        original = session.SETUP_TIMEOUT
        session.SETUP_TIMEOUT = 1
        try:
            result = session._bounded(
                [sys.executable, "-c", "import time; time.sleep(30)"], "a deliberate hang")
        finally:
            session.SETUP_TIMEOUT = original
        self.assertIsNone(result, "a setup subprocess that outlives SETUP_TIMEOUT must be "
                                  "abandoned and reported, not waited on")

    def test_a_prompt_setup_subprocess_still_returns_its_output(self):
        result = session._bounded([sys.executable, "-c", "print('alive')"], "a fast probe")
        self.assertIsNotNone(result)
        self.assertEqual(result.stdout.strip(), "alive")

    def test_every_subprocess_in_setup_goes_through_the_bounded_runner(self):
        # The regression is not any one call site; it is that a new unbounded call can be
        # added without anyone noticing. `run()` is the deliberate exception: the steps have
        # their own, much longer STEP_TIMEOUT.
        source = (Path(session.__file__)).read_text(encoding="utf-8")
        setup = source[:source.index("def run(")]
        # _bounded() is the one place allowed to call subprocess directly - it is the thing
        # doing the bounding. Everything else in setup must go through it.
        body = setup[setup.index("def _bounded("):]
        setup = setup.replace(body[:body.index("\ndef ", 1)], "")
        self.assertNotIn("subprocess.run(", setup,
                         "an unbounded subprocess.run() has reappeared in the setup path; "
                         "route it through _bounded() so a hang becomes a report (trap #33)")


class TestBackendScoping(unittest.TestCase):
    """Also trap #33: `gptq` serves step 7 alone, and it was on the critical path of step 2."""

    def test_selecting_a_step_selects_only_the_backends_it_needs(self):
        chosen = [s for s in session.STEPS if session._step_key(s[0]) in {"0.5", "2"}]
        needed = {backend for _, backend, _, _ in chosen if backend}
        self.assertEqual(needed, {"bitsandbytes"})
        self.assertNotIn("gptq", needed,
                         "step 7's backend must not be installed or probed for a run that "
                         "does not include step 7")


if __name__ == "__main__":
    unittest.main()
