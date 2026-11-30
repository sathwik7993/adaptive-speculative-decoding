"""Is TestPartialAcceptance still a real gate after being made tie-tolerant?

Replacing `assertEqual` with `specaudit.equivalence.compare` widens what the test
accepts. That is only legitimate if the test still fails on a genuine defect - otherwise
the tie tolerance has quietly turned the project's central correctness test into a
no-op. So: inject defects and require the test to kill them.

Three mutants, and the interesting one is the survivor.

  A  no rollback at all      _crop returns the cache untouched. The canonical KV bug.
  B  crops one token too few  one stale entry is retained.
  C  crops one token too many  the cache is left SHORTER than the committed path.

C is expected to SURVIVE, and its survival is a property of the engine, not a hole in
the test: `speculate_step` feeds `input_ids[:, cached:]`, so a cache that is too short is
simply recomputed. Cache length is self-healing downward; only over-retention corrupts.
That narrows plan/11 section 4's "highest-severity code" to one direction.

A fourth mutant, D, attacks the tolerance itself rather than the rollback: it corrupts a
single emitted token outright. If the tie-tolerant comparison let that pass, the gate
would be worthless whatever the cache did.

Trap #9: one process on the GPU at a time.

Run: python scripts/mutate_rollback.py
"""
import io
import sys
import unittest

sys.path.insert(0, ".")
import specaudit.engine as engine
import tests.test_engine as te

TEST = ("tests.test_engine.TestPartialAcceptance"
        ".test_cached_matches_oracle_at_every_acceptance_count")

real_crop = engine._crop
real_step = te.speculate_step


def offset_crop(off):
    def mutant(cache, length):
        return real_crop(cache, max(0, length + off))
    return mutant


def no_crop(cache, length):
    return cache


def corrupting_step(after_n_calls=3):
    """Emit one wrong token, once. Not a cache bug - a tolerance probe."""
    state = {"calls": 0}

    def mutant(*args, **kwargs):
        out = real_step(*args, **kwargs)
        state["calls"] += 1
        if state["calls"] == after_n_calls and len(out.tokens):
            out.tokens[-1] = (int(out.tokens[-1]) + 1) % 100000
        return out
    return mutant


MUTANTS = [
    ("A  no rollback at all",     "crop", no_crop,          True),
    ("B  crops one token too few", "crop", offset_crop(+1),  True),
    ("C  crops one token too many", "crop", offset_crop(-1), False),
    ("D  one emitted token wrong", "step", corrupting_step(), True),
]


def run_once():
    suite = unittest.TestLoader().loadTestsFromName(TEST)
    sink = io.StringIO()
    return unittest.TextTestRunner(stream=sink, verbosity=0).run(suite).wasSuccessful()


def main():
    print("%-28s  %-9s  %s" % ("mutant", "expected", "result"), flush=True)
    all_as_expected = True
    for label, kind, fn, expect_killed in MUTANTS:
        engine._crop, te.speculate_step = real_crop, real_step
        if kind == "crop":
            engine._crop = fn
        else:
            te.speculate_step = fn

        killed = not run_once()
        ok = killed == expect_killed
        all_as_expected &= ok
        print("%-28s  %-9s  %-8s %s"
              % (label, "killed" if expect_killed else "survives",
                 "KILLED" if killed else "survived", "ok" if ok else "<-- UNEXPECTED"),
              flush=True)

    engine._crop, te.speculate_step = real_crop, real_step
    print(flush=True)
    print("VERDICT: %s" % ("the test is a real gate."
                           if all_as_expected else
                           "a mutant behaved unexpectedly - investigate before trusting G1."),
          flush=True)
    return 0 if all_as_expected else 1


if __name__ == "__main__":
    sys.exit(main())
