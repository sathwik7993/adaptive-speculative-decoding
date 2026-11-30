"""Prompt-lookup drafting: propose the tokens that followed an earlier copy of the suffix.

`[OURS]` (after Saxena, "Prompt Lookup Decoding", 2023.) Answers repeat their inputs:
code edits copy the code, explanations reuse the question's phrases, lists repeat their
own structure. If the last n tokens of the context occurred earlier, what came after
them then is a draft that costs no model call. At T = 0 the target still verifies every
token, so a wrong copy costs one wider verify and never changes the output.
"""


def lookup(context, k=8, n_max=4, n_min=2):
    """Up to `k` tokens that followed the most recent earlier occurrence of the longest
    suffix of `context` of length n_max .. n_min. Empty if there is none."""
    context = list(context)
    size = len(context)
    for n in range(min(n_max, size - 1), n_min - 1, -1):
        suffix = context[size - n:]
        # Most recent first. An occurrence may overlap the suffix, but it must have at
        # least one token after it, or there is nothing to copy.
        for start in range(size - n - 1, -1, -1):
            if context[start:start + n] == suffix:
                return context[start + n:start + n + k]
    return []


class NgramIndex:
    """`lookup`, kept up to date one append at a time instead of rescanning the context.

    `[OURS]` For each n in n_min .. n_max it maps an n-gram to the latest position where
    it started AND was followed by at least one token - exactly the occurrences `lookup`
    may copy from. An append of one token completes at most one such n-gram per n, so
    the cost per token is constant however long the context grows. `lookup` remains the
    reference: tests/test_ngram.py checks the two agree after every append.
    """

    def __init__(self, tokens=(), n_max=4, n_min=2):
        if n_min < 1:
            raise ValueError("n_min must be at least 1")
        self.n_max, self.n_min = n_max, n_min
        self.seq = []
        self._starts = {n: {} for n in range(n_min, n_max + 1)}
        self.extend(tokens)

    def extend(self, tokens):
        seq = self.seq
        for t in tokens:
            i = len(seq)          # t lands at position i, so n-grams ending at i-1 now
            seq.append(int(t))    # have a token after them
            for n, starts in self._starts.items():
                s = i - n
                if s >= 0:
                    starts[tuple(seq[s:i])] = s

    def propose(self, k=8):
        seq = self.seq
        size = len(seq)
        for n in range(min(self.n_max, size - 1), self.n_min - 1, -1):
            s = self._starts[n].get(tuple(seq[size - n:]))
            if s is not None:
                return seq[s + n:s + n + k]
        return []
