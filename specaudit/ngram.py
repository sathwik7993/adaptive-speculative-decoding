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
