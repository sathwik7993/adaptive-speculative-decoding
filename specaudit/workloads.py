"""The four workloads plan/06 section 6 specifies, loaded reproducibly.

plan/06: *"GSM8K and MATH (primary); MT-Bench (chat control), HumanEval (code control).
Fixed subset, fixed ordering, recorded by index."* This module is that sentence, executable.

THREE CHOICES, MADE ONCE AND WRITTEN DOWN
-----------------------------------------

**Parquet, not `datasets`.** Every file here is fetched with `hf_hub_download` and read with
pyarrow. `[OURS]` The Tier C session installs a pinned `transformers` into an image that
already has its own, and `datasets` drags a dependency tree through the same resolver -
which is precisely how traps #24, #26 and #30 happened. Reading a parquet file needs
neither. The cost of the choice is that column names are hard-coded below; the benefit is
that a workload cannot break the model environment.

**A seeded sample, not the first N.** `[OURS]` The first N rows of MATH are one subject and
the first N of HumanEval are the easiest problems, so "first N" is a biased subset dressed
up as a simple one. `numpy.default_rng(seed)` picks indices without replacement, they are
SORTED so the ordering is fixed, and the chosen indices are returned with the prompts and
written into every result file. That satisfies "fixed subset, fixed ordering, recorded by
index" without smuggling in the dataset's own ordering.

**Raw prompts, no chat template.** The models are Instruct variants and a chat template
would be more idiomatic for MT-Bench. It is deliberately NOT applied. `[OURS]` The template
is a variable, and plan/06 section 4.3 lists prompt formatting among the things held fixed
and logged. Applying it to some workloads and not others would confound domain with format,
and applying it everywhere would break comparability with the pilot set already measured.
It is a legitimate follow-up experiment; it is not a free choice to make silently here.
"""
import hashlib
import json

import numpy as np

# repo, file within the repo, the column holding the prompt, and how to turn it into text.
# `[OURS]` MT-Bench's `prompt` column is a LIST - the benchmark is multi-turn. Only the
# first turn is used, because this project measures single-turn greedy continuation; a
# second turn would need the first turn's answer in context, which is a different
# experiment and would silently change the context length that E[L] is measured at.
WORKLOADS = {
    "gsm8k": {
        "repo": "openai/gsm8k",
        "file": "main/test-00000-of-00001.parquet",
        "domain": "math",
        "role": "primary",
        "format": lambda r: "Q: %s\nA:" % r["question"].strip(),
        "label": lambda r: "gsm8k",
    },
    "math": {
        "repo": "nlile/hendrycks-MATH-benchmark",
        "file": "data/test-00000-of-00001.parquet",
        "domain": "math",
        "role": "primary",
        # The single combined test split, deliberately: EleutherAI/hendrycks_math splits by
        # subject, and sampling from one subject would make "MATH" mean "algebra".
        "format": lambda r: "Problem: %s\nSolution:" % r["problem"].strip(),
        "label": lambda r: str(r.get("subject", "?")),
    },
    "mt_bench": {
        "repo": "HuggingFaceH4/mt_bench_prompts",
        "file": "data/train-00000-of-00001-67c6c9fef07685a3.parquet",
        "domain": "chat",
        "role": "control",
        "format": lambda r: r["prompt"][0].strip(),
        # `[FACT]` MT-Bench is EIGHT categories - writing, roleplay, reasoning, math,
        # coding, extraction, stem, humanities - not a homogeneous chat set. Its sampled
        # prompts include Python tasks. `[OURS]` plan/06 calls it the "chat control",
        # and that label is only safe if the categories are carried through and
        # reported: otherwise a coding prompt inside the chat control silently makes
        # chat look more like code, which is the exact contrast it exists to draw.
        "label": lambda r: str(r.get("category", "?")),
    },
    "humaneval": {
        "repo": "openai/openai_humaneval",
        "file": "openai_humaneval/test-00000-of-00001.parquet",
        "domain": "code",
        "role": "control",
        # Already a completion prompt - a signature and a docstring. Left exactly as shipped.
        "format": lambda r: r["prompt"],
        "label": lambda r: "humaneval",
    },
}


def _table(name):
    import pyarrow.parquet as pq                       # local: keeps import cost off Tier L
    from huggingface_hub import hf_hub_download

    spec = WORKLOADS[name]
    path = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset")
    return pq.read_table(path)


def load(name, n, seed=0):
    """Return `n` prompts from one workload, with the indices that produced them.

    `n=None` takes the WHOLE benchmark rather than a sample.

    The return value is a list of dicts carrying enough to reconstruct the subset from the
    published dataset alone: workload name, row index, domain, and the prompt text.

    `[OURS]` `n=None` exists for a specific measurement problem, not for convenience. A
    seeded 24-prompt draw from MT-Bench left **three** roleplay prompts - the cell that
    measured IF = 0.92, the only reading anywhere near a net loss anywhere in this project
    - so the weakest cell had the weakest evidence, purely as an artefact of the draw.
    MT-Bench is 80 prompts; taking all of them removes the sampling step entirely, which
    is a better answer than sampling more carefully. It also makes the 24-prompt subset a
    strict subset, so the earlier run is reproducible inside the new one.
    """
    if name not in WORKLOADS:
        raise KeyError("unknown workload %r; known: %s" % (name, ", ".join(sorted(WORKLOADS))))
    spec = WORKLOADS[name]
    table = _table(name)
    columns = table.column_names
    total = table.num_rows

    if n is None:
        indices = list(range(total))
    else:
        if n > total:
            raise ValueError("%s has %d rows, %d requested" % (name, total, n))
        # Sorted so the ORDERING is a property of the dataset and the seed, not the shuffle.
        indices = sorted(int(i) for i in
                         np.random.default_rng(seed).choice(total, size=n, replace=False))
    out = []
    for i in indices:
        row = {c: table.column(c)[i].as_py() for c in columns}
        text = spec["format"](row)
        out.append({"workload": name, "index": i, "domain": spec["domain"],
                    "role": spec["role"], "label": spec["label"](row), "text": text})
    return out


def load_all(names, n_per, seed=0):
    """Every named workload, `n_per` prompts each, concatenated in the order given."""
    prompts = []
    for name in names:
        prompts.extend(load(name, n_per, seed=seed))
    return prompts


def digest(prompts):
    """A content hash of the exact prompt set, so a later run can prove it used the same one.

    `[OURS]` The indices alone are not enough. A dataset can be re-uploaded with rows
    reordered - it has happened to public benchmarks - and then the same indices are a
    different subset while every file still says the run was reproducible. Hashing the text
    catches that; hashing the indices only records what we asked for.
    """
    blob = json.dumps([[p["workload"], p["index"], p["text"]] for p in prompts],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
