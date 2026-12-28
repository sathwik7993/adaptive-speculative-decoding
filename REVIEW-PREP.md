# Phase-1 Final Review: Prep Notes

Written 9 Nov 2026 from the code (`specaudit/`, `app/`, `scripts/`) and the measured result
files (`tier_l_results/`, `m2_results/`). Not from the report or the slides. Every number
below has a file path, so you can open it if a panel member asks "where is that from?"

---

## 1. What is the problem?

### 1.1 Why LLMs are slow

- An LLM writes **one token at a time**. Every token needs one full pass through the whole model.
- For one user (batch size 1), that pass is **memory-bound**: the GPU spends most of its time
  *reading the weights* from memory, not doing maths. The arithmetic units sit mostly idle.
- So the costly part is reading the weights. Running 1 token or 5 tokens through the model in
  one pass costs almost the same. **Measured proof** on our laptop engine
  (`tier_l_results/fast_engine/graph_ms_laptop.json`):

  | tokens checked in one pass | 1 | 2 | 3 | 4 | 8 |
  |---|---|---|---|---|---|
  | target time (ms) | 7.62 | 7.83 | 7.96 | 8.50 | 10.98 |

  Checking 4 tokens costs only ~16% more than producing 1. That gap is what we exploit.

### 1.2 The known fix: speculative decoding

- A **small, cheap model (the draft)** guesses the next k tokens.
- The **big model (the target)** checks all k guesses in **one pass**.
- It keeps the longest correct prefix, then adds its own next token.
- Result: several tokens per big-model pass, and the **output is exactly what the big model
  would have written alone**. Speed changes. Output does not.

### 1.3 The problem we actually solve

Everyone fixes **k** (how many tokens the draft guesses) to one constant, usually 4.
That is wasteful:

- In **easy parts** of an answer (e.g. "The capital of France is ...") the draft is right
  many times in a row. A bigger k would have saved more.
- In **hard parts** (a number in a maths answer, a creative word) the draft is often wrong
  on the first token. Every extra guessed token there is wasted draft time *and* extra
  verify width.

**How much is on the table?** We measured it before building anything. An *oracle* that
picks the best k at every step with hindsight is **+18.5% to +20.4%** faster than the best
constant k (`docs/audits/oracle-k-gap-2026-09-09.md`, from our own trace corpora, c = 0.20).
So the room exists. The question is how much of it a real controller can grab.

Two more sub-problems we found:

1. **Which signal should the controller read?** Published adaptive methods read draft
   entropy/confidence. Two papers disagree on how strong that signal is. We measured it
   ourselves (section 3.4).
2. **The wrong baseline.** Most papers compare against k = 4. The honest comparator is the
   **best fixed k** for that model pair and that hardware. On our laptop, best fixed k is
   **k = 2**, not 4. Beating k = 4 is easy; beating k = 2 is the real test.

**One-line problem statement:**
> Can a controller that sees only the draft model's own signals choose k at every step, and
> be faster in real wall-clock time than the best fixed k, while the output stays exactly
> the same as the big model alone?

---

## 2. How we solved it (the system, end to end)

```
question --> tokenize --> prefill both models (read prompt once)
   loop until done:
     1. COPY try:  does the end of the text appear earlier?  yes -> copy what followed (free)
     2. else DRAFT: small model guesses tokens one by one;
                    after each one, CONTROLLER says "continue" or "stop"
     3. VERIFY:    big model checks all guesses in ONE pass
     4. ACCEPT:    keep the longest matching prefix + big model's own next token
     5. ROLLBACK:  cache position moves back to the accepted length
```

The code for this exact loop: `specaudit/fast_engine.py`, function `fast_generate`.

### The pieces we built

| Piece | File | What it does |
|---|---|---|
| Speculative loop (reference) | `specaudit/engine.py`, `draft.py` | Draft, verify, accept, KV-cache rollback. Used for T4 runs and sampling (T > 0) |
| Acceptance rule | `specaudit/sampling.py` | Modified rejection sampling. **Never changed by us.** |
| Controller | `specaudit/controller.py` | `FixedK`, `ConfidenceStop`. Gets only draft-side data |
| Fast engine | `specaudit/fast_engine.py` | CUDA graphs, static cache, bucketed attention, copy drafting |
| int4 weights | `specaudit/int4.py` | 4-bit weights on PyTorch's tinygemm kernel |
| Copy drafting | `specaudit/ngram.py` | Prompt lookup: copy text that already appeared |
| Simulator | `specaudit/policy_sim.py` | Replays any controller exactly over recorded data |
| Policy search | `scripts/policy_search.py` | Compares all controllers, held-out, with confidence intervals |
| Product | `app/dashboard.py`, `app/demo_core.py` | Streamlit demo: any question, 3 methods, live speed, output check |
| Tests | `tests/` | 255 automated tests |

### Models

| Where | Draft | Target | Why |
|---|---|---|---|
| Laptop (RTX 3050, 4 GB) — demo | Qwen2.5-0.5B-Instruct (int4) | Qwen2.5-1.5B-Instruct (int4) | Fits 4 GB; same tokenizer |
| Kaggle T4 (16 GB) — speed claim | Qwen2.5-0.5B-Instruct | Qwen2.5-7B-Instruct (INT8) | Bigger gap between models = more speed-up |

Both pairs are from the **same family**, so they share the **same vocabulary**. That is
required: the target must be able to check the draft's token IDs directly.

---

## 3. Algorithms (the technical heart)

### 3.1 The acceptance rule (why the output never changes)

**At temperature 0 (greedy, what the demo uses):** a guessed token is kept only if it is
*exactly* the token the big model would pick (`argmax`). At the first mismatch, we use the
big model's token instead and drop the rest. Code (`fast_engine.py`):

```python
accepted = 0
while accepted < k and drafts[accepted] == choice[accepted]:
    accepted += 1
new = drafts[:accepted] + [choice[accepted]]
```

So the output is the big model's greedy output, token for token. The draft only decides
*how fast* we get there.

**At temperature > 0 (sampling):** modified rejection sampling (Leviathan et al. / Chen et
al., 2023), in `specaudit/sampling.py`:

- p = target's probability, q = draft's probability for the guessed token x.
- Accept x with probability **min(1, p(x) / q(x))**.
- If rejected, sample a replacement from **norm(max(0, p − q))** (the "residual").
- If all k are accepted, sample one bonus token from the target.

This is mathematically proven to give the exact same distribution as sampling from the
target alone.

**Key safety idea:** the controller only chooses **k**. It never touches this rule. So a bad
controller can only make things **slower, never wrong**.

### 3.2 The adaptive controller: `ConfidenceStop` (used in the demo)

Rule in one line: **keep drafting while the draft is sure; stop as soon as it is not.**

After the draft proposes each token, the controller reads the draft's **confidence**
(probability of its top token):

```
for j = 0 .. k_max-1:
    draft proposes token j, with confidence conf_j
    if j+1 == k_max:       stop
    if conf_j < tau:       stop      # unsure -> hand over to the big model
    else:                  continue
```

Details from `specaudit/controller.py`:

- The unsure token **is still sent** for checking. It is already computed, so stopping at
  index j gives j+1 tokens. (An off-by-one the code is written around.)
- `k_min` = 1 (always guess at least one). `k_max` caps the length.
- Works with **confidence**, **margin** (top1 − top2 probability), or **entropy**. Entropy
  runs the other way: stop when entropy is *above* tau.
- **Training-free.** Only 2 numbers to choose: `tau` and `k_max`.
- Overhead: one comparison per token, microseconds.

**Chosen values** (`tier_l_results/fast_engine/chosen_policy.json`):
`tau = 0.8`, `k_max = 4`, copy up to 8 tokens. Chosen on training prompts by
`scripts/policy_search.py`, then tested on held-out and unseen prompts.

**Worked example.** tau = 0.8, k_max = 4. Draft confidences: 0.97, 0.91, 0.42.
- Token 1: 0.97 ≥ 0.8, continue.
- Token 2: 0.91 ≥ 0.8, continue.
- Token 3: 0.42 < 0.8, stop. k = 3 this step.
In an easy stretch all four tokens pass and k = 4; in a hard stretch the first token fails
and k = 1. That is the adaptivity.

### 3.3 `CostAwareStop` (our second controller, no threshold to tune)

In `scripts/policy_search.py`. Idea: **draft one more token only if its expected gain is
bigger than its cost.**

- A small logistic model (the **Calibrator**) turns draft signals (confidence, entropy,
  margin) into **a = P(this token is accepted)**. Fitted with Newton's method on
  training data.
- One more token pays off only if *every* token so far *and* the new one are accepted:
  P ≈ (product of a's so far) × a_next.
- Its price = draft step time + extra verify time for one more token (from the measured
  cost table).
- Continue iff `P_window × a_next × (ms per emitted token) ≥ draft_ms + Δverify_ms(k)`.

The threshold comes from the machine's measured costs, not from tuning. Result: tied with
ConfidenceStop (+7.03% vs +6.87%), and best on the unseen questions (+7.05%, faster on 28/30).

### 3.4 How we chose the signal (the signal audit)

Before trusting confidence, we measured how well each draft-side signal predicts
acceptance. GSM8K, 80 prompts, T = 0.7, 3,456 token positions
(`tier_l_results/signal_audit_gsm8k_n80.json`):

| Signal (draft side, per token, Spearman) | correlation with "accepted" |
|---|---|
| confidence | **+0.47** [+0.45, +0.50] |
| margin | **+0.46** |
| entropy | **−0.47** (negative: high entropy = less likely accepted) |

Lessons:

- **Always say the sign.** Confidence is positive, entropy is negative. Same strength.
- Confidence, margin and entropy are **interchangeable** for the stop decision (each
  captured ~20% of the oracle gap in the oracle-k audit). So one class takes any of the three.
- The strongest predictor of all, `p_target / p_draft`, is **not allowed**: it needs the big
  model to have run first. Using it would be "leakage" (cheating).

### 3.5 Leakage guard (how we prevent cheating, by design)

- The controller receives a `DraftView` object with **five fields only**: index,
  n_proposed, entropy, confidence, margin. All draft-side.
- The controller runs *inside drafting*, **before** the target pass exists. There is no
  target data in scope to read.
- `ConfidenceStop` refuses any signal name outside `("confidence", "margin", "entropy")`.
- `specaudit.corpus.controller_features()` refuses every target-side column.
- We found that even *two* target-side columns multiplied together rebuild the accept
  label on 99.13% of positions. So the rule is "no target side at all", not "drop one column".

### 3.6 Copy drafting (prompt lookup) — `specaudit/ngram.py`

- Look at the last 2–4 tokens of the text. Did that sequence appear earlier (in the
  question or the answer so far)?
- If yes, propose the up-to-8 tokens that came after it last time. **No model call at
  all.** Free guesses.
- The big model still checks them, so a wrong copy only costs a slightly wider verify.
- Alone it gives almost nothing (+0.1%): most of the time there is no match.
- **Combined with the adaptive controller it doubles the gain** (+7% → +14% simulated),
  because copying wins on repetitive parts and the draft wins elsewhere.
- Biggest win: answers that repeat the question (code edits, translations, Telugu answer
  reached 2.0x).

### 3.7 Baselines we compared against (from papers, re-implemented)

| Policy | Rule |
|---|---|
| Fixed k | Always k tokens. **Best fixed k = 2 on the laptop.** |
| SVIP (Zhang et al., 2025) | Stop once sqrt(entropy) > h |
| AdaEDL (Agrawal et al., 2024) | Stop once 1 − sqrt(γ·H) < λ; λ adapts from a running acceptance rate |
| CumulativeStop | Stop once the product of confidences < θ |
| Prompt lookup alone | Copy only, else plain decoding |

### 3.8 Oracle-k (the ceiling)

Offline, with hindsight: at each step pick the k that would have been best, knowing how
many tokens were actually accepted. No real controller can do this. It tells us the
**maximum** possible gain: **+18.5% to +20.4%** over best fixed k at c = 0.20. We reach
about a third of that. We measured this *before* building the controller, to check that it
was worth building.

Also learned: using the **previous step's acceptance count** to set k correlates +0.15 to
+0.19 but gives **~0% speed-up**. Correlation alone does not make a good controller.

---

## 4. The fast engine (why the laptop demo works at all)

**Problem we hit:** with normal PyTorch on Windows, the laptop's draft step took **53.7 ms**
and target step **62.5 ms** (`tier_l_results/policy_search/step_ms.json`). The cost ratio was
c = 0.86. Verifying 1 or 12 tokens cost the same. The GPU was idle; time went to Python
launching ~400 tiny GPU kernels per forward pass. At c = 0.86, speculation loses at every
k. No controller could ever win.

**What we built** (`specaudit/fast_engine.py`, `specaudit/int4.py`):

| Technique | What it means simply | Why it helps |
|---|---|---|
| **CUDA graphs** | Record all GPU kernels of one forward pass once; later replay them with a single launch | Removes Python launch overhead (the main cost) |
| **Static KV cache** | Pre-allocated fixed memory for the cache | CUDA graphs need fixed tensor addresses |
| **One graph per verify width** | Separate recorded graphs for checking 1, 2, 3 ... tokens | Each width has fixed shapes |
| **Bucketed attention** | Attend only over the part of the cache in use (e.g. first 256 slots, not 1024) | Saved ~1.5 ms + 0.8 ms per draft step |
| **int4 weights (tinygemm)** | Weights stored in 4 bits; PyTorch's tinygemm kernel multiplies directly | Less memory to read; flat cost for 1–4 rows, which is what verify needs |
| **Fused qkv / gate-up, fused RMSNorm** | Merge several small matmuls into one | Fewer kernels |
| **Rollback = move the position** | After rejection, set the cache's write position back; old entries are masked and overwritten | No copying, very cheap |
| **Draft catch-up** | After a copy step, feed the draft the tokens it missed in power-of-two chunks | Keeps draft cache correct |

**Result** (`graph_ms_laptop.json`):

| | Before | After |
|---|---|---|
| Target step | 62.5 ms | **7.32 ms** (8.5x faster) |
| Draft step | 53.7 ms | **3.63 ms** |
| Cost ratio c | 0.86 | **0.50** |
| Peak GPU memory | — | **2.28 GB** (limit 3 GB of 4 GB) |

Note: the int4 target is a slightly different model from the full one. So the reference
answer on the laptop is **the int4 target's own greedy output**. Speculation is lossless
relative to whichever target checks.

---

## 5. How we evaluated (and why it is fair)

### 5.1 Data

- 380 prompts: GSM8K (100), MATH (100), HumanEval (100), MT-Bench (80). 58,528 token positions.
- 30 **unseen** questions written later, never used for tuning: facts, essays, jokes, code,
  maths, reasoning, translation, Hindi, Telugu, chat.

### 5.2 The simulator (`specaudit/policy_sim.py`)

At T = 0 the output does not depend on k. So for every position we record: the draft's
guess, its confidence/entropy/margin, and whether it matches the target's token. From that
record we can replay candidate stopping rules on CPU and add up measured call costs.

**Validated against the real engine** (`tier_l_results/fast_engine/validate_sim.json`),
30 questions gave identical text for both tested methods. Target calls were 1,194 live
vs 1,193 simulated for fixed k = 4 and 937 vs 940 for threshold 0.5, cap 8.
The adaptive step sequences differed on all 30. Validation of the demo settings is open.

### 5.3 Fair comparison rules

- **Held-out:** settings chosen on half the prompts, speed measured on the other half;
  **10 random splits**, stratified by workload.
- **Best fixed k is re-chosen on the same training half**, so the baseline is as strong as
  possible.
- **Uncertainty:** the search log's bootstrap intervals cover split zero only.
  The table below reports ten-split means. The [December plan](plan/15-december-update.md)
  gives paired intervals for the saved laptop timings.
- **Real timing:** all methods on the same engine, CUDA graphs recorded before timing,
  untimed warm-up, each method twice in rotated order, one GPU job at a time, charger in.
- **Output check:** every speculative answer compared token-for-token with the target alone.

### 5.4 Results

**Simulated, held-out, 10 splits** (`tier_l_results/policy_search/laptop_search.log`):

| Method | tokens/s | vs best fixed k (k=2) |
|---|---|---|
| Best fixed k = 2 | 170.6 | 0% |
| ConfidenceStop | 182.4 | **+6.87%** |
| SVIP | 182.6 | +7.04% |
| AdaEDL | 182.7 | +7.05% |
| CostAware (ours) | 182.6 | +7.03% |
| copy + ConfidenceStop (**demo**) | 194.3 | **+13.88%** |
| copy + CostAware (ours) | 194.2 | +13.81% |

The four adaptive rules without copying show similar average gains. The demo uses
ConfidenceStop because the threshold is simple to explain and needs no fitted model.

**Unseen 30 questions, simulated:** CostAware +7.05% (faster on 28/30),
copy + ConfidenceStop +12.43%.

**October wall-clock on laptop, 30 unseen questions, 128 tokens**

The [evaluation log](EVALS.md) has the December reruns, exact output checks
and a comparison of draft prompt processing methods.
(`tier_l_results/fast_engine/unseen_bench.json`):

| Method | speed-up over normal decoding | same answer |
|---|---|---|
| Fixed k = 2 | 1.087x | 30/30 |
| Fixed k = 2 + copy | 1.108x | 30/30 |
| **Adaptive (tau 0.8, k ≤ 4)** | **1.135x** | 30/30 |
| **Adaptive + copy** | **1.152x** | 30/30 |

Adaptive beats fixed k by 4.42% with lookup off (24/30 wins) and by 4.02% with
lookup on for both (26/30 wins). The combined comparison gains 5.98% over fixed
without lookup.

**T4 GPU, Qwen 0.5B → 7B INT8, best fixed k** (`m2_results/`, audits):
c = **0.201**, modeled improvement **1.70x** [1.61, 1.78] pooled. GSM8K 1.71x, MATH 1.84x,
HumanEval 1.95x, MT-Bench 1.40x (chat is hardest).

**Correctness:** 120/120 speculative answers identical. Verify-path vs one-at-a-time
logits: max difference **0.0** over 2,338 positions (`noise_floor.json`). So any mismatch
would be a real bug, not rounding.

---

## 6. Things worth knowing (teach-yourself section)

### 6.1 The speed-up formula (good to write on a board)

Let α = chance one draft token is accepted, k = tokens guessed, c = draft step time ÷
target step time.

- Expected tokens per step: **E = (1 − α^(k+1)) / (1 − α)**
- Cost per step (in target-step units): **≈ 1 + c·k** (verify ≈ one target pass)
- **Speed-up ≈ E / (1 + c·k)**

Example, T4: α = 0.8, c = 0.2, k = 4 → E = 3.36, cost = 1.8 → **~1.87x** predicted;
using measured tokens per step and verification cost gives 1.70x.
Example, laptop: α = 0.8, c = 0.5, k = 2 → E = 2.44, cost = 2.0 → **~1.22x**; measured ~1.1x.

What this teaches:
- **c decides almost everything.** Small c (cheap draft) = big speed-up and big k.
  Large c = small speed-up and small k. That is why best fixed k is 2 on the laptop and 4 on the T4.
- The adaptive controller's gain also grows with c: ~0 at c = 0.10, about a third of the
  ceiling at c = 0.30.

### 6.2 KV cache (key-value cache)

The model saves attention keys and values of past tokens, so it does not recompute them for
every new token. In speculative decoding, rejected guesses also get written to the cache,
so we must **roll back** to the accepted length. A rollback bug would silently change the
output. Our tests use deliberate bugs ("mutants") to prove the tests catch rollback errors.

### 6.3 Why "memory-bound" matters

At batch 1, a 1.5B model reads ~1 GB of int4 weights for every pass. The GPU can do far more
maths in that time than it needs. Checking 4 tokens instead of 1 reuses the same weight read.
That is why verification is almost free and speculation works.

### 6.4 Temperature

- T = 0: always pick the most likely token (greedy). Deterministic. Demo and simulator use this.
- T > 0: sample randomly. Rejection sampling keeps the output distribution exact.

### 6.5 Tie-breakable positions

At fp16, two computation paths can differ by tiny amounts. If the target's top two tokens
are nearly tied (~3% of positions), argmax can flip. That is not a bug. On our int4 graph
engine the difference measured **0.0**, so this does not happen in the demo.

---

## 7. Likely panel questions, with short answers

**Q: What is new in your work?**
A: (1) We audited which draft-side signal actually predicts acceptance before using it.
(2) A training-free per-step controller, compared against the **best fixed k**, not k = 4.
(3) Measuring how prompt lookup affects fixed and adaptive drafting.
(4) An engine that makes speculation work on a 4 GB laptop GPU (62 → 7.3 ms per step).
(5) Output proven identical: 120/120 answers, logits difference 0.0.

**Q: Your gain is only 4–7%. Why?**
A: On the laptop a draft step costs half a target step. The fixed policy already
captures some of the benefit. Adapting k adds 4.42% over fixed k on the 30 questions
with lookup off. The T4's 1.70× compares fixed k against plain decoding.

**Q: Why not just use k = 4 like everyone?**
A: On our laptop k = 4 is slower than k = 2. Comparing with k = 4 would inflate our gain.
We compare with the best fixed k, chosen on the same training data.

**Q: How do you know output is unchanged?**
A: The acceptance rule is untouched, the controller only chooses k. We check every answer
token-for-token against the target alone (30/30 for every method), and we have tests with
deliberate rollback bugs that the tests catch.

**Q: Why confidence and not something stronger?**
A: The strongest predictor (`p_target / p_draft`) needs the big model to have run already,
which defeats the purpose. Among draft-side signals, confidence, margin and entropy are
equally good (≈ ±0.47 correlation), so we use the simplest.

**Q: How close is the simulator to laptop timings?**
A: On the same 30 questions with a 128-token limit and lookup off, replay predicts
5.99% over fixed k and the laptop records 4.42%. Adding lookup to adaptive gives
4.90% in replay and 1.50% on the laptop. We still need to measure synchronization
and draft cache catch-up to explain the gap.

**Q: Why int4 on the laptop and INT8 on T4?**
A: tinygemm int4 needs sm80+ (laptop RTX 3050 is sm86, T4 is sm75). bitsandbytes NF4 on the
laptop costs ~29 ms for 5 tokens because it unpacks the whole weight; tinygemm is ~3x
faster at 1 row and nearly flat up to 4.

**Q: Where does it lose?**
A: Short and unpredictable answers (a short joke, a short translation): too few tokens for
guessing to pay off. 2 of 30 were slower than normal decoding.

**Q: What is CostAware?**
A: Keep drafting while P(all accepted so far and next) × ms-per-token ≥ draft cost + extra
verify cost. Probabilities from a small logistic model; costs measured. No tuned threshold.

**Q: Why did you drop the hidden-state probe?**
A: Time. Solo-scale project; the controller and a working product came first.

**Q: What's next (Phase 2)?**
A: Real T4 wall-clock for the controller, a second seed, more model pairs (Llama 1B → 3B),
and the paper on the signal audit.

---

## 8. Honest limits (say these before they ask)

- Laptop speed-up is modest (~1.15x) because c = 0.50. The **comparison** between methods is fair.
- Controller wall-clock is measured on the laptop only. T4 numbers so far are for fixed k.
- Only the Qwen pair has been fully studied. One model family.
- T = 0 (greedy) for the demo engine. Sampling is supported in the reference engine only.
- Batch size 1 only. Many users at once is a different problem.

---

## 9. Demo checklist (night before / morning of)

1. Charger plugged in. Close LM Studio and other heavy apps.
2. Double-click `run_demo.bat` (or `python -m streamlit run app/dashboard.py`).
3. Open http://localhost:8501. Press **Run** once (~70 s first time, records CUDA graphs).
4. Then each run takes a few seconds. Point at: three speeds, green output-check banner,
   the k-per-step chart (bars change height = adaptivity), coloured words
   (green = draft kept, purple = copied, blue = big model's own, red = rejected).
5. Correctness tab: **Run tests**.
