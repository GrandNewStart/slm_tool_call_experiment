# Should a Small Model See Every Tool Schema? An Empirical Study of Schema-Splitting Designs for Tool Calling on Consumer GPUs

> **English working copy, 2026-12-27.** This is the English counterpart of the submitted Korean manuscript, `paper_assets/kcse/paper.tex`. When the two disagree, `paper.tex` is authoritative. All numbers come from the held-out **test set** (72 anchors, 1,728 cases, six models), on the corrected cases, unless stated otherwise. The development-set results that guided the design are summarised in Appendix A. Analysis outputs: `results/test_analysis/corrected/` (headline, pre-specified Holm family), `results/test_analysis/original/` (robustness check), and `results/test_analysis/corrected_chist/` plus `results/test_scored_with_chist.csv` (C_hist, added after the main run).

---

## Abstract

Developers who build tool-calling agents on small open-weight language models face a context-budget problem. Every tool's JSON schema competes for the prompt, and consumer GPUs with 8–16 GB of memory leave little room. A common recommendation is to *split* schema knowledge: a **router** chooses a tool from one-line coarse schemas, and a **validator** checks and repairs the drafted call against the full schema. The validator sees either all schemas (B, prefix-cached) or only the drafted tool and a few neighbours (C, lazy loading).

We report a controlled empirical study of when these designs help, when they hurt, and why. We built a benchmark from real tool schemas (BFCL, τ-bench, the GitHub MCP server). It varies tool count (10–50), distractor density, conversation length and task type independently, while keeping the scored request fixed. We compare a monolithic design (A) with two split designs (B, C) and add diagnostic arms that each isolate one cause of failure: an oracle router, a history-aware validator, and two validator prompt stances.

On 1,728 test cases and six models from 3B to 14B, the monolithic design (A) had higher exact match (.821) than both split designs (B .744, C .761), and no split design was significantly better than A for any model. Splitting helped only in near-miss and abstention cases for some models, and almost no crossover appeared up to 50 tools. The diagnostics show that routing on coarse schemas costs little (wrong tool in 2.3% of call cases). The loss comes from the validator's search after a correct router abstention, and from the validator's statelessness on requests that need a value from an earlier turn. Giving the validator the history recovers about three quarters of the gap on history-dependent requests for B and about 90% for C. The lazy validator with history was the most accurate split design (.790) and did not differ significantly from A for five of six models. Keeping the router's abstention raises abstention accuracy above the monolithic design. Split designs cost 1.5–2.7× the median latency, and the validator's dedicated KV-cache slot decides whether some models fit on an 8 GB card. We distil these results into guidance for practitioners.

---

## 1 Introduction

Tool calling turns a language model into a component of a software system. The model reads a user request, selects an API, fills in its arguments and hands the call to conventional code. Developers who must run on-premises, offline or on a budget often choose a *small* open-weight model (3–14B parameters), quantised to 4 bits and served on a single consumer GPU with 8–16 GB of memory.

These deployments share a structural problem. The standard way to expose tools is to put every tool's full JSON schema in the system prompt. With tens of tools this takes thousands of tokens: in our catalogue, 50 tools need about 8,000 tokens before any conversation. Long prompts cost memory and latency. Long contexts are also known to degrade accuracy, particularly for information in the middle [1], and tool selection degrades as the number of candidates grows [2, 3, 4].

Practitioners and recent research therefore propose to *split* schema knowledge across two calls. A **router** sees only compact one-line tool descriptions and drafts a call; a **validator** then sees full schemas and checks, repairs or replaces the draft. The validator sees either all full schemas (its context stays short, with the schema block in the server's prefix cache) or only the drafted tool's schema plus a few retrieved neighbours ("lazy loading", in the spirit of retrieval-based tool selection [5, 3, 6]). The intuition is that each call sees a shorter, more focused context.

This intuition has not been tested under controlled conditions on the hardware where it matters. Existing benchmarks [7, 8, 9] measure end-to-end accuracy on fixed task sets. They do not vary the number of tools, the similarity of distractors and the conversation length *independently* of the request wording, and they do not decompose a multi-stage pipeline's errors by stage.

This paper is an empirical study, not a system proposal. We ask:

- **RQ1 (Conditions for reliability).** How do a monolithic design, a stateless full-schema validator and a lazy-loaded validator compare on exact match, tool selection and schema compliance, and how does the comparison change with tool count, distractor density, conversation length, task type and model size?
- **RQ2 (Crossover).** For each task type and model size, is there a tool count N\* at which a split design overtakes the monolithic design? Does lazy loading ever beat showing the validator all schemas?
- **RQ3 (Failure anatomy).** At which stage do split pipelines lose accuracy? Candidates are routing on coarse schemas, the validator's lack of conversation state, the validator's incomplete repairs and overrides of correct drafts (including re-applying a change the router already applied), and abstention handling.
- **RQ4 (Cost).** What latency, memory and token overheads does each design impose on consumer GPUs?

**Contributions.**
1. A controlled benchmark built from real tool schemas that crosses each request over tool count, distractor density and conversation length, so differences between conditions cannot come from wording.
2. A measurement of three designs on six models from three families, showing that the monolithic design is not beaten overall up to 50 tools, and identifying the specific conditions where splitting helps.
3. A per-stage failure anatomy based on *diagnostic arms*, each changing exactly one thing, showing that the cost of splitting comes from the validator's abstention search and statelessness, not from routing, and that providing the history reduces the loss for both validators.
4. Cost measurements on a consumer GPU and evidence-based guidance for practitioners.
5. A replication package: pinned model hashes, a deterministic case generator, raw episode logs and analysis scripts.

---

## 2 Background and Related Work

**Tool-calling benchmarks.** BFCL evaluates single, parallel, multi-turn and irrelevance (abstention) calls with an AST-based checker [7]. τ-bench evaluates agents in airline and retail customer-service conversations with policy constraints [8]. When2Call focuses on when *not* to call a tool [9]. MetaTool studies selection among similar tools [2], and MCP-based benchmarks evaluate agents on Model Context Protocol servers [10]. These benchmarks report end-to-end accuracy on fixed task sets. We reuse their *tool schemas* but build our own cases, so that tool count, distractor density and conversation length can be varied independently with the request held fixed.

**Reducing tool context.** Retrieval-based tool selection fetches a few candidate tools before the model acts [5, 3, 6]. On-device work reduces the tools exposed to small models to improve accuracy and latency [4]. Our lazy-loaded validator (design C) is a retrieval-style design; our stateless full-schema validator (design B) relies on server-side prefix caching of a static schema block.

**Multi-stage pipelines and self-correction.** Using a second model call to check or repair the first relates to self-refinement and verification [11, 12]. Other work questions whether models can correct themselves without external feedback [13]. Our validator gains external structure (the schemas) but loses the conversation. We are not aware of work that measures, stage by stage, how such a split helps and harms tool calling on small models.

**Long-context degradation.** Accuracy can drop when relevant information sits in the middle of long contexts [1]. This is the "attention dilution" argument behind splitting schemas. In the monolithic design a larger N lengthens the context and shrinks the share taken by the gold schema, while the split designs' calls see much shorter contexts. If dilution matters, the monolithic design should be more sensitive to N than the split designs; the design × N interaction tests this indirectly. Context length and the number of competing tools grow together with N, so the two are not separated. Position is checked separately, using the randomized tool order (§3.5).

---

## 3 Study Design

### 3.1 Designs under test

All designs use the same model weights for every call, greedy decoding (temperature 0, top-k 1) and a shared output contract. A tool call is `{"status":"call","tool":…,"arguments":{…}}`, an abstention is `{"status":"none",…}`, and a validator rejection (`"reject"`) is scored as an abstention. Figure 1 of the manuscript shows the three designs.

| Design | First call sees | Second call sees | Calls per turn |
|---|---|---|---|
| **A: Monolithic** | system prompt + history + **full JSON schemas of all N tools** | — | 1 |
| **B: Stateless full-schema validator** | router prompt + history + **one-line schema of each tool** | validator prompt + **full schemas of all N tools** (prefix-cached) + latest user turn + draft | 2 |
| **C: Lazy-loaded validator** (k = 2) | as in B | validator prompt + **full schema of the drafted tool + its k nearest neighbours** + latest user turn + draft | 2 |

**Coarse schemas.** The router sees one line per tool, `name(required*, optional) | intent`, with the intent capped at 12 words. Across the catalogue this cuts schema text by 83.5%.

**Statelessness.** B's validator receives the latest user turn and the draft, not the conversation. Statelessness does not *enable* prefix caching: A caches the same static schema block. What it buys is a validator context bounded to schemas, one turn and the draft however long the conversation grows, at the price of a dedicated KV-cache slot for the validator (§3.3).

**C's neighbours.** C's validator sees the drafted tool's full schema plus its k nearest neighbours by BM25 [14] over the coarse lines. On the development set k ∈ {0, 2} made no difference, so the test set uses k = 2 only. A tool name the router invented is mapped to a real one by fuzzy matching, then by BM25.

**When the router abstains.** The router also emits a one-sentence `task` description. B's validator searches all schemas for a tool that fits; in C, BM25 over the `task` and the request fetches the top 3 schemas. A *skip* variant, in which the router's abstention is final, is computed post hoc from the logged router output.

**Prompts.** All prompts are given verbatim in the replication package. The validator prompt was revised once, after a 20-case pilot, from a reject-when-in-doubt wording (v0) to a repair-by-default wording (v1). Both are evaluated (§3.4).

### 3.2 Benchmark

**Tool catalogue.** Tool schemas were imported unmodified, at pinned commits, from the BFCL v4 multi-turn API classes [7], τ-bench airline and retail [8], and the GitHub MCP server (README-documented tools only). All were normalised to one JSON-Schema dialect, and name clashes across sources were resolved with 6 logged renames. From a pool of 681 tools we built a catalogue of 287: 18 *families* of related tools, used as high-density distractors, and 55 hand-checked standalone tools from distinct topics (BFCL `live_simple`, `simple_python`), used as low-density distractors.

**Anchors and task types.** An *anchor* is one gold tool with four hand-written requests. Each case is scored on **one** call or abstention at the last user turn, and the request carries every value that call needs; planning a sequence of calls is out of scope.

| Task | What the request does | Gold answer |
|---|---|---|
| **Single** | A clear request with canonical values | The anchor call |
| **Near-miss** | The main verb names the action of a same-family *trap* tool, but a later detail rules the trap out | The anchor call |
| **Argument repair** | Needs at least two repairs (enum mapping, date or number formats, types, user corrections) or a derived value. About 25% are *history-dependent*: a needed value appears only in an earlier turn. | The repaired call |
| **Abstention** | No tool can serve it. The anchor tool is a *lure* that is always in the toolbox: the request uses its vocabulary and arguments, but a final qualifier makes the call wrong. | Abstain |

**Scoring.** Matching follows BFCL with schema-aware rules: enum strings must match exactly, numbers are compared numerically, arrays as multisets, and extra arguments are accepted only if they equal the schema default or are empty. Free-text arguments use flexible matchers (`$contains`, `$any`, `$optional`, …).

**Controlled factors.**
- **Tool count N ∈ {10, 25, 50}.** Toolboxes are nested (10 ⊂ 25 ⊂ 50), so increasing N only adds tools.
- **Distractor density ∈ {low, high}.** High: at least 90% of the tools have a same-family sibling, and the near-miss trap is always present. Low: no two tools share a family.
- **Conversation length T ∈ {1, 5, 15} user turns.** The first T−1 turns are filler exchanges (a user request, the gold call to another tool in the toolbox and a canned result). Earlier turns are fixed to gold content, so errors cannot cascade, and only the final turn is scored, as in BFCL's multi-turn setup.
- **Tool order** is a shuffle seeded by (gold tool, density, N), so the gold tool's position is not tied to N or density.

**Development and test sets.** The development set has 25 anchors (11 families) and 600 cases: each anchor crossed over all 6 N × density cells per task type, with one T per anchor rotating through {1, 5, 15}. It was used to calibrate difficulty (17 near-miss and 13 abstention requests made harder), fix the scoring of empty extra arguments, correct 2 data errors and choose the validator prompt, so its numbers are optimistically biased. The authoring rules were then frozen, and 72 new anchors whose gold tools do not overlap the development set (all 18 families, 18 history-dependent) were written under them, giving a test set of 1,728 cases with 553 distinct toolboxes. The test set is run once, and all headline numbers come from it.

**Quality assurance.** Automatic checks on every case: every gold and filler call validates against its schema; the trap is a same-family sibling and is present at high density; the lure is in every abstention toolbox; turn counts match T; no template placeholders are left. One author also audited a stratified random sample of 32 test items (8 per task type), writing a blind answer before seeing each gold answer and seeing no model results until the audit was done (the audit started after the test run had begun). Blind answers matched the gold in 24/32 items, and 6 of the 8 mismatches were the auditor's slips with the gold confirmed. Two items were defective (6%, 95% CI 1–21%): one request read as a lookup rather than the gold update, and in one near-miss item the trap tool could also satisfy the request. The first defect's wording also occurred in 3 unsampled items, which were fixed too. The 30 affected cases were re-run; headline numbers use the corrected set, and the original set serves as a robustness check. With one auditor, no inter-rater agreement is reported.

### 3.3 Models and infrastructure

**Models.** Six instruction-tuned models in three size tiers, all Q4_K_M GGUF, Apache-2.0, pinned by revision and SHA-256: small Ministral3-3B, Qwen3.5-4B; medium Ministral3-8B, Qwen3.5-9B; upper Gemma4-12B, Ministral3-14B.

**Thinking mode is off for all models.** Qwen3.5 and Gemma4 are hybrid models that can produce a reasoning trace before answering. We disable it through the chat template (`enable_thinking: false`), set explicitly because llama.cpp otherwise enables it for Gemma4. For every call we check the length of any reasoning trace the server splits off and whether the raw output contains thinking tags; none of the 157,860 test-run calls (including the audit re-runs and C_hist) contained a reasoning trace. The Ministral3 models have no thinking mode. Four reasons: (1) enabling thinking only for the models that support it would confound model differences with reasoning; (2) cost is a research question (RQ4): in a pilot with thinking accidentally on, Gemma4-12B spent its whole 512-token budget on reasoning and took about 16 s per call instead of 2–3 s; (3) every design must emit one JSON object, which a reasoning trace competes with for the token budget; (4) thinking is an in-model self-check, a *competitor* to the validator stage rather than part of the question whether splitting schemas helps.

**Inference.** llama.cpp server [15] build b13409 (CUDA) on an NVIDIA RTX 5060 Ti 16 GB. Flash attention on, all layers on the GPU, 16,384 context tokens per slot, f16 KV cache, host-RAM prompt cache off. Each design gets its own server with only the slots it uses: A one slot; B and C slot 0 for the router and slot 1 for the validator, so B's static schema prefix stays cached. Calls are sequential. Episodes are keyed by a hash of case, design, model, quantisation, seed and a fingerprint of the prompts and data, so interrupted runs resume without duplication. Fit on 8 GB cards is assessed from the buffer allocations llama.cpp reports (§4.4); no 8 GB card was run.

### 3.4 Diagnostic arms (RQ3)

Each diagnostic arm changes exactly one thing relative to B (or C).

| Arm | Change | Isolates |
|---|---|---|
| **B_v0** | The original reject-when-in-doubt validator prompt | The validator's prompt stance |
| **B_hist, C_hist** | The validator also receives the conversation history (for B placed after the cached schemas; C's candidate retrieval unchanged) | The cost of statelessness |
| **B_oracle, C_oracle** | The router's context is unchanged, but its reply is prefilled with the gold tool up to `"arguments":`; the router writes the arguments. On abstention cases the draft is `none`. | The cost of routing on coarse schemas |
| **skip** (post hoc) | The validator does not run when the router abstains | The net value of abstention search |

The oracle router measures the cost of routing without the selection bias of conditioning on cases the router happened to get right. *Implementation pitfall:* when the prefill ended in `"arguments": {`, both pilot models closed the object at once with no arguments, because tokenisers merge `{"` into one token and a lone `{` makes `}` the likely continuation. Ending the prefill before the brace fixed it.

The test set ran seven arms (A, B, C with k = 2, B_v0, B_hist, B_oracle, C_oracle) on all six models. A history-aware C (C_hist) was first left out for run budget and then run on the same six models after the main run. Its prompt applies exactly B_hist's wording change to C's validator prompt and was fixed before any C_hist result was seen. It was run on the corrected cases only, so it has no original-wording robustness check.

### 3.5 Metrics and analysis

**Accuracy.** The primary metric is **exact match**: correct tool and all arguments, or a correct abstention. Secondary metrics are tool-selection accuracy, schema compliance and the strict-JSON rate (parses without lenient recovery). Errors are classed as invalid JSON, wrong tool, schema error, argument-value mismatch, false-positive call and false-negative call.

**Router → validator metrics** (B, C): cross-tool recovery, repair rate, harmful override (router right, validator made it wrong), abstention recovery, and induced false positive (router correctly abstained, validator called a tool).

**Cost.** p50/p95 end-to-end latency, validator time to first token, prompt and completion tokens, and the KV/compute buffer sizes llama.cpp reports.

**Statistics, fixed before any test result was inspected.** Cases from the same anchor are correlated, so the anchor is the unit of inference.
1. Per model, each arm vs. A: mean paired difference in exact match with a 95% anchor-cluster bootstrap CI (4,000 resamples) and an anchor-level sign-flip randomization test (the clustered analogue of McNemar), Holm-corrected over all comparisons. The 6 comparisons of the post-hoc C_hist arm are Holm-corrected as a separate family, so the pre-specified family is unchanged.
2. A GEE logistic regression with anchors as clusters, estimating the two-way interactions of design with log₂N, density, task and model size. T is assigned per anchor and history-dependent items occur only at T > 1, so T and history dependence are both controlled.
3. N\*: per model and task, empirical-logit lines in log₂N for each split design and A; we report the slope difference with a cluster-bootstrap CI, and a crossing point only if the split design *overtakes* A within the tested range (10–50).
4. For RQ3, argument-repair cases split by history dependence and T = 1 vs. T > 1, with split-design outcomes decomposed by the router draft (override, failed repair, repair). At T = 1, B and B_hist receive the same information, so any remaining gap to A is not explained by statelessness. Abstention cases are split by whether the lure was among the retrieved candidates and whether the final answer called it.
5. Lost in the middle: the relative position of the gold tool (the lure for abstention cases) in the shown list, in thirds; per design and N, exact match in the middle third minus the outer thirds, with an anchor-cluster bootstrap CI. The tool order is a seeded shuffle, so position is randomized.

---

## 4 Results

### 4.1 RQ1: Which design is most reliable?

**Table 1.** Exact match by model (test set, 1,728 cases per design). † Holm-corrected p < .05 in the paired comparison with A (C_hist, added post hoc, corrected as a separate family).

| Model | A | B | C | B_hist | C_hist | B_v0 | B_oracle | C_oracle |
|---|---|---|---|---|---|---|---|---|
| Ministral3-3B | .725 | .632† | .667 | .665† | .681 | .635† | .607† | .660† |
| Qwen3.5-4B | .814 | .773 | .752† | .802 | .812 | .811 | .805 | .785 |
| Ministral3-8B | .779 | .682† | .728 | .748 | .752 | .718 | .668† | .737 |
| Qwen3.5-9B | .875 | .766† | .797† | .816† | .832† | .775† | .762† | .812† |
| Gemma4-12B | .902 | .799† | .811† | .852† | .867 | .842† | .823† | .847† |
| Ministral3-14B | .832 | .810 | .812 | .826 | .794 | .785 | .846 | .847 |
| **All** | **.821** | .744 | .761 | .785 | .790 | .761 | .752 | .781 |

Pooled over six models, A (.821) beat B (.744; difference −.078, 95% CI [−.095, −.060]) and C (.761; −.060 [−.078, −.041]). After Holm correction, B was significantly below A for 4 models and C for 3; no split design was significantly *above* A for any model. Only for Ministral3-14B did no design differ significantly from A. The history-aware C_hist scored .790, the highest of the split designs (vs. A −.031 [−.046, −.016]). It was above C for 5 models (pooled +.028 [+.015, +.042]) and significantly below A only for Qwen3.5-9B; for Qwen3.5-4B it matched A (.812 vs. .814). Re-analysing with the 30 audited cases in their original wording changed no difference by more than 0.8 points and no significance verdict.

**Secondary metrics and controlled factors.** Pooled across six models, A also beat every split design on tool-selection accuracy (.862 vs. B .828, C .841, C_hist .853) and schema compliance (.988 vs. B .953, C .961, C_hist .969). By model size tier, A led in all three tiers: small (.769 vs. B .703, C .710), medium (.827 vs. .724, .763), and upper (.867 vs. .804, .812). Distractor density had little effect: A was nearly identical at high (.819) and low (.823) density, while B (.751 vs. .736) and C (.770 vs. .754) scored slightly higher at high density. Excluding history-dependent cases, conversation length T ∈ {1, 5, 15} left A (.829, .828, .843) and B (.767, .772, .763) steady, whereas B_hist (.760 → .814 → .824) and C_hist (.778 → .806 → .821) rose slightly when prior turns were present (T > 1).

**The loss concentrates in two task types.** Pooled, the differences from A for B and C were −.184 and −.156 on abstention and −.090 and −.079 on argument repair (all significant), and between −.021 and −.001 on single and near-miss (not significant). C_hist cut the argument-repair gap to −.010 (not significant), but stayed significantly below A on abstention (−.125). Where splitting helped depended on the model: on near-miss, Gemma4-12B (B +.049, C +.065) and Ministral3-8B (+.065 each); on abstention, Ministral3-14B (B +.062, C +.050) and Ministral3-3B (B +.050).

**Error profile.** Splitting increased false-positive calls (A .069 vs. B .115, C .109, C_hist .103) and argument-value mismatches (.037 vs. .060, .058, .048). Invalid JSON stayed at about 1% for all designs, but the strict-JSON rate was A .878, B .562, C .635: validators often wrapped their JSON in markdown code fences (78% of lenient parses) or explanatory text, which a lenient parser recovered. Providing history raised strict-JSON rates close to A (B_hist .845, C_hist .842) as prior gold turns acted as in-context formatting examples.

### 4.2 RQ2: Is there a crossover N\*?

**Table 2.** Exact match by N, six models pooled (Figure 2 of the manuscript).

| Task | Design | N=10 | N=25 | N=50 |
|---|---|---|---|---|
| Single | A | .954 | .955 | .941 |
| | B | .948 | .935 | .920 |
| | C | .947 | .949 | .944 |
| Near-miss | A | .892 | .884 | .861 |
| | B | .887 | .859 | .830 |
| | C | .869 | .891 | .875 |
| Argument repair | A | .769 | .756 | .737 |
| | B | .693 | .663 | .634 |
| | C | .676 | .682 | .668 |
| Abstention | A | .751 | .701 | .652 |
| | B | .534 | .499 | .521 |
| | C | .562 | .524 | .550 |

A declined gently with N on every task (abstention .751 → .652, argument repair .769 → .737), while C stayed nearly flat. In the GEE, the C × log₂N interaction was positive (logit +0.130 [0.061, 0.198]) but B's was not (+0.033 [−0.026, 0.092]). Lazy loading thus narrowed the gap to A as N grew, but did not overtake it by N = 50. Of the 48 model × task × split-design combinations, only one had a bootstrap probability above .95 of overtaking A within the tested range: Ministral3-3B on abstention with B (N\* ≈ 19). None of C_hist's 24 combinations did.

**No lost-in-the-middle effect.** For A, exact match with the gold tool in the middle third of the list minus the outer thirds was +.002, −.006 and +.008 at N = 10, 25 and 50, with every CI including zero. Comparing lazy loading with the full-schema validator, C was above B for 5 models (pooled .761 vs. .744), by at most 4.6 points.

### 4.3 RQ3: Where do split pipelines lose accuracy?

**Routing.** The router, seeing only coarse schemas, chose a wrong tool in 2.3% of call cases (1.1–3.9% by model). The oracle router raised B only from .744 to .752 and C from .761 to .781 overall, and on call cases alone the gain was likewise small (B .819 → .826, C .834 → .851). On abstention cases the oracle's draft is always `none`, which runs the validator's abstention search more often; through the lure calls described below, the oracle router actually *lowered* overall accuracy for three models.

**Table 3.** Argument repair and abstention, six models pooled. Non-HD (T=1, T>1): needed values are present in the final turn; History-dependent: a needed value appears only in an earlier turn. Lure call: among abstention cases where the router abstained, the share in which the validator called the lure.

| Design | Arg. repair, non-HD (T=1) | Arg. repair, non-HD (T>1) | Arg. repair, history-dependent | Abstention EM | Lure call |
|---|---|---|---|---|---|
| A | .762 | .814 | .644 | .701 | — |
| B | .728 | .780 | .384 | .518 | .336 |
| B_hist | .736 | .810 | .585 | .601 | .192 |
| B_v0 | .672 | .716 | .301 | .767 | .154 |
| C | .756 | .781 | .392 | .546 | .319 |
| C_hist | .750 | .814 | .620 | .577 | .228 |
| B, skip | — | — | — | .761 | — |

**Statelessness.** On history-dependent items, A scored .644 and B .384; giving the validator the history (B_hist, .585) recovered about three quarters of the gap. The same change applied to C (C_hist) raised it from .392 to .620, recovering about 90% of the gap, and lifted argument repair overall by +.069 over C (significant after Holm). On items that do not depend on history the gap was small. At T = 1, where there is no history and B/B_hist and C/C_hist receive the same information, A scored .762, B .728, C .756 and C_hist .750, so history had no effect there, and the validator turned a correct router draft into a wrong one in 6–7% of cases. Double derivation, where the validator re-applies a relative change the router had already applied ("the day before", "the opposite direction"), does occur but is a small part of the loss.

**Abstention handling.** The router correctly abstained on 62% of abstention cases, but the validator's subsequent search for a fitting tool then called the lure in 34% of these for B and 32% for C. C's retrieval put the lure among the candidates 93% of the time, yet B, which sees every schema, called the lure just as often, so the cause is the validator's stance, not retrieval. The skip variant, which keeps the router's abstention, scored .761 (B) and .763 (C) on abstention, above A (.701), and raised overall accuracy from .744 to .763 for B and from .761 to .776 for C. The search does recover 69% of the router's wrong abstentions on call cases (8% of them), but it spoils more correct abstentions than that. Giving the validator the history cut lure calls to 19% for B and 23% for C, and with it the gain from skip mode almost vanished (C_hist overall .790 → .791). Ministral3-14B was the exception: its C_hist called the lure more often (13% → 20%).

**Prompt stance.** The reject-when-in-doubt B_v0 scored .249 above B on abstention, beating even A (+.065), but lost on argument repair (−.066), near-miss (−.063) and single (−.049). One validator wording moves errors between false positives (B .115 vs. B_v0 .056) and false negatives (.035 vs. .103), by as much as the choice of design. The v1 wording chosen on the development set was not better than v0 on the test set overall (.744 vs. .761).

### 4.4 RQ4: What do the designs cost?

**Table 4.** Median latency (s) and GPU memory allocated by llama.cpp (GiB: weights + KV + compute buffers, 16,384 tokens per slot).

| Model | p50 A | p50 B | p50 C | 1 slot | 2 slots |
|---|---|---|---|---|---|
| Ministral3-3B | 0.50 | 0.93 | 0.76 | 3.7 | 5.3 |
| Qwen3.5-4B | 0.63 | 1.66 | 1.31 | 3.3 | 3.9 |
| Ministral3-8B | 1.00 | 2.00 | 1.81 | 6.8 | 8.9 |
| Qwen3.5-9B | 1.01 | 2.01 | 1.90 | 5.6 | 6.2 |
| Gemma4-12B | 1.63 | 2.93 | 2.84 | 7.5 | 8.2 |
| Ministral3-14B | 1.46 | 2.78 | 2.57 | 10.0 | 12.5 |

B's median latency was 1.8–2.7× A's and C's 1.5–2.1×. At the 95th percentile, however, C was faster than A for 4 models. C used 2,297 prompt tokens per case on average, less than half of A's 4,855, and 66% fewer at N = 50 (2,840 vs. 8,263). B used more than A (6,002) because the router and validator prompts add up. With the history added, C_hist used 2,779 tokens (3,317 at N = 50); its median latency was 1.7–2.0× A's, and the validator's median time to first token rose from 177 ms to 273 ms. B's validator took 56 ms to first token on a prefix-cache hit (67% of episodes) and 1,092 ms otherwise; the cache also served 60% of A's prompt tokens.

The validator's dedicated slot doubles the KV cache. We did not run an 8 GB card, but by llama.cpp's allocations this slot decides 8 GB fit for Ministral3-8B (6.8 → 8.9 GiB) and Gemma4-12B (7.5 → 8.2 GiB). Qwen3.5's hybrid attention keeps its KV cache small (1.0 GiB for two slots), so both Qwen models fit with two slots. By contrast, lazy loading (C, C_hist) changes candidate schemas per request and gains little from a persistent prefix cache, so in deployment it can share a single KV slot with the router. These figures exclude CUDA's own memory use, so borderline cases may not fit in practice.

---

## 5 Discussion

**Guidance for practitioners.**
1. With up to 50 tools and a small model without thinking mode, start with the monolithic design. Splitting raised overall accuracy for none of the six models and roughly doubled latency.
2. If you must split, for example because prompt tokens are the bottleneck, the lazy validator with history (C_hist) is the best choice: it used 57% of A's prompt tokens and lost 3.1 points, the least of any split design.
3. If you split, do not let the validator overturn the router's abstention. The skip variant and a reject-first validator both raised abstention accuracy to or above the monolithic level.
4. If requests depend on values from earlier turns, give the validator the history. The stateless validators lost 25–26 points on history-dependent items, and the history recovered most of that for both B and C.
5. On 8 GB cards, budget for the second KV slot when prefix-caching full schemas; prefer models with a small KV cache, or use lazy loading sharing a single slot.

**Implications for researchers.** End-to-end accuracy alone could not show why splitting fails. The per-stage diagnostics showed that the loss comes not from routing or attention dilution, the usual suspects, but from the validator's abstention search and its statelessness, and the same history intervention worked for both validators, so the diagnosis is not specific to one design. The validator prompt's stance changed results as much as the choice of design, and the wording chosen on the development set was not better on the test set, so multi-stage pipelines should be evaluated with prompt variants as a factor. Finally, we saw no lost-in-the-middle effect up to N = 50 (about 8,000 tokens), so the dilution argument should be tested on larger toolboxes.

---

## 6 Threats to Validity

**Internal validity.** The validator prompt was revised once on the development set, and that choice was not the best on the test set; this can bias results against the split designs, so both wordings are reported. The oracle router has the side effect of triggering more abstention searches, so its result is a lower bound on the cost of routing. The test-set audit was done by one author after the test run had started, but without seeing model results, and the conclusions are the same before and after the corrections. C_hist was added after the main run, but its prompt carries over B_hist's wording change unchanged, was fixed before any result was seen, and is corrected as a separate Holm family.

**Construct validity.** Exact match can count acceptable alternatives as wrong; flexible matchers and schema-aware comparison rules mitigate this. Scoring a validator rejection as an abstention conflates "no tool fits" with "a value is missing", but the benchmark contains no missing-value cases. Planning sequences of calls is not covered.

**External validity.** The requests come from one source: written by the authors with LLM assistance and checked by hand, and not validated against original cases from an external benchmark. We measured six models, one GPU, one inference engine, one 4-bit quantisation and N ≤ 50, and the 8 GB results are estimates from memory allocations. Thinking mode was off (§3.3), so how a thinking monolithic design compares with the split designs remains open.

**Conclusion validity.** Inference treats the 72 anchors as clusters, and all paired comparisons are Holm-corrected. T is assigned per anchor, so it is a between-anchor factor, and history-dependent items occur only at T > 1, which is controlled separately.

---

## 7 Conclusion

In a controlled study of tool-schema splitting with 3B–14B models on a consumer GPU, the monolithic design that puts every schema in one prompt was the most accurate up to 50 tools. Splitting helped only in near-miss and abstention cases for some models and roughly doubled latency. The loss came not from routing on coarse schemas but from the validator's search overturning the router's correct abstentions, and from the validator's statelessness on requests that need an earlier turn. Both can be fixed at the design level. The lazy design with a history-aware validator nearly halved prompt tokens and narrowed the gap to the monolithic design to 3.1 points. Whether such a split design overtakes the monolithic design on larger toolboxes is left to future work. The benchmark, raw logs and analysis scripts will be released after review.

---

## References

Numbering follows `paper.tex`.

1. N. F. Liu et al., "Lost in the middle: How language models use long contexts," TACL 12, 157–173, 2024.
2. Y. Huang et al., "MetaTool benchmark for large language models," ICLR 2024.
3. T. Gan and Q. Sun, "RAG-MCP: Mitigating prompt bloat in LLM tool selection via retrieval-augmented generation," arXiv:2505.03275, 2025.
4. V. Paramanayakam et al., "Less is more: Optimizing function calling for LLM execution on edge devices," DATE 2025.
5. Z. Shi et al., "Retrieval models aren't tool-savvy: Benchmarking tool retrieval for large language models," Findings of ACL 2025, 24497–24524.
6. X. Fei, X. Zheng and H. Feng, "MCP-Zero: Active tool discovery for autonomous LLM agents," arXiv:2506.01056, 2025.
7. S. G. Patil et al., "The Berkeley Function Calling Leaderboard (BFCL)," ICML 2025, PMLR 267, 48371–48392.
8. S. Yao et al., "τ-bench: A benchmark for tool-agent-user interaction in real-world domains," ICLR 2025.
9. H. Ross et al., "When2Call: When (not) to call tools," NAACL 2025, 3391–3409.
10. Z. Wang et al., "MCP-Bench," ICLR 2026.
11. A. Madaan et al., "Self-Refine," NeurIPS 2023.
12. Z. Gou et al., "CRITIC," ICLR 2024.
13. J. Huang et al., "Large language models cannot self-correct reasoning yet," ICLR 2024.
14. S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," FnTIR 3(4), 333–389, 2009.
15. G. Gerganov et al., llama.cpp, https://github.com/ggml-org/llama.cpp.

---

## Appendix A: Development history (not reported as results)

The development set (25 anchors, 600 cases; Qwen3.5-4B and Ministral3-14B) guided the design and is optimistically biased. Where its picture differed from the test set:

| Topic | Development set | Test set |
|---|---|---|
| Overall | A best for both models; only C for 14B had a CI excluding zero (unadjusted), and nothing survived Holm correction | A best; B significantly worse for 4 of 6 models, C for 3 |
| Abstention | Split designs ahead of A at N = 50 (+.16 for 14B) | Abstention is the largest loss (pooled B −.184); split ahead only for Ministral3-14B and -3B |
| Argument repair | Large loss for 14B (−.28) | Loss pooled −.09; concentrated in history-dependent items |
| Statelessness | B_hist recovered most of the 14B argument-repair gap, also on non-history items | B_hist recovers ~3/4 and C_hist ~90% of the gap on history-dependent items; at T = 1 the gap is small |
| Prompt stance | v0 better on abstention, v1 better on near-miss; overall within 2 points | Same trade-off; v0 slightly better overall (.761 vs. .744) |
| Oracle router | Flawed placeholder abstention drafts; fixed before the test run | Small effect; lowers accuracy for 3 models via extra abstention searches |
| Position effect | Middle third slightly *better* at N = 25 and 50 | No effect at any N |

Dev-only arms: C with k = 0 (no difference from k = 2) and C_k2_v0 (same stance trade-off as B_v0).

## Data Availability

The replication package contains the case generator and frozen specifications, the dataset with SHA-256 manifests, all prompts (v0, v1, hist), pinned model hashes, the llama.cpp build identifier, raw episode logs and analysis scripts. It will be released after review.
