# Project Context: When Does Splitting Tool Schemas Help Small Models? An Empirical Study

## Goal
This is an empirical software engineering study. Practitioners who run open-weight Small Language Models (SLMs, 3–14B, Q4) on low-budget hardware (8–16 GB VRAM) are often told to keep full tool schemas out of the agent's prompt: route on short tool descriptions, then validate or repair the drafted call against the full schema. We test that advice. Under controlled conditions we measure **when each schema-splitting design helps, when it hurts, and why**. We compare it against the plain monolithic agent and break every failure down by pipeline stage.

The study proposes no new system. Its contributions are:
1. A controlled benchmark of the conditions practitioners vary: tool count, distractor density, conversation length, task type and model size.
2. A per-stage anatomy of failures, using diagnostic arms that isolate one cause at a time.
3. Cost measurements on 8 and 16 GB consumer GPUs.
4. Evidence-backed guidance on when to use which design.

> **Reframing note (2026-12-18).** The project began as a proposal for the split-validator design. Dev-round results (dev3, Qwen3.5-4B and Ministral3-14B) showed that the monolithic baseline is the most accurate overall at N ≤ 50. The split designs win only in specific cells: abstention and near-miss at larger N, and for the larger model. They lose badly on history-dependent argument repair. The paper now reports these conditions as its findings instead of arguing for one design.

## Research Questions
- **RQ1 (Conditions for reliability):** How do the monolithic, stateless full-schema validator and lazy-loaded validator designs compare on exact match, tool selection and schema compliance? How does the comparison change with tool count ($N$), distractor density, conversation length ($T$), task type and model size?
- **RQ2 (Crossover):** For each task type and model size, at what tool count $N^*$ (if any) does a split design overtake the monolithic agent? Does restricting the validator to $1+k$ candidate schemas (lazy) ever beat showing it all schemas (full)?
- **RQ3 (Failure anatomy):** At which stage do split pipelines lose accuracy? Candidate causes:
   - tool selection by the router on coarse schemas;
   - information lost because the validator is stateless;
   - the validator overriding correct drafts ("harmful override");
   - false positives induced by abstention search.

   How much does each cause account for? Answered with the diagnostic arms below.
- **RQ4 (Cost):** What are the latency (p50/p95, cold vs. warm validator TTFT), peak VRAM/KV-cache and token-overhead tradeoffs on 8 GB and 16 GB GPUs? Which accuracy/cost combinations are Pareto-optimal?

## The Architectures Under Test
Keep model weights identical across all arms (`temperature=0`, fixed seeds).

| Arm | Router Context | Validator Context | Execution Flow |
| :--- | :--- | :--- | :--- |
| **A. Monolithic (Baseline)** | System prompt + history ($T$) + **Full JSON schemas** ($N$) | *None* | Single forward pass per turn. |
| **B. Stateless Full-Schema Validator** | System prompt + history ($T$) + **Coarse schemas** ($N$) | Stateless (no history): `[USER_REQUEST, DRAFT_CALL]` + **Full JSON schemas** ($N$, *prefix-cached*) | Router drafts -> Validator checks/repairs/swaps -> Execute. |
| **C. Lazy-Loaded Validator** | System prompt + history ($T$) + **Coarse schemas** ($N$) | Stateless (no history): `[USER_REQUEST, DRAFT_CALL]` + **Full JSON schema of drafted tool + top-$k$ neighbors** ($k \in \{0, 2\}$) | Router drafts -> Deterministic lookup fetches $1+k$ schemas -> Validator checks/repairs -> Execute. |

## Experimental Matrix
- **Tool Count ($N$):** `10`, `25`, `50`
- **Distractor Density:** `Low` (distinct domains) vs. `High` (overlapping CRUD/API families)
- **Conversation Length ($T$):** `1`, `5`, `15` turns (with intermediate tool noise)
- **SLM Tiers:** Small (~3B–4B), Medium (~7B–8B), Upper-Edge (~12B–14B) at `Q4_K_M` (optional `Q8_0`/`FP16` check)
- **Thinking mode: off for every model (decided 2026-12-23, out of scope).** Hybrid models (Qwen3.5, Gemma4) get `chat_template_kwargs: {enable_thinking: false}` in `configs/models.yaml`. This must be set explicitly, because llama.cpp enables thinking for Gemma 4 otherwise. Reasons: the Ministral3 models have no thinking mode, so turning it on only for some models would confound the model comparison; cost is an RQ (thinking multiplied Gemma's tokens and latency about 6–8× in the smoke test); a reasoning trace competes with the JSON output under the 512-token cap; and thinking is a competing intervention, an in-model self-check, not the schema-splitting question. The paper justifies this in §3.3 and lists it as a threat to external validity.
- **Task Types:** (1) Standard Single-Tool Call, (2) Near-Miss / Cross-Tool Trap, (3) Multi-Turn Argument Repair Trap, (4) Abstention (No-Tool)
  - Argument-repair cases whose needed value appears only in an earlier turn (`history_dependent`, ~25%) are reported separately.

## Diagnostic and Ablation Arms (RQ3)
Each of these arms changes one thing relative to Arm B or C, so a difference in accuracy can be attributed to that one change.

| Arm | Change vs. B/C | Isolates |
| :--- | :--- | :--- |
| `B_v0`, `C_k2_v0` | Original (v0) validator prompt | How much the v1 repair-by-default prompt helps or hurts. This includes the "validator undoes derived values" failure. |
| `B_hist` | Validator also receives the conversation history, placed after the cached schemas (`prompts/hist/validator_b.txt`: same rules, with "the user request" widened to "the conversation" where values are sourced) | The cost of statelessness: information that exists only in earlier turns |
| `B_oracle`, `C_oracle` (k=2) | The router's *decision* is forced to the gold one by a prefilled reply; the router writes the rest itself. Call cases: prefix `{"status": "call", "tool": "<gold>", "arguments":`, and the router drafts the arguments. Abstention cases: prefix `{"status": "none", "tool": null, "arguments": null, "reason": "`, and the router writes its own reason and task. The prompt is the normal router prompt rendered by the server's chat template, followed directly by the prefix and sent to the raw `/completion` endpoint, so the template cannot insert tokens (Ministral's inserts an empty `[THINK][/THINK]` before a chat prefill). An unparseable continuation is passed to the validator raw, as in the normal pipeline, and flagged `router_forced`. | The cost of routing on coarse schemas. Gives each validator's accuracy when tool selection is perfect, without the selection bias of conditioning on cases where the router happened to be right. |
| skip mode *(post hoc)* | Validator not run when the router abstains | Net value of abstention search (recovery vs. induced false positives) |

## Evaluation Protocol (dev/test split)
- **Dev set:** 25 anchors (`data/specs/anchors_dev.yaml`), 600 cases. It was used to fix the dataset, the matcher rules and the validator prompt, so its numbers are optimistically biased. They are reported only as development history.
- **Authoring rules v2.1 were frozen on 2026-12-18.** After this date, no changes to prompts, matcher or rules are driven by evaluation results.
- **Test set:** 72 new anchors written under the frozen rules (1,728 cases), run once, with a single-annotator audit of a sample (see below). All headline numbers come from the test set.
- **External check: dropped (2026-12-24).** The BFCL-subset check was never implemented (`src/slmtools/external/` is empty) and there is no page budget for it. The paper lists the single-source synthetic requests as a threat to external validity instead.
- **Test-run arms (decided 2026-12-23):** A, B, C_k2, B_v0, B_hist, B_oracle, C_oracle, run on all six models with thinking off.
  - C_k0 and C_k2_v0 are dropped. On dev3, k made no difference (C_k0 vs C_k2: Qwen .817 vs .807, Ministral .802 vs .798), because the router picks a wrong tool on only about 2% of call cases. The v0 prompt effect is already measured by B_v0. Both are reported from the dev set only.
  - No thinking arm. C_hist (lazy validator + history, prompts/hist/validator_c.txt; retrieval unchanged) was first left out for run budget, then added after the main test run (2026-12-26): run once on the corrected cases (cases_vtest_r1.jsonl) into results/test_chist, so it has no original-wording robustness run. Its prompt and arm were written before any C_hist result was seen. Its 6 paired comparisons vs A are Holm-corrected as a separate post-hoc family, so the pre-specified family (7 arms) is unchanged; pooling them into one family would drop Ministral3-3B C_oracle's significance (p_holm .017 -> .055). Note: on dev, C trails B by 2–5 points on almost every task type, not only on abstention, so do not claim C's loss is abstention-specific.
- **Analysis plan (fixed 2026-12-24, before any test result was inspected; `src/slmtools/analysis/stats.py`, `breakdowns.py`):** each arm vs. A per model, as mean paired difference with an anchor-cluster bootstrap CI and an anchor-level sign-flip randomization p-value, Holm-corrected (unclustered McNemar only as a sensitivity check); GEE (binomial, exchangeable, clusters = anchor) with `arm * (log2 N + density + task + tier) + C(t) + hd_active`; N\* per (model, task) for B and C_k2 vs. A from empirical-logit lines in log2 N, reporting the slope difference with a cluster-bootstrap CI, the direction, N\* only if the split arm overtakes A within 10–50, and the bootstrap probability of that; arg_repair split by (hd_active, T = 1 vs. T > 1) with the override / failed-repair / repaired decomposition; abstention cases with a router abstention split by lure_in_candidates and called_lure. T effects are reported with history-dependent items stratified out (they occur only at T > 1). Lost-in-the-middle check (added 2026-12-24, still before any test result): `anchor_pos` = relative position of the gold tool (lure for abstention) in the shown order; per arm and N, exact match in the middle third minus the outer thirds, with an anchor-cluster bootstrap CI (`position_breakdown`). The tool-count factor is an indirect test of attention dilution only: length and candidate count grow together with N.
- **Test-set audit (done 2026-12-24):** a 32-item stratified random sample (8 per task type) in `audit/test/`, with one annotator (no second annotator available, so no κ). The test run had started before the audit, and the annotator was blind to its results. Result: 2/32 items flagged (gh_dismissalert near_miss: wrong_gold, because the request read as a lookup; tw_mention near_miss: ambiguous, because `comment` also fits); blind-answer match 24/32. The same "Do X? I already know - do Y" wording was also fixed in 3 unsampled near_miss items (gh_discomment, gh_issuestatus, math_round). Corrected set: `cases_vtest_r1.jsonl`; the 30 changed cases are `cases_vtest_fix.jsonl`, run into `results/test_fix` and merged by case id. Headline numbers use the corrected set; the original set is a robustness check.

## Standardized Coarse Schema Format (Arms B & C)
Pipe-delimited single-line format (~70–85% token reduction vs. JSON). `*` marks required parameters.
```text
<tool_name>(<arg1>*, <arg2>, ...) | <1-line intent, max 12 words>
```
Example:
```text
create_github_issue(repo*, title*, body, priority, assignees) | Create a new issue in a GitHub repository
```


## Standardized Output Contract (All Arms)
- Tool call: {"status": "call", "tool": "<exact_tool_name>", "arguments": {...}}
- Abstention: {"status": "none", "tool": null, "arguments": null, "reason": "\<brief reason\>"}
  - Router (Arms B & C) abstentions add `"task": "<one-sentence description of what the user wants done>"`, used by the validator to search for a tool.
- Validator rejection: {"status": "reject", "tool": null, "arguments": null, "reason": "\<brief reason\>"}


## Exact System Prompts
#### Arm A: Monolithic Agent
```text
You are a precise tool-calling assistant.
Below are the full JSON schemas for all available tools:

<TOOLS>
{FULL_JSON_SCHEMAS}
</TOOLS>

Rules:
1. Analyze the conversation history and the latest user request.
2. If an available tool can fulfill the latest request, respond with ONLY a valid JSON object:
   {"status": "call", "tool": "<exact_tool_name>", "arguments": {<valid_args_matching_schema>}}
3. Ensure all required arguments are present, types match the schema, and values respect enums and ranges.
4. If no available tool can fulfill the request, respond with ONLY:
   {"status": "none", "tool": null, "arguments": null, "reason": "<brief reason>"}
5. Do not output markdown fences, explanations, or text outside the JSON object.
```
#### Arms B & C: Router Agent (Shared)
```text
You are a lightweight tool-routing agent.
Below is a compact index of available tools. Arguments marked with * are required.

<TOOLS>
{COARSE_SCHEMA_LINES}
</TOOLS>

Rules:
1. Read the conversation history and the latest user request.
2. If a tool fits the latest request, draft the best matching tool call and extract all relevant argument values from the conversation.
3. Respond with ONLY a valid JSON object:
   {"status": "call", "tool": "<exact_tool_name>", "arguments": {<draft_args>}}
4. If no tool fits the request, respond with ONLY:
   {"status": "none", "tool": null, "arguments": null, "reason": "<brief reason>", "task": "<one-sentence description of what the user wants done>"}
5. Do not invent tools not listed above. Do not output markdown fences or extra text.
```
#### Arm B: Stateless Full-Schema Validator (Static Prefix Cached)
```text
You are a stateless tool-call validation and repair agent.
Below are the full JSON schemas for ALL available tools:

<TOOLS>
{FULL_JSON_SCHEMAS}
</TOOLS>

Rules:
1. You will receive a single user request and a draft tool call produced by a router agent.
2. Work through these steps in order:
   a. Pick the tool. If the draft tool fits the user request, keep it. Otherwise, if another tool in <TOOLS> fits better, switch to it. If the draft has "status": "none", the router found no tool: use its "task" description and the user request to find a tool in <TOOLS> that fits.
   b. Build the arguments for that tool from the user request and the draft. Repair every problem you can: wrong parameter names, wrong types (e.g. "3188" -> 3188 for an integer), enum casing, a single value where the schema expects an array, date or number formats, values that contradict the user request.
   c. Reject ONLY if no tool can perform the requested action, or a required argument has no value anywhere in the user request.
   A wrong tool, a wrong argument, or a schema violation is never a reason to reject: it is something to repair. If you can describe the fix, apply it and return the call.
3. Respond with ONLY one of these valid JSON objects:
   - Valid/repaired call: {"status": "call", "tool": "<exact_tool_name>", "arguments": {<validated_args>}}
   - Cannot be done with these tools, or a required value is missing from the request: {"status": "reject", "tool": null, "arguments": null, "reason": "<brief reason>"}
4. Do not output markdown fences, explanations, or text outside the JSON object.
```

#### Arm C: Lazy-Loaded Validator
```text
You are a stateless tool-call validation and repair agent.
Below are the full JSON schemas for the candidate tool(s) relevant to the current request:

<TOOLS>
{SUBSET_JSON_SCHEMAS_1_PLUS_K}
</TOOLS>

Rules:
1. You will receive a single user request and a draft tool call produced by a router agent.
2. Work through these steps in order:
   a. Pick the tool. If the draft tool fits the user request, keep it. Otherwise, if another candidate in <TOOLS> fits better, switch to it. If the draft has "status": "none", the router found no tool and the candidates were retrieved using its "task" description: pick the candidate that fits the user request.
   b. Build the arguments for that tool from the user request and the draft. Repair every problem you can: wrong parameter names, wrong types (e.g. "3188" -> 3188 for an integer), enum casing, a single value where the schema expects an array, date or number formats, values that contradict the user request.
   c. Reject ONLY if no tool can perform the requested action, or a required argument has no value anywhere in the user request.
   A wrong tool, a wrong argument, or a schema violation is never a reason to reject: it is something to repair. If you can describe the fix, apply it and return the call.
3. Respond with ONLY one of these valid JSON objects:
   - Valid/repaired call: {"status": "call", "tool": "<exact_tool_name>", "arguments": {<validated_args>}}
   - Cannot be done with these tools, or a required value is missing from the request: {"status": "reject", "tool": null, "arguments": null, "reason": "<brief reason>"}
4. Do not output markdown fences, explanations, or text outside the JSON object.
```
> **Validator prompt revision (v1, 2026-12-17).** The pilot showed small validators diagnosing errors correctly but answering `reject` instead of repairing. The Arm B/C validator prompts above were revised once to make repair the default and narrow `reject`; the original wording is kept as `prompts/v0/` and run as the `B_v0` / `C_k2_v0` ablation arms. No further prompt tuning is done on the evaluation cases.

#### Validator User Message Format (Arms B & C)
```text
USER_REQUEST:
{LATEST_USER_TURN_OR_CONDENSED_GOAL}

DRAFT_CALL:
{ROUTER_OUTPUT_JSON}
```

## Router Abstention -> Validator Search (Arms B & C)
When the router outputs `status: none`, the validator still runs:
- **Arm B:** validator receives the abstention draft (with `task`) and searches all full schemas.
- **Arm C:** a deterministic BM25 retriever over coarse lines (query = `task` + user request) fetches the top-$m$ full schemas ($m=3$, independent of $k$); the validator picks one or rejects.
- The "skip" variant (validator not run on abstention) is computed post hoc from the logged router output.

## Key Metrics (`eval_harness.py`)  

- Exact Match Rate, Tool Selection Accuracy, Schema Compliance Rate  
- Error Breakdown: `invalid_json`, `wrong_tool`, `schema_error`, `arg_value_mismatch`, `false_positive_call`, `false_negative_call`  
- Router->Validator Deltas: `cross_tool_recovery_rate`, `harmful_override_rate`, `abstention_recovery_rate`, `induced_false_positive_rate`  
- Hardware Metrics: Peak VRAM/KV-cache (MB), p50/p95 end-to-end latency (ms), cold vs. warm Validator TTFT, prompt/completion tokens/turn