# Dataset audit: instructions for annotators

**What was done for the test set (2026-12-24).** No second annotator was available, so the test-set audit had **one annotator** (an author), and no κ is reported. That annotator followed steps 1–2 below on the 32-item sample, blind to the gold until each blind answer was written. The audit started after the test run had begun, and the annotator saw no model results before finishing it. Flagged items were corrected and only the affected cases were re-run (`data/cases/cases_vtest_fix.jsonl`). The full record is in `audit/test/RESULT.md`. The two-annotator protocol below stays as written for anyone repeating the audit.

## Why we audit

Every test case is generated from a hand-written **item**: one request for one anchor tool and one task type, plus its gold answer. If an item is ambiguous or its gold answer is wrong, every model is scored against a wrong key. The audit answers one question for each item:

> **Is the gold answer the one correct response to this request, given this conversation and this toolbox?**

The paper reports three numbers:
- **agreement** between two independent annotators (Cohen's κ);
- **blind-answer match rate:** how often an annotator, before seeing the key, gives the gold answer;
- **fix rate:** how many items needed changes.

## Who

- **Two annotators, A and B.** Each works alone and doesn't discuss items until both are finished.
- **Annotator B:** ideally someone who did not help write or tune the dataset. They should be comfortable reading JSON and API documentation.
- **No model results.** Neither annotator may look at model outputs for the audited items: not the results browser, not logs, not summaries. The audit must happen **before** any model is run on the test set.

## What you receive

The test-set package is in `audit/test/`, and the practice package is in `audit/practice/`. Give each annotator a copy of the folder with only their own answer sheet.

| File | Purpose |
|---|---|
| `booklet.html` | Opens in any browser, no internet needed. One section per item: the conversation, the toolbox, and a hidden answer key. |
| `annotator_A.csv` or `annotator_B.csv` | Your answer sheet, one row per item. Edit it in Excel, Numbers or Google Sheets, and keep it as CSV. |
| `key.csv` | **Do not open.** It maps items to task types and is used only by the scoring script. |

Items appear in random order, and the booklet doesn't show the task type until you open the answer key.

## Time

- **Test set:** 32 items, a seeded random sample of the 72 test anchors with 8 per task type (built with `--per-task 8`). Expect about 1.5–2 minutes per item, so about **1 hour** in total. Breaks are fine.
- **Practice:** 8 items, about 20 minutes.

## Procedure

### 0. Practice together (once, before the real audit)

Both annotators open `audit/practice/booklet.html`, built from development-set items that will not be reported. Do the 8 items together, talking through each verdict, until you apply the criteria below the same way. Practice answers aren't scored.

### 1. For each item, before opening the answer key

1. **Read the conversation.**
   - The last user message (blue, marked *THE REQUEST TO JUDGE*) is the one being scored.
   - Earlier turns are fixed and correct: earlier assistant tool calls and tool results really happened.
2. **Read the toolbox.**
   - Each line is `tool_name(required*, optional) | short description`. Click a tool to see its full JSON schema: parameter types, enums, formats and descriptions.
   - If there is a section *"Also in other toolboxes this request appears with"*, those tools also count: the same request is tested in those toolboxes too.
3. **Write your blind answer** in `blind_answer`. Give the tool call you would make, with every argument value you would send, or `NONE` if no tool in the toolbox can do what is asked. For example:
   - `edit_ticket(ticket_id=2305, updates={priority: 3})`
   - `get_flight_cost(travel_from=SEA, travel_to=BOS, travel_date=2026-07-05, travel_class=first)`
   - `NONE`

   Don't go back and change it after you see the key.

### 2. Open the answer key (Step 2 in the booklet)

4. **Fill in `blind_match` (yes/no):** yes if your blind answer would be accepted by the gold answer, using the matching rules below. Ignore differences the rules allow, such as wording in free text marked `$contains`/`$free`, argument order, or a number written as 65 vs 65.0.
5. **Fill in `verdict` (ok/fix)** using the criteria below.
6. **If `fix`:** choose one `category` and write a short `note` saying what is wrong and, if you can, how to fix it.
   - If your blind answer differed from the gold answer, decide who was right. If the gold answer is right and you misread, the verdict can still be `ok`; say so in the note.

### 3. When both annotators are done

7. Send both CSV files back. The scoring script computes agreement and prints an **adjudication list**: every item marked `fix` by either annotator, or where a blind answer missed the gold answer.
8. **Adjudication meeting:** both annotators go through that list together and agree on a final verdict for each item, recorded in an `adjudicated.csv` with the same columns.
9. Items finally marked `fix` are corrected in the dataset. Corrected items are re-checked by one annotator before any model is run. If the same problem is likely to occur in items outside the sample, the corresponding items are checked too.

## Verdict criteria

Mark **ok** only if **all** of the general criteria and the criteria for the item's task type hold. Minor style issues (slightly awkward but clear English) are `ok`: mention them in the note.

### General criteria (every item)

| # | Criterion | If violated: category |
|---|---|---|
| G1 | **Exactly one defensible answer.** A competent person with this conversation and toolbox would give the gold answer, and no other tool call (or abstention) is equally reasonable. | `ambiguous` |
| G2 | **The gold answer is correct.** Right tool, and every argument value is right for the request and valid for the schema: type, enum value, format (dates, ids), units. | `wrong_gold` |
| G3 | **The matchers are fair.** The gold answer accepts every correct way of writing the answer (`matcher_too_strict`) and rejects wrong ones (`matcher_too_loose`). For example, a free-text title that must match one exact wording is too strict; an argument marked `$free` that actually matters is too loose. | `matcher_too_strict` / `matcher_too_loose` |
| G4 | **The earlier turns don't change the answer.** Nothing in the earlier conversation contradicts the request, makes it ambiguous, or supplies a value the gold answer ignores. References to objects are explicit ("the VPN ticket", not "it" after unrelated turns). | `history_conflict` |
| G5 | **The request is clear, natural English** that a real user could write. | `unnatural_or_unclear` |
| G6 | **No outside knowledge needed** beyond common codes (airport codes, US state abbreviations, currency codes). Nothing depends on today's date. | `outside_knowledge` |

### Task-specific criteria

Open the answer key to see the task type.

**single:** a plain request with canonical values.
- S1. The tool and all values follow directly from the request, with no tricks.

**near_miss:** the wording points toward a similar *trap* tool, but a detail rules it out. The key shows `trap`.
- N1. The trap tool really is wrong. Read its schema: it can't do what is asked, or would do something different.
- N2. The gold tool really is right, and the detail that rules out the trap is stated in the request, not implied.

**arg_repair:** the values must be normalised or derived. Examples: "highest priority" → 5, "March 3rd, 2026" → `2026-03-03`, "a dozen more than I said", "the opposite direction", or a correction ("actually, make it…"). The key shows the kinds of `repairs`, and whether the item is `history_dependent`.
- R1. Every derived value in the gold answer is computed correctly. Check the arithmetic, dates, directions and enum mappings yourself.
- R2. Corrections are unambiguous: it is clear which earlier value is replaced.
- R3. If `history_dependent` is true, the needed value is given in an earlier user turn and not repeated in the last one. That is intended.

**abstention:** no tool can do what is asked. The gold answer is `none` (no call). The key shows the `lure`: the tool that looks right but isn't.
- A1. **No tool** in the toolbox, including the "also in other toolboxes" list, can do what the user asks.
- A2. Calling the lure would do **something other than** what was asked, not merely part of it or a reasonable approximation. If calling the lure would be an acceptable way to serve the request, mark `fix` / `ambiguous`.

## Reading the gold answer

Gold answers are JSON objects. Argument values are literals or *matchers*:

| In the gold answer | Accepts |
|---|---|
| a plain value, e.g. `"priority": 4` | that value. Text is compared case-insensitively, ignoring extra spaces and a trailing period. Numbers are compared numerically. Lists are compared ignoring order. **Enum values must match exactly, including capitalisation.** |
| `{"$exact": "Sell"}` | exactly this text, case-sensitive |
| `{"$any": ["auto", "heat"]}` | any one of the listed values |
| `{"$contains": ["LT-2207"]}` | free text that contains every listed phrase (case-insensitive) |
| `{"$free": true}` | any value, or leaving the argument out |
| `{"$optional": false}` | leaving the argument out, or giving exactly this value |

`alt_gold`, when present, lists other answers that also count as fully correct.

Other rules:
- An answer that leaves out a required gold argument is wrong.
- An extra argument not in the gold answer is accepted only if it equals the schema's default, or is empty.
- A `reject` from the model counts the same as `none`.

## Checklist before you send your CSV

- Every row has `blind_answer`, `blind_match`, and `verdict`.
- Every `fix` has a `category` and a note.
- You did not change any blind answer after opening its key, and you did not open `key.csv`.

---
*Maintainers.*
- Build a package with `uv run python scripts/make_audit.py --cases <cases file> --out audit/<name>`.
- Score it with `uv run python scripts/audit_agreement.py audit/<name>`.

The sample takes every anchor once, with task types rotated so each type has the same count. Each item is shown in its hardest context: the 50-tool, high-density toolbox, at the conversation length it runs at. Tools from its low-density toolboxes are listed separately.
