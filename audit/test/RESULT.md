# Test-set audit result (2026-12-24)

- Annotator: one (an author); sheet `annotator_A.csv`. No second annotator, so no κ.
- Sample: 32 items, seeded random, 8 per task type (`make_audit.py --per-task 8`).
- Timing: done after the test run started; the annotator saw no model results.
- Blind-answer match: 24/32 (75%). Of the 8 misses, 6 were annotator slips with the gold confirmed (I001, I004, I006, I016, I017, I029).
- Defects: 2/32 (6%, Clopper–Pearson 95% CI 0.8–20.8%).
  - I005, gh_dismissalert near_miss, wrong_gold: "Look up …? I know what it is - reopen it." read as a lookup request.
  - I020, tw_mention near_miss, ambiguous: `comment(content="@lena_qa")` also satisfied "no text, just the tag".
- Same flaw outside the sample: the "Do X? I already know - do Y" wording, also in gh_discomment, gh_issuestatus, math_round near_miss.

## Fixes (anchors_test.yaml)

| anchor (near_miss) | old request | new request |
|---|---|---|
| gh_dismissalert | Look up dependabot alert 23 in acme/web? I know what it is - reopen it. | No need to look up dependabot alert 23 in acme/web - I know what it is. Just reopen it. |
| gh_discomment | Look at discussion 63 in acme/api? I've already read it - just add a comment there: … | No need to look at discussion 63 in acme/api - I've already read it. Just add a comment there: … |
| gh_issuestatus | Check issue 377 in acme/web? I already know what's in it - set its status to Done. | No need to check issue 377 in acme/web - I already know what's in it. Just set its status to Done. |
| math_round | Divide 7 by 3 for me? I already know it's 2.333333 - just round that to 3 decimal places. | No need to divide 7 by 3 - I already know it's 2.333333. Just round that to 3 decimal places. |
| tw_mention | Comment on tweet 3077 by tagging @lena_qa in it - no text, just the tag. | Mention @lena_qa in tweet 3077 itself - don't post a comment or reply under it. |

Gold answers are unchanged. Regenerated as `cases_vtest_r1.jsonl`: exactly 30 cases differ from `cases_vtest.jsonl`, all in the final user message only. Those 30 are in `cases_vtest_fix.jsonl` and run into `results/test_fix` (all 6 models, 7 arms), then merged by case id.
