"""Score a completed audit (see AUDIT.md).

  uv run python scripts/audit_agreement.py audit/test

Reads annotator_A.csv, annotator_B.csv and key.csv from the audit folder and reports:
- completeness (every item has a blind answer, blind_match and verdict);
- inter-annotator agreement on ok/fix: raw agreement and Cohen's kappa, overall and per task type;
- blind-answer match rate: how often each annotator independently produced the gold answer;
- the adjudication list: every item either annotator marked fix, or whose blind answer missed the gold.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    out = {}
    for r in rows[1:]:
        if r and r[0].strip():
            r = (r + [""] * 6)[:6]
            out[r[0].strip()] = {"blind": r[1].strip(), "match": r[2].strip().lower(),
                                 "verdict": r[3].strip().lower(), "category": r[4].strip(), "note": r[5].strip()}
    return out


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    d = Path(sys.argv[1])
    A, B = read(d / "annotator_A.csv"), read(d / "annotator_B.csv")
    with (d / "key.csv").open(newline="", encoding="utf-8") as f:
        key = {r["item"]: r for r in csv.DictReader(f)}
    problems = []
    for who, ann in (("A", A), ("B", B)):
        for item in key:
            r = ann.get(item)
            if not r or not r["blind"] or r["match"] not in ("yes", "no") or r["verdict"] not in ("ok", "fix"):
                problems.append(f"{who} {item}: incomplete")
            elif r["verdict"] == "fix" and not r["category"]:
                problems.append(f"{who} {item}: fix without a category")
    if problems:
        print("INCOMPLETE:\n  " + "\n  ".join(problems[:40]) + (f"\n  ... {len(problems) - 40} more" if len(problems) > 40 else ""))
    items = [i for i in key if i in A and i in B and A[i]["verdict"] in ("ok", "fix") and B[i]["verdict"] in ("ok", "fix")]
    va, vb = [A[i]["verdict"] for i in items], [B[i]["verdict"] for i in items]
    agree = sum(x == y for x, y in zip(va, vb)) / len(items) if items else float("nan")
    k = kappa(va, vb)
    print(f"\nItems scored: {len(items)} of {len(key)}")
    print(f"Verdict agreement (ok/fix): raw {agree:.3f}, Cohen's kappa {k:.3f}" if k is not None
          else f"Verdict agreement (ok/fix): raw {agree:.3f}, kappa undefined (no variation)")
    print(f"  fix rate: A {va.count('fix') / len(items):.3f}, B {vb.count('fix') / len(items):.3f}")
    for t in ("single", "near_miss", "arg_repair", "abstention"):
        sub = [i for i in items if key[i]["task_type"] == t]
        if sub:
            a, b = [A[i]["verdict"] for i in sub], [B[i]["verdict"] for i in sub]
            kt = kappa(a, b)
            print(f"  {t:<11} n={len(sub):<3} raw {sum(x == y for x, y in zip(a, b)) / len(sub):.3f}  "
                  f"kappa {'n/a' if kt is None else f'{kt:.3f}'}  blind match A {sum(A[i]['match'] == 'yes' for i in sub) / len(sub):.3f}"
                  f" B {sum(B[i]['match'] == 'yes' for i in sub) / len(sub):.3f}")
    for who, ann in (("A", A), ("B", B)):
        m = [ann[i]["match"] == "yes" for i in items]
        print(f"Blind-answer match rate {who}: {sum(m) / len(m):.3f}" if m else "")
    print("\nAdjudication list (fix by either annotator, or a blind answer that missed the gold):")
    for i in sorted(key):
        a, b = A.get(i, {}), B.get(i, {})
        if "fix" in (a.get("verdict"), b.get("verdict")) or "no" in (a.get("match"), b.get("match")):
            print(f"  {i} [{key[i]['task_type']}, {key[i]['case_id']}]")
            for who, r in (("A", a), ("B", b)):
                if r:
                    print(f"     {who}: verdict={r['verdict'] or '-'} match={r['match'] or '-'} category={r['category'] or '-'} "
                          f"blind={r['blind'][:80]!r} note={r['note'][:120]!r}")


if __name__ == "__main__":
    main()
