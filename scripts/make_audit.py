"""Build a human-audit package for a case file (see AUDIT.md).

  uv run python scripts/make_audit.py --cases data/cases/cases_vtest.jsonl --out audit/test
  uv run python scripts/make_audit.py --cases data/cases/cases_vdev3.jsonl --out audit/practice --per-task 2

The audit unit is an *item*: one authored request (anchor x task type). Every generated case of an item
shares its wording and gold answer, so an item is shown once, in its hardest context: the N=50
high-density case (all same-family siblings, including the near-miss trap), at the conversation length the
item is run at. Tools that appear only in the item's low-density toolboxes are listed separately, so
"no tool fits" can be checked against every toolbox the request appears in.

Writes:
  booklet.html            self-contained, no server needed; the answer key of each item is hidden until
                          the annotator has written a blind answer
  annotator_A.csv / _B.csv  one row per item to fill in
  key.csv                 item -> case id, task type (for the agreement script; annotators do not open it)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["single", "near_miss", "arg_repair", "abstention"]
CATEGORIES = ["ambiguous", "wrong_gold", "matcher_too_strict", "matcher_too_loose", "history_conflict",
              "unnatural_or_unclear", "outside_knowledge", "other"]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def coarse(t: dict) -> str:
    props = t["parameters"].get("properties", {})
    req = set(t["parameters"].get("required", []))
    return f"{t['name']}({', '.join(k + '*' if k in req else k for k in props)}) | {t.get('intent') or t['description'][:90]}"


def pick_items(cases: list[dict], per_task: int | None, seed: int) -> list[dict]:
    """One display case per (anchor, task). Sample: every anchor once, task types balanced by rotation
    (anchor i gets TASKS[(i + offset) % 4]); with --per-task, a seeded random subset of at most that many
    items per task (stratified by task, random within it)."""
    by = {}
    for c in cases:
        by.setdefault((c["anchor"], c["task_type"]), []).append(c)
    anchors = sorted({a for a, _ in by})
    rng = random.Random(seed)
    offset = rng.randrange(4)
    chosen = []
    for i, a in enumerate(anchors):
        task = TASKS[(i + offset) % 4]
        if (a, task) in by:
            chosen.append((a, task))
    if per_task:
        # Random within each task type: iterate in a seeded random order, not alphabetical anchor order,
        # so the capped sample isn't concentrated in the families whose anchor ids sort first.
        pool = chosen[:]
        rng.shuffle(pool)
        keep, seen = [], {t: 0 for t in TASKS}
        for a, t in pool:
            if seen[t] < per_task:
                keep.append((a, t))
                seen[t] += 1
        chosen = keep
    items = []
    for a, t in chosen:
        group = by[(a, t)]
        hi = [c for c in group if c["density"] == "high"]
        show = max(hi or group, key=lambda c: c["n"])
        low_tools = set().union(*[set(c["tools"]) for c in group if c["density"] == "low"]) if any(
            c["density"] == "low" for c in group) else set()
        items.append({"case": show, "extra_tools": sorted(low_tools - set(show["tools"]))})
    rng.shuffle(items)  # order unrelated to anchor or task type
    for i, it in enumerate(items, 1):
        it["item"] = f"I{i:03d}"
    return items


def render(items: list[dict], catalog: dict, title: str) -> str:
    e = html.escape
    parts = []
    for it in items:
        c = it["case"]
        conv = []
        for k, m in enumerate(c["messages"]):
            final = k == len(c["messages"]) - 1
            who = f"tool result ({m.get('tool_name')})" if m["role"] == "tool" else m["role"]
            conv.append(f"<div class='msg {m['role']}{' final' if final else ''}'><div class='who'>{e(who)}"
                        f"{' &middot; THE REQUEST TO JUDGE' if final else ''}</div><div class='body'>{e(m['content'])}</div></div>")

        def tool_rows(names):
            return "".join(
                f"<details class='tool'><summary><code>{e(coarse(catalog[n]) if n in catalog else n)}</code></summary>"
                f"<pre>{e(json.dumps({k: catalog[n][k] for k in ('name', 'description', 'parameters')}, indent=2))}</pre></details>"
                for n in names)
        meta = c.get("meta", {})
        facts = "".join(f"<div>{e(k)}</div><div>{e(json.dumps(v) if not isinstance(v, str) else v)}</div>"
                        for k, v in meta.items())
        parts.append(f"""
<section class='item' id='{it['item']}'>
  <h2>{it['item']}</h2>
  <h3>Conversation <span class='muted'>({c['t']} user turn{'s' if c['t'] > 1 else ''}; earlier assistant turns and tool results are fixed and correct)</span></h3>
  {''.join(conv)}
  <h3>Toolbox <span class='muted'>({len(c['tools'])} tools; click a tool for its full schema; * = required)</span></h3>
  {tool_rows(c['tools'])}
  {f"<h3>Also in other toolboxes this request appears with <span class='muted'>(low-density variants)</span></h3>{tool_rows(it['extra_tools'])}" if it['extra_tools'] else ''}
  <div class='step'><b>Step 1.</b> Write your own answer in your CSV (<code>blind_answer</code>) <i>before</i> opening the answer key:
    the tool call you would make, e.g. <code>edit_ticket(ticket_id=2305, updates={{priority: 3}})</code>, or <code>NONE</code>.</div>
  <details class='key'><summary><b>Step 2.</b> Open the answer key</summary>
    <div class='kv'><div>task type</div><div><b>{e(c['task_type'])}</b></div>{facts}</div>
    <h3>Gold answer</h3><pre>{e(json.dumps(c['gold'], indent=2))}</pre>
    {f"<h3>Also accepted</h3><pre>{e(json.dumps(c['alt_gold'], indent=2))}</pre>" if c.get('alt_gold') else ''}
    <p class='muted'>Then fill in <code>blind_match</code>, <code>verdict</code>, <code>category</code> and <code>note</code> for {it['item']}.</p>
  </details>
</section>""")
    nav = " ".join(f"<a href='#{it['item']}'>{it['item']}</a>" for it in items)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{e(title)}</title>
<style>
 body {{ font: 14px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; max-width: 980px; margin: 0 auto; padding: 20px; color: #1d1d1b; }}
 .item {{ border: 1px solid #ddd; border-radius: 10px; padding: 14px 18px; margin: 18px 0; }}
 h2 {{ margin: 0 0 6px; }} h3 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #666; margin: 14px 0 4px; }}
 .muted {{ color: #777; text-transform: none; letter-spacing: 0; }}
 .msg {{ border-left: 3px solid #ccc; padding: 3px 10px; margin: 5px 0; }} .msg.user {{ border-color: #8aa9c9; }}
 .msg.tool {{ border-color: #d8c48a; }} .msg.final {{ border-color: #2f5d8a; background: #eef3f9; }}
 .msg.assistant .body, .msg.tool .body {{ font: 12px/1.4 ui-monospace, Menlo, monospace; color: #444; }}
 .who {{ font-size: 11px; color: #777; text-transform: uppercase; }} .body {{ white-space: pre-wrap; word-break: break-word; }}
 details.tool summary {{ cursor: pointer; font-size: 12.5px; }} pre {{ background: #f6f6f3; border: 1px solid #e3e2dd; border-radius: 6px; padding: 8px; white-space: pre-wrap; font-size: 12px; }}
 .step {{ margin-top: 12px; padding: 8px 10px; background: #fbf1d9; border-radius: 6px; }}
 details.key {{ margin-top: 8px; padding: 8px 10px; background: #eef6f0; border-radius: 6px; }} details.key summary {{ cursor: pointer; }}
 .kv {{ display: grid; grid-template-columns: max-content 1fr; gap: 2px 14px; font-size: 13px; margin-top: 8px; }}
 nav {{ font-size: 12px; line-height: 2; }} nav a {{ margin-right: 6px; }}
</style></head><body>
<h1>{e(title)}</h1>
<p>{len(items)} items. Follow AUDIT.md. Do not open <code>key.csv</code> or any model results while auditing.</p>
<nav>{nav}</nav>
{''.join(parts)}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-task", type=int, help="cap items per task type (e.g. 2 for a practice set)")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    catalog = {t["name"]: t for t in load(ROOT / "data" / "catalog" / "catalog.jsonl")}
    items = pick_items(load(args.cases), args.per_task, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "booklet.html").write_text(render(items, catalog, f"Dataset audit: {args.cases.name}"), encoding="utf-8")
    for who in ("A", "B"):
        with (args.out / f"annotator_{who}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", "blind_answer", "blind_match (yes/no)", "verdict (ok/fix)",
                        f"category (if fix: {'|'.join(CATEGORIES)})", "note"])
            for it in sorted(items, key=lambda x: x["item"]):
                w.writerow([it["item"], "", "", "", "", ""])
    with (args.out / "key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "case_id", "anchor", "task_type"])
        for it in sorted(items, key=lambda x: x["item"]):
            c = it["case"]
            w.writerow([it["item"], c["id"], c["anchor"], c["task_type"]])
    counts = {t: sum(it["case"]["task_type"] == t for it in items) for t in TASKS}
    print(f"{len(items)} items {counts} -> {args.out}")


if __name__ == "__main__":
    main()
