"""Browse run results in a local web interface.

  uv run python scripts/browse_results.py            # then open http://127.0.0.1:8765
  uv run python scripts/browse_results.py --port 9000 --results results

Reads every run folder under results/ (results/<run>/<model>.<quant>/<arm>.jsonl + run_meta.json), its scored
CSV if present (results/<run>_scored/scored_episodes.csv), the case file each run used (from run_meta) and the
tool catalog. Runs that used the same case file are grouped into one dataset, so arms from different run
folders can be compared on the same case. Standard library only; binds to 127.0.0.1.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("browse_results.html")
TASKS = ["single", "near_miss", "arg_repair", "abstention"]

# Arms kept for the record but superseded; shown with a note.
SUPERSEDED = {
    ("dev3_diag", "B_oracle"): "flawed oracle (placeholder 'none' draft, Ministral template tokens); see dev3_oracle2",
    ("dev3_diag", "C_oracle"): "flawed oracle (placeholder 'none' draft, Ministral template tokens); see dev3_oracle2",
}
FLOATS = {"latency_ms", "prompt_tokens", "completion_tokens", "cached_tokens", "validator_ttft_ms",
          "validator_prompt_tokens", "validator_cached_tokens", "router_ttft_ms", "agent_ttft_ms", "n", "t"}


def _bool(v: str):
    return {"True": True, "False": False, "true": True, "false": False}.get(v, None if v == "" else v)


class Store:
    def __init__(self, results: Path):
        self.catalog = {}
        cat = ROOT / "data" / "catalog" / "catalog.jsonl"
        if cat.exists():
            for line in cat.read_text().splitlines():
                if line.strip():
                    t = json.loads(line)
                    self.catalog[t["name"]] = t
        self.cases: dict[str, dict[str, dict]] = {}  # dataset -> case_id -> case
        self.runs: list[dict] = []
        self.episodes: list[dict] = []  # flat list of summary rows
        self.raw: dict[tuple[str, str], dict] = {}  # (run, key) -> raw row
        self.scored: dict[tuple[str, str], dict] = {}
        for run_dir in sorted(p for p in results.iterdir() if p.is_dir() and not p.name.endswith("_scored")):
            self._load_run(run_dir, results)

    def _dataset(self, cases_path: str) -> str:
        name = Path(cases_path.replace("\\", "/")).name
        if name not in self.cases:
            p = ROOT / "data" / "cases" / name
            self.cases[name] = {}
            if p.exists():
                for line in p.read_text().splitlines():
                    if line.strip():
                        c = json.loads(line)
                        self.cases[name][c["id"]] = c
        return name

    def _load_run(self, run_dir: Path, results: Path) -> None:
        model_dirs = [d for d in run_dir.iterdir() if d.is_dir() and (d / "run_meta.json").exists()]
        if not model_dirs:
            return
        scored_csv = results / f"{run_dir.name}_scored" / "scored_episodes.csv"
        scored = {}
        if scored_csv.exists():
            with scored_csv.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    scored[row["key"]] = row
        run = {"run": run_dir.name, "models": [], "arms": set(), "episodes": 0, "scored": bool(scored),
               "dataset": None, "meta": {}}
        for md in sorted(model_dirs):
            metas = json.loads((md / "run_meta.json").read_text(encoding="utf-8"))
            metas = metas if isinstance(metas, list) else [metas]
            dataset = self._dataset(metas[0].get("cases", ""))
            run["dataset"] = dataset
            model = md.name.rsplit(".", 1)[0]
            run["models"].append(model)
            m0 = metas[-1]
            run["meta"][model] = {"llama_server_version": m0.get("llama_server_version"),
                                  "model_spec": m0.get("model_spec"), "decoding": m0.get("decoding"),
                                  "groups": [{"arms": m.get("arms"), "slots": m.get("slots"),
                                              "ctx_per_slot": m.get("ctx_per_slot"),
                                              "vram_buffers_mib": m.get("vram_buffers_mib")} for m in metas]}
            for f in sorted(md.glob("*.jsonl")):
                for line in f.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    key = (run_dir.name, r["key"])
                    self.raw[key] = r
                    s = scored.get(r["key"], {})
                    self.scored[key] = s
                    case = self.cases[dataset].get(r["case_id"], {})
                    last_user = case.get("messages", [{}])[-1].get("content", "") if case else ""
                    self.episodes.append({
                        "run": run_dir.name, "key": r["key"], "dataset": dataset, "model": model, "arm": r["arm"],
                        "case_id": r["case_id"], "anchor": case.get("anchor", r["case_id"].split("-")[0]),
                        "task_type": case.get("task_type"), "n": case.get("n"), "density": case.get("density"),
                        "t": case.get("t"), "label": s.get("label") or ("error" if r.get("error") else "unscored"),
                        "router_label": s.get("router_label") or None,
                        "exact": _bool(s.get("exact_match", "")), "tool_ok": _bool(s.get("tool_ok", "")),
                        "latency_ms": round(r.get("latency_ms") or 0.0),
                        "history_dependent": _bool(s.get("history_dependent", "")),
                        "superseded": SUPERSEDED.get((run_dir.name, r["arm"])),
                        "_blob": " ".join([r["case_id"], last_user, r.get("final_raw") or "",
                                           r.get("router_raw") or ""]).lower(),
                    })
                    run["arms"].add(r["arm"])
                    run["episodes"] += 1
        run["arms"] = sorted(run["arms"])
        self.runs.append(run)

    # ------------------------------------------------------------------ API
    def datasets(self):
        out = defaultdict(lambda: {"runs": [], "episodes": 0, "cases": 0})
        for r in self.runs:
            d = out[r["dataset"]]
            d["runs"].append({k: r[k] for k in ("run", "models", "arms", "episodes", "scored")})
            d["episodes"] += r["episodes"]
            d["cases"] = len(self.cases.get(r["dataset"], {}))
        return [{"dataset": k, **v} for k, v in sorted(out.items(), key=lambda kv: kv[0], reverse=True)]

    def summary(self, dataset: str, by: str = "task_type"):
        groups = defaultdict(list)
        for e in self.episodes:
            if e["dataset"] == dataset:
                groups[(e["model"], e["arm"], e["run"])].append(e)
        rows = []
        for (model, arm, run), es in sorted(groups.items()):
            sc = [e for e in es if e["exact"] is not None]
            row = {"model": model, "arm": arm, "run": run, "episodes": len(es),
                   "superseded": es[0]["superseded"],
                   "exact": _mean([e["exact"] for e in sc]),
                   "tool_ok": _mean([e["tool_ok"] for e in sc if e["tool_ok"] is not None]),
                   "latency_p50_ms": round(statistics.median([e["latency_ms"] for e in es])) if es else None,
                   "by": {}}
            keys = TASKS if by == "task_type" else sorted({e[by] for e in sc}, key=lambda x: (x is None, x))
            for k in keys:
                sub = [e["exact"] for e in sc if e[by] == k]
                row["by"][str(k)] = {"exact": _mean(sub), "n": len(sub)}
            rows.append(row)
        return {"by": by, "rows": rows}

    def list_episodes(self, q: dict[str, str]):
        def keep(e):
            for f in ("dataset", "run", "model", "arm", "task_type", "density", "label", "router_label", "anchor"):
                if q.get(f) and str(e[f]) != q[f]:
                    return False
            for f in ("n", "t"):
                if q.get(f) and str(e[f]) != q[f]:
                    return False
            if q.get("hd") == "1" and not e["history_dependent"]:
                return False
            if q.get("q") and q["q"].lower() not in e["_blob"]:
                return False
            if q.get("hide_superseded") == "1" and e["superseded"]:
                return False
            return True
        rows = [e for e in self.episodes if keep(e)]
        rows.sort(key=lambda e: (e["case_id"], e["model"], e["arm"]))
        off, lim = int(q.get("offset", 0)), int(q.get("limit", 100))
        return {"total": len(rows), "rows": [_public(e) for e in rows[off:off + lim]],
                "facets": {f: _counts(rows, f) for f in ("label", "router_label", "task_type", "arm", "model")}}

    def episode(self, run: str, key: str):
        r = self.raw.get((run, key))
        if r is None:
            return None
        e = next(x for x in self.episodes if x["run"] == run and x["key"] == key)
        case = self.cases.get(e["dataset"], {}).get(r["case_id"])
        return {"summary": _public(e), "raw": r, "scored": self.scored.get((run, key), {}), "case": case,
                "coarse": {n: _coarse(self.catalog.get(n)) for n in (case or {}).get("tools", [])}}

    def compare(self, dataset: str, case_id: str, model: str | None):
        es = [e for e in self.episodes if e["dataset"] == dataset and e["case_id"] == case_id
              and (not model or e["model"] == model)]
        es.sort(key=lambda e: (e["model"], e["arm"], e["run"]))
        return {"case": self.cases.get(dataset, {}).get(case_id),
                "episodes": [{"summary": _public(e), "raw": self.raw[(e["run"], e["key"])]} for e in es]}

    def contrast(self, dataset: str, model: str, a1: str, s1: str, a2: str, s2: str, task: str | None):
        """Cases where arm a1 has status s1 and arm a2 has status s2 (status: correct|wrong)."""
        by = defaultdict(dict)
        for e in self.episodes:
            if e["dataset"] == dataset and e["model"] == model and e["exact"] is not None and not e["superseded"]:
                if not task or e["task_type"] == task:
                    by[e["case_id"]][e["arm"]] = e
        want = lambda e, s: e["exact"] if s == "correct" else not e["exact"]
        out = [{"case_id": cid, "task_type": arms[a1]["task_type"], "a1": _public(arms[a1]), "a2": _public(arms[a2])}
               for cid, arms in sorted(by.items()) if a1 in arms and a2 in arms
               and want(arms[a1], s1) and want(arms[a2], s2)]
        return {"total": len(out), "rows": out}


def _mean(xs):
    xs = [bool(x) for x in xs]
    return round(sum(xs) / len(xs), 3) if xs else None


def _counts(rows, f):
    c = defaultdict(int)
    for r in rows:
        c[str(r[f])] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def _public(e):
    return {k: v for k, v in e.items() if not k.startswith("_")}


def _coarse(t):
    if not t:
        return None
    props = t["parameters"].get("properties", {})
    req = set(t["parameters"].get("required", []))
    args = ", ".join(f"{k}*" if k in req else k for k in props)
    return {"line": f"{t['name']}({args}) | {t.get('intent') or t['description'][:80]}", "family": t.get("family"),
            "schema": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/datasets":
                    return self._json(store.datasets())
                if u.path == "/api/summary":
                    return self._json(store.summary(q["dataset"], q.get("by", "task_type")))
                if u.path == "/api/episodes":
                    return self._json(store.list_episodes(q))
                if u.path == "/api/episode":
                    ep = store.episode(q["run"], q["key"])
                    return self._json(ep) if ep else self._json({"error": "not found"}, 404)
                if u.path == "/api/compare":
                    return self._json(store.compare(q["dataset"], q["case_id"], q.get("model")))
                if u.path == "/api/contrast":
                    return self._json(store.contrast(q["dataset"], q["model"], q["a1"], q["s1"], q["a2"], q["s2"],
                                                     q.get("task")))
                if u.path == "/api/run_meta":
                    return self._json([r for r in store.runs if r["dataset"] == q["dataset"]])
                return self._json({"error": "unknown path"}, 404)
            except KeyError as e:
                return self._json({"error": f"missing parameter {e}"}, 400)
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    store = Store(args.results)
    print(f"loaded {len(store.episodes)} episodes from {len(store.runs)} runs "
          f"({', '.join(r['run'] for r in store.runs)})")
    print(f"open http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store)).serve_forever()


if __name__ == "__main__":
    main()
