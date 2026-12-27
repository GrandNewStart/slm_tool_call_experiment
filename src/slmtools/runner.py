"""Resumable matrix executor: one JSONL row per (case, arm, model) episode.

Episodes are keyed by a hash of (case id, arm, model id, quant, seed, prompt+dataset fingerprint);
rerunning skips keys already present, so a crash or a stopped run resumes where it left off.
Cases are processed grouped by toolbox, as a deployed agent with a fixed toolbox would see them,
so the static system prefix is naturally reused (cache hits are logged per call, never assumed).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from slmtools import prompts
from slmtools.arms.base import Arm, EpisodeResult
from slmtools.types import Case

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(cases_path: Path) -> str:
    h = hashlib.sha256()
    for name in ("arm_a", "router", "validator_b", "validator_c", "validator_user"):
        h.update(prompts.load(name).encode())
    for name in ("validator_b", "validator_c"):  # archived v0 prompts used by the ablation arms
        h.update(prompts.load(name, "v0").encode())
    h.update(prompts.load("validator_b", "hist").encode())  # B_hist diagnostic arm
    h.update(prompts.load("validator_c", "hist").encode())  # C_hist diagnostic arm (added after the test run)
    h.update(cases_path.read_bytes())
    return h.hexdigest()[:16]


def episode_key(case_id: str, arm: str, model: str, quant: str, seed: int, fp: str) -> str:
    return hashlib.sha256(json.dumps([case_id, arm, model, quant, seed, fp]).encode()).hexdigest()[:20]


def load_cases(path: Path) -> list[Case]:
    return [Case.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def order_cases(cases: Iterable[Case]) -> list[Case]:
    return sorted(cases, key=lambda c: (c.toolbox_id, c.t, c.id))


class Runner:
    def __init__(self, arms: list[Arm], out_dir: Path, model: str, quant: str, seed: int, fp: str,
                 meta: dict[str, Any] | None = None):
        self.arms, self.out_dir = arms, out_dir
        self.model, self.quant, self.seed, self.fp = model, quant, seed, fp
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "run_meta.json"
        runs = json.loads(meta_path.read_text()) if meta_path.exists() else []
        runs.append({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "quant": quant, "seed": seed,
                     "fingerprint": fp, "git_commit": git_commit(), **(meta or {})})
        meta_path.write_text(json.dumps(runs, indent=2) + "\n")

    def _done(self, path: Path) -> set[str]:
        if not path.exists():
            return set()
        return {json.loads(l)["key"] for l in path.read_text().splitlines() if l.strip()}

    def run(self, cases: list[Case], progress_every: int = 50) -> None:
        ordered = order_cases(cases)
        for arm in self.arms:
            path = self.out_dir / f"{arm.id}.jsonl"
            done = self._done(path)
            todo = [c for c in ordered
                    if episode_key(c.id, arm.id, self.model, self.quant, self.seed, self.fp) not in done]
            print(f"[{self.model}] arm {arm.id}: {len(done)} done, {len(todo)} to run", flush=True)
            with path.open("a") as f:
                for i, case in enumerate(todo, 1):
                    try:
                        res = arm.run(case)
                    except Exception as e:  # keep going; the error is recorded and scored as a failure
                        res = EpisodeResult(case.id, arm.id, "", "failed", None, error=f"{type(e).__name__}: {e}")
                    row = {"key": episode_key(case.id, arm.id, self.model, self.quant, self.seed, self.fp),
                           "model": self.model, "quant": self.quant, "seed": self.seed, **res.to_dict()}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if i % progress_every == 0:
                        print(f"  {arm.id}: {i}/{len(todo)}", flush=True)
