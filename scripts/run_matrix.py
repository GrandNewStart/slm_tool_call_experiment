"""Run arms over the case matrix for one model.

Either start llama-server for a GGUF file, or attach to a running server with --url.
When it starts the server itself, each group of arms gets its own server with only the slots it uses
(Arm A: 1 slot; Arms B/C: 2 slots), so the recorded VRAM and latency belong to that arm alone.

Examples:
  uv run python scripts/run_matrix.py --gguf models/qwen-4b.Q4_K_M.gguf --model qwen-4b --arms A B C_k0 C_k2
  uv run python scripts/run_matrix.py --url http://127.0.0.1:8080 --model qwen-4b --limit 40   # pilot slice
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import yaml

from slmtools.arms.base import make_arm
from slmtools.backend.llamacpp import LlamaClient, LlamaServer
from slmtools.catalog.build import Catalog
from slmtools.runner import Runner, fingerprint, load_cases
from slmtools.telemetry.gpu import gpu_name, llama_log_buffers

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def slots_for(arm_spec: dict) -> int:
    """Slots an arm actually uses: the monolithic agent needs one, router + validator need two."""
    return 1 if arm_spec["kind"] == "monolithic" else 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model id (as in configs/models.yaml)")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--gguf", type=Path, help="start llama-server with this GGUF (default: from configs/models.yaml)")
    ap.add_argument("--url", help="attach to a running llama-server instead")
    ap.add_argument("--cases", type=Path, default=ROOT / "data" / "cases" / "cases_v1.jsonl")
    ap.add_argument("--arms", nargs="*", help="arm ids to run (default: all in matrix.yaml)")
    ap.add_argument("--limit", type=int, help="pilot: sample this many cases per task type (seeded)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "raw")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--llama-server", default="llama-server", help="path to the llama-server binary")
    args = ap.parse_args()

    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    mcfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    spec = next((dict(m, tier=t) for t, ms in mcfg["tiers"].items() for m in ms if m["id"] == args.model), {})
    if not args.gguf and not args.url and spec:
        args.gguf = ROOT / mcfg.get("models_dir", "models") / spec["file"]
    hw = yaml.safe_load((ROOT / "configs" / "hardware.yaml").read_text())["llama_server"]
    cat = Catalog.load(ROOT / "data" / "catalog" / "catalog.jsonl")
    cases = load_cases(args.cases)
    if args.limit:
        rng = random.Random(matrix["seed"])
        by_task: dict[str, list] = {}
        for c in cases:
            by_task.setdefault(c.task_type, []).append(c)
        cases = [c for task in sorted(by_task) for c in rng.sample(by_task[task], min(args.limit, len(by_task[task])))]

    arm_specs = [a for a in matrix["arms"] if not args.arms or a["id"] in args.arms]
    out_dir = args.out / f"{args.model}.{args.quant}"
    meta = {"cases": str(args.cases), "n_cases": len(cases), "arms": [a["id"] for a in arm_specs],
            "decoding": matrix["decoding"], "gpu": gpu_name(), "tier": spec.get("tier"),
            "model_spec": {k: spec.get(k) for k in ("repo", "revision", "file", "sha256", "chat_template_kwargs")}}
    extra = {"chat_template_kwargs": spec["chat_template_kwargs"]} if spec.get("chat_template_kwargs") else {}

    def go(url: str, specs: list[dict]) -> None:
        client = LlamaClient(url, decoding={k: v for k, v in matrix["decoding"].items() if v is not None
                                            and k != "grammar"} | {"seed": matrix["seed"]} | extra)
        meta["server_props"] = {k: v for k, v in client.props().items() if k in ("model_path", "n_ctx", "build_info",
                                                                                   "total_slots", "chat_template")}
        arms = [make_arm(a, client, cat, matrix["lazy"]) for a in specs]
        Runner(arms, out_dir, args.model, args.quant, matrix["seed"], fingerprint(args.cases), meta).run(cases)

    if args.url:
        go(args.url, arm_specs)
        return
    if not args.gguf:
        raise SystemExit("give --gguf or --url")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta["gguf_sha256"] = sha256_file(args.gguf)
    if spec and meta["gguf_sha256"] != spec["sha256"]:
        raise SystemExit(f"{args.gguf} does not match the pinned sha256 for {args.model}")
    groups: dict[int, list[dict]] = {}
    for a in arm_specs:
        groups.setdefault(slots_for(a), []).append(a)
    for n_slots, specs in sorted(groups.items()):
        log = out_dir / f"llama-server.np{n_slots}.log"
        # llama-server splits -c evenly over the slots (the KV cache is not unified with -np > 1).
        server = LlamaServer(args.gguf, port=args.port, ctx_size=hw["ctx_per_slot"] * n_slots, parallel=n_slots,
                             n_gpu_layers=hw["n_gpu_layers"], flash_attn="on" if hw["flash_attn"] else "off",
                             log_path=log, binary=args.llama_server)
        meta.update(arms=[a["id"] for a in specs], slots=n_slots, ctx_per_slot=hw["ctx_per_slot"],
                    server_args=server.describe(), llama_server_version=server.version())
        with server:
            meta["vram_buffers_mib"] = llama_log_buffers(log)
            go(f"http://127.0.0.1:{args.port}", specs)


if __name__ == "__main__":
    main()
