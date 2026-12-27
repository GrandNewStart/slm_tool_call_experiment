"""Download the pinned GGUF files from configs/models.yaml and verify their sha256.

Usage: uv run python scripts/download_models.py [--tier small] [--id qwen3.5-4b]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_models() -> tuple[dict, list[dict]]:
    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    models = [dict(m, tier=tier) for tier, ms in cfg["tiers"].items() for m in ms]
    return cfg, models


def model_path(cfg: dict, m: dict) -> Path:
    return ROOT / cfg.get("models_dir", "models") / m["file"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier")
    ap.add_argument("--id", nargs="*")
    args = ap.parse_args()
    cfg, models = load_models()
    for m in models:
        if (args.tier and m["tier"] != args.tier) or (args.id and m["id"] not in args.id):
            continue
        path = model_path(cfg, m)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == m["size_bytes"]):
            url = f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"
            print(f"downloading {m['id']} ({m['size_bytes'] / 2**30:.2f} GiB)", flush=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        digest = sha256(path)
        if digest != m["sha256"]:
            raise SystemExit(f"sha256 mismatch for {m['id']}: {digest}")
        print(f"ok {m['id']} {path}")


if __name__ == "__main__":
    main()
