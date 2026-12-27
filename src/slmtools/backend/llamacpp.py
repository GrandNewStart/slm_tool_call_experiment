"""llama.cpp `llama-server` client and process manager.

- Uses the OpenAI-compatible /v1/chat/completions endpoint with the model's own chat template
  (`--jinja`), plus llama.cpp extensions: `id_slot` (pin a request to a slot), `cache_prompt`
  (reuse the slot's KV prefix), and the `timings` object in the response.
- Slot 0 serves the main agent (Arm A / router); slot 1 serves the validator, so the validator's
  static system prefix stays resident in its own slot (Arm B prefix caching).
- `erase_slot` empties a slot's KV cache, which is how cold-cache TTFT is measured.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from slmtools.types import Message

ROUTER_SLOT = 0
VALIDATOR_SLOT = 1


@dataclass
class CallStats:
    role: str  # "agent" | "router" | "validator"
    slot: int
    prompt_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens served from the slot's KV cache
    completion_tokens: int = 0
    prompt_ms: float = 0.0  # server-side prompt processing time (= TTFT minus network)
    predicted_ms: float = 0.0
    wall_ms: float = 0.0  # client-observed end-to-end time
    finish_reason: str | None = None
    reasoning_chars: int = 0  # length of any reasoning trace the server split off (must stay 0: thinking is off)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Completion:
    text: str
    stats: CallStats
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def to_chat(system: str, messages: list[Message]) -> list[dict[str, str]]:
    """Map our history to strictly alternating chat messages.

    Tool results are folded into the *next* user message (prefixed `TOOL_RESULT (<tool>):`), so
    every model sees the same structure and templates that require user/assistant alternation work.
    """
    out = [{"role": "system", "content": system}]
    pending: list[str] = []
    for m in messages:
        if m.role == "tool":
            pending.append(f"TOOL_RESULT ({m.tool_name}): {m.content}")
        elif m.role == "user":
            content = "\n".join(pending + [m.content]) if pending else m.content
            pending = []
            out.append({"role": "user", "content": content})
        else:
            if pending:  # tool result with no following user turn: attach as its own user message
                out.append({"role": "user", "content": "\n".join(pending)})
                pending = []
            out.append({"role": "assistant", "content": m.content})
    if pending:
        out.append({"role": "user", "content": "\n".join(pending)})
    return out


class LlamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 600.0,
                 decoding: dict[str, Any] | None = None, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(timeout=timeout, transport=transport)
        self.decoding = {"temperature": 0.0, "top_k": 1, "max_tokens": 512, "seed": 0} | (decoding or {})

    def chat(self, messages: list[dict[str, str]], slot: int, role: str, cache_prompt: bool = True) -> Completion:
        body = {"messages": messages, "id_slot": slot, "cache_prompt": cache_prompt, **self.decoding}
        t0 = time.perf_counter()
        r = self.http.post(f"{self.base_url}/v1/chat/completions", json=body)
        wall = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        stats = CallStats(
            role=role, slot=slot,
            prompt_tokens=usage.get("prompt_tokens", timings.get("prompt_n", 0) + timings.get("cache_n", 0)),
            cached_tokens=timings.get("cache_n", usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
            completion_tokens=usage.get("completion_tokens", timings.get("predicted_n", 0)),
            prompt_ms=timings.get("prompt_ms", 0.0), predicted_ms=timings.get("predicted_ms", 0.0),
            wall_ms=wall, finish_reason=choice.get("finish_reason"),
            reasoning_chars=len(choice["message"].get("reasoning_content") or ""),
        )
        return Completion(text=choice["message"].get("content") or "", stats=stats, raw=data)

    def apply_template(self, messages: list[dict[str, str]]) -> str:
        """Render messages with the server's chat template exactly as /v1/chat/completions would for a
        normal request (generation prompt appended, same chat_template_kwargs)."""
        body: dict[str, Any] = {"messages": messages}
        if "chat_template_kwargs" in self.decoding:
            body["chat_template_kwargs"] = self.decoding["chat_template_kwargs"]
        r = self.http.post(f"{self.base_url}/apply-template", json=body)
        r.raise_for_status()
        return r.json()["prompt"]

    def complete(self, prompt: str, slot: int, role: str, cache_prompt: bool = True) -> Completion:
        """Raw-text completion (/completion, no chat template). Used by the oracle arms to continue a
        prefilled reply without the template inserting anything between the prompt and the prefill."""
        d = {k: v for k, v in self.decoding.items() if k not in ("chat_template_kwargs", "max_tokens")}
        body = {"prompt": prompt, "id_slot": slot, "cache_prompt": cache_prompt,
                "n_predict": self.decoding.get("max_tokens", 512), **d}
        t0 = time.perf_counter()
        r = self.http.post(f"{self.base_url}/completion", json=body)
        wall = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        data = r.json()
        timings = data.get("timings", {})
        stats = CallStats(
            role=role, slot=slot,
            prompt_tokens=timings.get("prompt_n", 0) + timings.get("cache_n", 0),
            cached_tokens=timings.get("cache_n", data.get("tokens_cached", 0)),
            completion_tokens=timings.get("predicted_n", 0),
            prompt_ms=timings.get("prompt_ms", 0.0), predicted_ms=timings.get("predicted_ms", 0.0),
            wall_ms=wall, finish_reason=data.get("stop_type"),
        )
        return Completion(text=data.get("content") or "", stats=stats, raw=data)

    def erase_slot(self, slot: int) -> None:
        self.http.post(f"{self.base_url}/slots/{slot}?action=erase").raise_for_status()

    def tokenize(self, text: str) -> int:
        r = self.http.post(f"{self.base_url}/tokenize", json={"content": text})
        r.raise_for_status()
        return len(r.json()["tokens"])

    def props(self) -> dict[str, Any]:
        return self.http.get(f"{self.base_url}/props").json()

    def metrics(self) -> dict[str, float]:
        """Parse the Prometheus /metrics endpoint (requires --metrics)."""
        out = {}
        for line in self.http.get(f"{self.base_url}/metrics").text.splitlines():
            if line and not line.startswith("#"):
                key, _, val = line.rpartition(" ")
                try:
                    out[key] = float(val)
                except ValueError:
                    pass
        return out

    def health(self) -> bool:
        try:
            return self.http.get(f"{self.base_url}/health").status_code == 200
        except httpx.HTTPError:
            return False


class LlamaServer:
    """Start/stop a llama-server process (one per model under test)."""

    def __init__(self, model_path: Path, port: int = 8080, ctx_size: int = 65536, parallel: int = 2,
                 n_gpu_layers: int = 999, flash_attn: str = "on", extra_args: list[str] | None = None,
                 log_path: Path | None = None, binary: str = "llama-server", cache_ram_mib: int = 0,
                 slot_save_path: Path | None = None):
        """`cache_ram_mib=0` disables llama.cpp's host-RAM prompt cache (on by default since 2025), so prefix
        reuse only happens within a slot -- the mechanism Arm B relies on -- and cold/warm TTFT is controlled.
        `slot_save_path` enables the /slots actions (needed for erase)."""
        self.binary = shutil.which(binary) or binary
        slot_dir = slot_save_path or Path(tempfile.mkdtemp(prefix="llama-slots-"))
        self.args = [
            self.binary, "-m", str(model_path), "--port", str(port), "-c", str(ctx_size), "-np", str(parallel),
            "-ngl", str(n_gpu_layers), "-fa", flash_attn, "--jinja", "--metrics", "--slots", "--no-webui",
            "--cache-ram", str(cache_ram_mib), "--slot-save-path", str(slot_dir), "-lv", "4",  # 4: logs buffer sizes
            *(extra_args or []),
        ]
        self.port = port
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self, timeout: float = 600.0) -> None:
        log = open(self.log_path, "w") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.args, stdout=log, stderr=subprocess.STDOUT)
        client = LlamaClient(f"http://127.0.0.1:{self.port}")
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log_path}")
            if client.health():
                return
            time.sleep(0.5)
        self.stop()
        raise TimeoutError("llama-server did not become healthy")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def version(self) -> str:
        out = subprocess.run([self.binary, "--version"], capture_output=True, text=True)
        return (out.stdout + out.stderr).strip().splitlines()[0]

    def describe(self) -> str:
        return json.dumps(self.args)
