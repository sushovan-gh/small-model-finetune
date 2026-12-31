"""Local inference backends with a common timing and memory interface."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from smft.config import (
    BASE_DIR,
    MAX_NEW_TOKENS,
    MERGED_DIR,
    MODEL_FILES,
    OLLAMA_MODEL,
    SEED,
    THREADS,
    inference_adapter_dir,
)
from smft.encoding import render
from smft.storage import directory_bytes


@dataclass(frozen=True)
class Prediction:
    """Output and measurements for a single request."""

    text: str
    prompt_tokens: int
    output_tokens: int
    latency_s: float
    decode_tokens: int
    decode_s: float
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable record."""
        return asdict(self)


class Backend(Protocol):
    """Minimal interface that tests can implement with tiny fake models."""

    def generate(self, messages: list[dict[str, str]]) -> Prediction:
        """Generate one deterministic response."""
        ...

    def resources(self) -> dict[str, Any]:
        """Describe disk usage and runtime."""
        ...

    def memory_bytes(self) -> int:
        """Return current resident memory attributable to this backend."""
        ...

    def close(self) -> None:
        """Release resources."""
        ...


class MemoryMonitor:
    """Sample memory during inference to report a per-arm peak."""

    def __init__(self, backend: Backend, interval: float = 0.2) -> None:
        """Store the backend whose memory will be sampled."""
        self.backend = backend
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self) -> None:
        """Record one memory sample."""
        self.peak = max(self.peak, self.backend.memory_bytes())

    def _run(self) -> None:
        """Sample until the monitored evaluation ends."""
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self) -> MemoryMonitor:
        """Start sampling with an initial measurement."""
        self.sample()
        self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Take a final sample and stop the monitoring thread."""
        self.sample()
        self._stop.set()
        self._thread.join()


class TimingStreamer:
    """Capture generation timestamps to separate decoding from prompt processing."""

    def __init__(self) -> None:
        """Initialize an empty timestamp list."""
        self.first = True
        self.times: list[float] = []

    def put(self, value: Any) -> None:
        """Ignore the initial prompt tensor sent by transformers before decoding."""
        if self.first:
            self.first = False
        else:
            self.times.append(time.perf_counter())

    def end(self) -> None:
        """Finish the stream; required by the transformers streamer interface."""


class HFBackend:
    """Transformers CPU inference for base, adapter and merged weights."""

    def __init__(self, weights: str) -> None:
        """Load local weights only; never contact a model hub."""
        import psutil
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(THREADS)
        torch.manual_seed(SEED)
        self.weights = weights
        directory = MERGED_DIR if weights == "merged" else BASE_DIR
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        # Use the same precision for all small-model arms so latency differences
        # come from the adapter or prompt rather than from quantization.
        model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32, local_files_only=True)
        if weights == "adapter":
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, inference_adapter_dir(), local_files_only=True)
        self.model = model.eval()
        self.process = psutil.Process()

    def generate(self, messages: list[dict[str, str]]) -> Prediction:
        """Greedily decode one request, including tokenization in wall-clock time."""
        import torch

        start = time.perf_counter()
        inputs = self.tokenizer(render(self.tokenizer, messages), add_special_tokens=False, return_tensors="pt")
        prompt_len = int(inputs["input_ids"].shape[1])
        streamer = TimingStreamer()
        end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        eos = sorted({end_id, int(self.tokenizer.pad_token_id)})
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=int(self.tokenizer.pad_token_id),
                use_cache=True,
                streamer=streamer,
            )
        generated = [int(t) for t in output[0, prompt_len:].tolist()]
        text = str(self.tokenizer.decode(generated, skip_special_tokens=True))
        latency = time.perf_counter() - start
        times = streamer.times
        decode_s = times[-1] - times[0] if len(times) > 1 else 0.0
        return Prediction(
            text=text,
            prompt_tokens=prompt_len,
            output_tokens=len(generated),
            latency_s=latency,
            decode_tokens=max(0, len(generated) - 1),
            decode_s=decode_s,
            truncated=len(generated) >= MAX_NEW_TOKENS and generated[-1] not in eos,
        )

    def resources(self) -> dict[str, Any]:
        """Report deployment files, separating adapter size from the required base."""
        if self.weights == "merged":
            base = directory_bytes([MERGED_DIR])
            adapter = 0
        else:
            base = directory_bytes([BASE_DIR / name for name in MODEL_FILES])
            adapter = directory_bytes([inference_adapter_dir() / "adapter_model.safetensors"]) if self.weights == "adapter" else 0
        return {
            "runtime": "transformers",
            "precision": "float32",
            "disk_mb": (base + adapter) / 1e6,
            "adapter_mb": adapter / 1e6,
        }

    def memory_bytes(self) -> int:
        """Each evaluation arm runs in its own process, so this RSS belongs to one model."""
        return int(self.process.memory_info().rss)

    def close(self) -> None:
        """The operating system releases model memory when the worker exits."""
        del self.model


def local_url(url: str) -> str:
    """Prevent accidental use of a remote inference service."""
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Ollama URL must point to a local loopback address")
    return url.rstrip("/")


def ollama_disk_bytes(models_dir: Path, model: str = OLLAMA_MODEL) -> int:
    """Read the local manifest instead of pulling or querying a model."""
    name, tag = model.split(":", 1)
    manifest = models_dir / "manifests" / "registry.ollama.ai" / "library" / name / tag
    if not manifest.exists():
        return 0
    data = json.loads(manifest.read_text(encoding="utf-8"))
    layers = [data["config"], *data["layers"]]
    unique = {layer["digest"]: int(layer["size"]) for layer in layers}
    return sum(unique.values())


def ollama_models_dir() -> Path:
    """Locate local Ollama manifests."""
    return Path(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama" / "models")))


def wait_for_ollama(url: str = "http://127.0.0.1:11434", timeout_s: float = 300.0, interval_s: float = 10.0) -> None:
    """Wait for the local service without starting or restarting the shared server."""
    url = local_url(url)
    deadline = time.monotonic() + timeout_s
    last = ""
    with httpx.Client(base_url=url, timeout=5.0, trust_env=False) as client:
        while True:
            try:
                response = client.get("/api/tags")
                response.raise_for_status()
                models = response.json().get("models", [])
                if any(m.get("name") == OLLAMA_MODEL or m.get("model") == OLLAMA_MODEL for m in models):
                    return
                last = f"{OLLAMA_MODEL} is not listed by Ollama"
            except (httpx.HTTPError, ValueError) as exc:
                last = str(exc)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Ollama unavailable after {timeout_s:.0f} seconds: {last}")
            print(f"Waiting for Ollama: {last}", flush=True)
            time.sleep(min(interval_s, max(0.0, deadline - time.monotonic())))


class OllamaBackend:
    """Prompted larger-model baseline served by local Ollama, without fallbacks."""

    def __init__(self, client: httpx.Client | None = None, url: str = "http://127.0.0.1:11434") -> None:
        """Create a loopback client; tests may inject a mock HTTP transport."""
        import psutil

        url = local_url(url)
        self.client = client or httpx.Client(base_url=url, timeout=900.0, trust_env=False)
        self._psutil = psutil

    def _processes(self) -> list[Any]:
        """Include the Ollama server and only the runner for the benchmark model.

        Other projects may leave different models loaded in the same server.
        """
        name_, tag = OLLAMA_MODEL.split(":", 1)
        manifest = ollama_models_dir() / "manifests" / "registry.ollama.ai" / "library" / name_ / tag
        digest = ""
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            digest = next(
                (str(layer["digest"]) for layer in data["layers"] if layer["mediaType"] == "application/vnd.ollama.image.model"),
                "",
            )
        blob = digest.replace(":", "-")
        found: dict[int, Any] = {}
        for proc in self._psutil.process_iter(["name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if name not in {"ollama"} and not name.startswith("llama-server"):
                    continue
                cmd = proc.cmdline()
                if name == "ollama" and "serve" in cmd:
                    found[proc.pid] = proc
                elif blob and any(blob in arg for arg in cmd):
                    found[proc.pid] = proc
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                continue
        return list(found.values())

    def _post(self, messages: list[dict[str, str]]) -> httpx.Response:
        """Send an unconstrained greedy chat request to local Ollama."""
        return self.client.post(
            "/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0,
                    "seed": SEED,
                    "num_predict": MAX_NEW_TOKENS,
                    "num_ctx": 2048,
                    "num_thread": THREADS,
                },
            },
        )

    def generate(self, messages: list[dict[str, str]]) -> Prediction:
        """Use unconstrained greedy generation, matching the small-model setup."""
        # A server restart must not discard an otherwise completed evaluation.
        for attempt in range(6):
            start = time.perf_counter()
            try:
                response = self._post(messages)
                response.raise_for_status()
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
                error: Exception = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {502, 503, 504}:
                    raise
                error = exc
            if attempt == 5:
                raise error
            print(f"Ollama request interrupted ({error}); retrying.", flush=True)
            time.sleep(5)
            wait_for_ollama(str(self.client.base_url).rstrip("/"))
        latency = time.perf_counter() - start
        data = response.json()
        count = int(data.get("eval_count", 0))
        return Prediction(
            text=str(data["message"]["content"]),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=count,
            latency_s=latency,
            decode_tokens=count,
            decode_s=float(data.get("eval_duration", 0)) / 1e9,
            truncated=data.get("done_reason") == "length",
        )

    def resources(self) -> dict[str, Any]:
        """Record the quantized runtime explicitly because it differs from transformers."""
        models = Path(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama" / "models")))
        size = ollama_disk_bytes(models)
        show = self.client.post("/api/show", json={"model": OLLAMA_MODEL})
        show.raise_for_status()
        details = show.json().get("details", {})
        return {
            "runtime": "ollama",
            "precision": str(details.get("quantization_level", "unknown")),
            # None means the manifest could not be found; do not report a false size.
            "disk_mb": size / 1e6 if size else None,
            "adapter_mb": 0.0,
        }

    def memory_bytes(self) -> int:
        """Measure Ollama server and runner RSS together."""
        total = 0
        for proc in self._processes():
            try:
                total += int(proc.memory_info().rss)
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                continue
        return total

    def close(self) -> None:
        """Close the HTTP client without changing the shared Ollama server state."""
        self.client.close()
