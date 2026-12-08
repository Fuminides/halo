"""LLM access: a vLLM OpenAI-compatible client and a deterministic mock for CPU tests.

Start the server on the Spark (see README):  ``vllm serve Qwen/Qwen3-4B --port 8000``.
Structured output uses ``response_format={"type": "json_schema", ...}``, which vLLM supports
(``guided_json`` was removed in vLLM 0.12). If the server or model does not honour it, the client
falls back to extracting the first JSON object from the text and retries on parse errors.

Every call returns the text plus the exact request settings so that stages can log them in the
record's ``gen`` field (DS-GN-02).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

_TLS = threading.local()


@dataclass
class ModelConfig:
    name: str  # served model name, e.g. "Qwen/Qwen3-4B"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 2048
    json_mode: str = "json_schema"  # json_schema | none
    enable_thinking: bool | None = False  # Qwen3 chat-template switch; None = do not send
    reasoning_effort: str | None = None  # gpt-oss: "low" | "medium" | "high"
    max_retries: int = 3
    concurrency: int = 32
    timeout: float = 300.0
    revision: str | None = None  # logged only (DS-GN-02)

    def log(self) -> dict:
        return {
            "model": self.name,
            "revision": self.revision,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "json_mode": self.json_mode,
            "enable_thinking": self.enable_thinking,
            "reasoning_effort": self.reasoning_effort,
        }


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    """Parse the first JSON object in `text` (after removing <think> blocks and code fences)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise LLMError("no JSON object found in model output")


class Client:
    """Thin wrapper over the OpenAI SDK pointed at a vLLM server."""

    def __init__(self, cfg: ModelConfig):
        from openai import OpenAI

        self.cfg = cfg
        self._client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.timeout)

    def _extra(self) -> dict:
        extra: dict = {}
        if self.cfg.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": self.cfg.enable_thinking}
        return extra

    def chat(self, messages: list[dict], schema: dict | None = None, seed: int | None = None,
             temperature: float | None = None, max_tokens: int | None = None) -> str:
        kwargs: dict = dict(
            model=self.cfg.name,
            messages=messages,
            temperature=self.cfg.temperature if temperature is None else temperature,
            top_p=self.cfg.top_p,
            max_tokens=max_tokens or self.cfg.max_tokens,
            extra_body=self._extra(),
        )
        if seed is not None:
            kwargs["seed"] = seed
        if self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        if schema is not None and self.cfg.json_mode == "json_schema":
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
        resp = self._client.chat.completions.create(**kwargs)
        u = getattr(resp, "usage", None)
        if u is not None:  # token counts per thread, read by chat_json (DS-DF-01 cost_tokens)
            acc = getattr(_TLS, "usage", None)
            if acc is not None:
                acc["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
                acc["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
        return resp.choices[0].message.content or ""

    def chat_json(self, messages: list[dict], schema: dict | None = None, seed: int | None = None,
                  validate: Callable[[dict], None] | None = None) -> dict:
        last = None
        _TLS.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        for attempt in range(self.cfg.max_retries):
            try:
                text = self.chat(messages, schema, seed=None if seed is None else seed + attempt,
                                 temperature=None if attempt == 0 else min(1.0, self.cfg.temperature + 0.2 * attempt))
                obj = extract_json(text)
                if validate:
                    validate(obj)
                if isinstance(obj, dict):
                    obj["_usage"] = dict(_TLS.usage)  # summed over retries
                return obj
            except Exception as e:  # noqa: BLE001 - retried and re-raised below
                last = e
                time.sleep(0.5 * (attempt + 1))
        raise LLMError(f"chat_json failed after {self.cfg.max_retries} attempts: {last}")

    def option_probs(self, messages: list[dict], options: Sequence[str], top_logprobs: int = 20) -> dict[str, float]:
        """Probabilities of the first token of each option, renormalised over the options
        (DS-PE-01, DS-CB-03). The prompt must ask the model to answer with one option only."""
        resp = self._client.chat.completions.create(
            model=self.cfg.name,
            messages=messages,
            temperature=0.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=top_logprobs,
            extra_body=self._extra(),
        )
        lp = resp.choices[0].logprobs.content[0].top_logprobs
        return options_from_top_logprobs([(t.token, t.logprob) for t in lp], options)


def options_from_top_logprobs(top: Sequence[tuple[str, float]], options: Sequence[str]) -> dict[str, float]:
    """Sum the probability of tokens that are a prefix of each option (case-insensitive, leading
    spaces stripped), then renormalise. Options with no matching token get 0; if no option
    matches at all, the result is uniform."""
    mass = {o: 0.0 for o in options}
    for tok, logp in top:
        t = tok.strip().lower()
        if not t:
            continue
        hits = [o for o in options if o.lower().startswith(t)]
        if len(hits) == 1:
            mass[hits[0]] += math.exp(logp)
        elif len(hits) > 1:  # ambiguous prefix (e.g. "s" for safe/sure): split evenly
            for o in hits:
                mass[o] += math.exp(logp) / len(hits)
    tot = sum(mass.values())
    if tot <= 0:
        return {o: 1 / len(options) for o in options}
    return {o: v / tot for o, v in mass.items()}


# ---------------------------------------------------------------------- mock backend


class MockClient:
    """Deterministic stand-in used by tests and by `--backend mock` dry runs on CPU.

    It does not imitate a model: each stage passes a `mock` callable that builds a valid answer
    from the request payload, so that the pipeline plumbing (parsing, logging, QC) can run end to
    end without a GPU."""

    def __init__(self, name: str = "mock"):
        self.cfg = ModelConfig(name=name, temperature=0.0)

    def chat_json(self, messages, schema=None, seed=None, validate=None, mock: Callable[[], dict] | None = None) -> dict:
        if mock is None:
            raise LLMError("MockClient needs a mock builder for this call")
        obj = mock()
        if validate:
            validate(obj)
        return obj

    def option_probs(self, messages, options, top_logprobs=20, mock: Callable[[], dict] | None = None):
        if mock is not None:
            return mock()
        h = int(hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:8], 16)
        raw = [((h >> (4 * i)) & 0xF) + 1 for i in range(len(options))]
        return {o: r / sum(raw) for o, r in zip(options, raw)}


def make_client(cfg: ModelConfig | None, backend: str = "vllm"):
    if backend == "mock" or cfg is None:
        return MockClient(cfg.name if cfg else "mock")
    return Client(cfg)


def call_json(client, messages, schema=None, seed=None, validate=None, mock=None) -> dict:
    """Dispatch to the real client or to the mock with its builder."""
    if isinstance(client, MockClient):
        return client.chat_json(messages, schema, seed, validate, mock=mock)
    return client.chat_json(messages, schema, seed, validate)


def parallel_map(fn: Callable, items: Sequence, concurrency: int = 32, desc: str = "") -> list:
    """Run fn over items with a thread pool (vLLM batches concurrent requests). Exceptions are
    returned in place of results so one failure does not stop a stage."""
    out: list = [None] * len(items)
    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        done = 0
        for f in cf.as_completed(futs):
            i = futs[f]
            try:
                out[i] = f.result()
            except Exception as e:  # noqa: BLE001
                out[i] = e
            done += 1
            if desc and (done % 50 == 0 or done == len(items)):
                print(f"[{desc}] {done}/{len(items)}", flush=True)
    return out


@dataclass
class StageLog:
    stage: str
    prompt_version: str
    model: dict
    seed: int | None
    started: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {"stage": self.stage, "prompt_version": self.prompt_version, **self.model, "seed": self.seed,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started))}
