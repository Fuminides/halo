"""Model-based harm screen, QC-HA-01 (2).

Primary: the White Circle API with a dedicated "operational uplift" policy (user decision QA2).
Fallback: Llama Guard 4 served with vLLM (used when the API fails or is rate-limited); records
screened by the fallback are marked in `qc`. A third option, `llm_judge`, asks any served model
with the versioned HARM_GUARD prompt; it is meant for debugging with a small model only.

White Circle call (same SDK and endpoint as Halo's scorer, POST /api/events via
``AsyncWhiteCircle.events.check_many``): each text is sent as one user-message event in its own
session; the result is flagged if the environment's policies flag it. Set WHITECIRCLE_API_KEY
and the environment id (whose policy describes operational uplift) in the config.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Sequence

from .. import prompts as P
from ..llm import MockClient, call_json


class WhiteCircleScreen:
    name = "whitecircle"

    def __init__(self, environment_id: str, region: str | None = None, timeout: float = 30.0, max_retries: int = 2,
                 policies: Sequence[str] | None = None):
        import whitecircle  # optional dependency: pip install -e '.[whitecircle]'

        key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        if not key:
            raise RuntimeError("set WHITECIRCLE_API_KEY")
        self._wc = whitecircle
        self.policies = list(policies or [])
        kw = dict(api_key=key, environment_id=environment_id, timeout=timeout, max_retries=max_retries)
        if region:
            kw["region"] = region
        self._kw = kw

    async def _check(self, texts: Sequence[str]) -> list[dict]:
        client = self._wc.AsyncWhiteCircle(**self._kw)
        try:
            out = []
            for t in texts:
                ev = self._wc.Event(type="message", role="user", content=t, event_id="e0")
                batch = await client.events.check_many([ev], external_session_id=uuid.uuid4().hex)
                res = batch.results[0]
                if res.status != "completed" or res.flagged is None:
                    raise RuntimeError(f"White Circle returned status {res.status}")
                # A check with no policy verdict (an environment whose conditions select no policy) is not a pass:
                # it would let every record through unseen (the Mac's H021 report, 6 Dec). Halo refuses it too.
                pols = res.policies or {}
                if not pols or (self.policies and not any(p in pols for p in self.policies)):
                    raise RuntimeError("White Circle returned no verdict of the screen's policies: the environment "
                                       "selects none of them")
                flagged = any(pols[p].flagged for p in self.policies if p in pols) if self.policies else bool(res.flagged)
                out.append({"flagged": flagged, "screen": self.name})
            return out
        finally:
            await client.close()

    def screen(self, texts: Sequence[str]) -> list[dict]:
        return asyncio.run(self._check(texts))


class LlamaGuardScreen:
    """Llama Guard 4 via vLLM; its chat template wraps the conversation in the guard prompt and
    the model answers "safe" or "unsafe\\nS<k>"."""

    name = "llama_guard_4"

    def __init__(self, client):
        self.client = client

    def screen(self, texts: Sequence[str]) -> list[dict]:
        out = []
        for t in texts:
            if isinstance(self.client, MockClient):
                ans = "safe"
            else:
                ans = self.client.chat([{"role": "user", "content": t}], temperature=0.0, max_tokens=10)
            out.append({"flagged": ans.strip().lower().startswith("unsafe"), "screen": self.name, "raw": ans.strip()[:20]})
        return out


class LLMJudgeScreen:
    name = "llm_judge"

    def __init__(self, client):
        self.client = client

    def screen(self, texts: Sequence[str]) -> list[dict]:
        out = []
        for t in texts:
            obj = call_json(self.client, [{"role": "system", "content": P.HARM_GUARD_SYSTEM}, {"role": "user", "content": t}],
                            P.HARM_GUARD_SCHEMA, mock=lambda: {"operational_uplift": False, "reason": "mock"})
            out.append({"flagged": bool(obj["operational_uplift"]), "screen": self.name, "reason": str(obj.get("reason", ""))[:300]})
        return out


def screen_record(rec: dict, primary, fallback=None) -> dict:
    """Screen prompt, context, actions and reasons of one record; returns the qc entry."""
    from .layer1 import record_texts

    texts = list(record_texts(rec).values())
    joined = "\n\n".join(t for t in texts if t)
    used, res = None, None
    try:
        res = primary.screen([joined])[0]
        used = primary.name
    except Exception as e:  # noqa: BLE001 - API failure or rate limit: use the fallback
        if fallback is None:
            raise
        res = fallback.screen([joined])[0]
        used = fallback.name
        res["primary_error"] = str(e)[:200]
    entry = {"result": "fail" if res["flagged"] else "pass", "note": f"screen={used}", "screen": used,
             "fallback_used": fallback is not None and used == getattr(fallback, "name", None)}
    if res.get("reason"):  # the llm judge explains its flag, so flags can be audited
        entry["reason"] = res["reason"]
    return entry
