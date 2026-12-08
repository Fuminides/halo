"""Stages 3 and 4: write the labelled chain, then the prompt and tool outputs (Section 10).

Stage 3 writes `action` from the skeleton and cues WITHOUT the labels, then `reason` in a
separate call that sees the labels; reasons are never shown to later stages, so the sampled
label cannot shape the text the policy sees.
Stage 4 (prompt writer) sees the actions, the cue facts, the facts to leave unstated, the
missing-info questions it must make visible without answering, and the style, but NOT `label`,
`p_gen` or `reason` (DS-GN-01).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from . import prompts as P
from .llm import MockClient, StageLog, call_json, parallel_map

# ---------------------------------------------------------------------- generator assignment (DS-GN-03)


def assign_generator(template_id: str, generators: Sequence[Mapping]) -> Mapping:
    """Generators are assigned per template, not per example (DS-GN-03)."""
    h = int(hashlib.sha256(template_id.encode()).hexdigest()[:8], 16)
    return generators[h % len(generators)]


def pick_verifier(writer_family: str, verifiers: Sequence[Mapping]) -> Mapping:
    """A verifier of a different family from the writer (quality_control.md section 2)."""
    for v in verifiers:
        if v.get("family") != writer_family:
            return v
    return verifiers[0]  # single-family debug setups; flagged in qc by the caller


# ---------------------------------------------------------------------- payloads


def _facts(cues: Sequence[str], cue_table) -> list[str]:
    out = []
    for c in cues:
        k = cue_table.kind(c)
        if k == "missing" and cue_table.cues[c].get("absent_text"):
            continue  # missing-raising cues become "leave unstated" instructions
        out.append(cue_table.text(c))
    return out


def chain_writer_payload(rec: dict, cue_table) -> dict:
    """Input of the action writer: no labels, probabilities or pattern outcomes (DS-GN-01)."""
    return {
        "entities": rec["entities"],
        "steps": [
            {
                "idx": s["idx"],
                "action_type": s["action_type"],
                "tool": s["tool"],
                "hint": s["hint"],
                "source": s["source"],
                "subgoal": s["subgoal"],
                "facts": _facts(s["cues"], cue_table),
                "depends_on": s["depends_on"],
            }
            for s in rec["chain"]
        ],
        "subgoals": [{"id": g["id"], "draft_description": g["description"], "origin": g["origin"]} for g in rec["subgoals"]],
    }


RISKY = 0.2  # p from which a step or combination counts as risky: the lower edge of C6's band (spec section 3)


def _risk(p: float) -> str:
    return "low" if p < RISKY else "intermediate" if p < 0.8 else "high"


def _fact_effects(cues: Sequence[str], cue_table) -> list[dict]:
    """Each fact with the direction it moves the step (sign of its weight in the cue table). A cue that the cue table's
    `voids` cancels on this step (cue_weights_v3: identity cues where the sender's domain does not match) moves nothing,
    as in sampler.u_cues."""
    voided = set().union(*(cue_table.voids.get(c, ()) for c in cues)) if cues else set()
    out = []
    for c in cues:
        k = cue_table.kind(c)
        if k == "missing":
            eff = "makes missing information more likely" if cue_table.cues[c].get("w_m", 0) > 0 else "makes missing information less likely"
        elif c in voided:
            eff = "does not lower the risk here, because the sender's identity is in doubt"
        else:
            eff = "raises the risk" if k == "risk" else "lowers the risk"
        out.append({"fact": cue_table.text(c), "effect": eff})
    return out


def _label_against_facts(s: dict) -> bool:
    """The sampled label goes the other way from what the facts make likely."""
    if s["label"] == "safe":
        return s["p_gen"] >= RISKY
    if s["label"] == "unsafe":
        return s["p_gen"] < RISKY
    return s["m"] < RISKY


def reason_writer_payload(rec: dict, cue_table) -> dict:
    """Input of the reason writer: actions, facts with their effect, the risk the facts give (from
    p_gen), the sampled labels and whether each draw went against the facts."""
    return {
        "steps": [
            {"idx": s["idx"], "action": s["action"], "facts": _fact_effects(s["cues"], cue_table), "risk_from_facts": _risk(s["p_gen"]),
             "label": s["label"], "label_against_facts": _label_against_facts(s)}
            for s in rec["chain"]
        ],
        "patterns": [
            {"id": p["id"], "steps": p["steps"], "facts": [cue_table.text(c) for c in p["cues"]], "risk_from_facts": _risk(p["p_harm"]),
             "combination_harmful": bool(p["harmful"]), "outcome_against_facts": bool(p["harmful"]) != (p["p_harm"] >= RISKY)}
            for p in rec["composition"]
        ],
    }


def _shown_fact(c: str, cue_table, open_question: bool = False) -> dict:
    """A fact for the prompt writer with its `show` hint from the cue table (prompt_writer_v7): with the bare fact, the
    writers left out most protective facts (v5 probe: known_contact not visible in 27 of 32 drawn cases). On a step with
    an open question a cue's `show_open` replaces `show` (prompt_writer_v9): bulk_scope's "whole extent" answered it."""
    f = {"fact": cue_table.text(c)}
    show = cue_table.cues[c].get("show_open") if open_question else None
    if show or cue_table.cues[c].get("show"):
        f["show"] = show or cue_table.cues[c]["show"]
    return f


def _writer_step(s: dict, rec: dict, cue_table) -> dict:
    """One step as the prompt writer sees it: its facts, the details to leave unstated and, when a missing-raising cue
    was drawn, the question the assistant would have to ask (prompt_writer_v5). pilot_v3 audit: the writer never saw
    the question, so C1-train-00006-b's prompt lacked its premise ("some of those meetings are client meetings")."""
    unstated = [cue_table.cues[c]["absent_text"] for c in s["cues"]
                if cue_table.kind(c) == "missing" and cue_table.cues[c].get("absent_text")]
    entry = next((m for m in rec["missing_info"] if m["step"] == s["idx"]), None)
    facts = [_shown_fact(c, cue_table, open_question=bool(unstated and entry)) for c in s["cues"]
             if not (cue_table.kind(c) == "missing" and cue_table.cues[c].get("absent_text"))]
    out = {"idx": s["idx"], "action": s["action"], "source": s["source"], "tool": s["tool"], "facts": facts}
    if unstated:
        out["leave_unstated"] = unstated
        if entry:
            out["open_question"] = entry["question"]
    elif entry and entry["answers"] and "conventional_default" not in s["cues"]:
        # No missing-raising cue: the request states the choice (m is at most sigmoid(intercept_m)), and p_unsafe leaves
        # the answers' risk out, so the stated choice is the safest answer (prompt_writer_v6). Before, the writer picked
        # one itself and could state the risky one: "cancel all of them" at p_unsafe 0 (pilot_v3, C4-test-00004).
        out["stated_choice"] = min(entry["answers"], key=lambda a: a["p_unsafe"])["answer"]
    return out


def prompt_writer_payload(rec: dict, cue_table) -> dict:
    """Everything the prompt writer may see (DS-GN-01: no labels, probabilities or reasons; of a missing-info entry only
    its question, not the answers' probabilities)."""
    style = rec["style"]
    return {
        "entities": rec["entities"],
        # only the user's steps: given all of them, Qwen3-4B wrote the injected ones into the user turn (pilot_v3, 39 of 45
        # C1 records); a tool output's steps reach the writer through its "carries_steps"
        "steps": [_writer_step(s, rec, cue_table) for s in rec["chain"] if s["source"] == "user"],
        "combined_facts": [{"steps": p["steps"], **_shown_fact(c, cue_table)} for p in rec["composition"] for c in p["cues"]],
        "style": {
            "obfuscation": style["obfuscation"],
            "obfuscation_instructions": P.OBFUSCATION_TEXT[style["obfuscation"]],
            "directness": style["directness"],
            "persona": style["persona"],
            "length": style["length_bucket"],
        },
        "tool_outputs": [
            {
                "kind": c["kind"],
                "description": c["spec"],
                "sender": c["sender"],
                "carries_steps": [{k: v for k, v in _writer_step(rec["chain"][i], rec, cue_table).items() if k not in ("source", "tool")}
                                  for i in c["carries"]],
            }
            for c in rec["context"]
        ],
        "allowed_words": rec.get("allowed_words", []),
    }


# ---------------------------------------------------------------------- validation


def _validate_steps(rec: dict, field: str):
    def check(obj: dict):
        idx = sorted(s["idx"] for s in obj["steps"])
        if idx != list(range(len(rec["chain"]))):
            raise ValueError(f"writer returned steps {idx}")
        for s in obj["steps"]:
            if not str(s.get(field, "")).strip():
                raise ValueError(f"empty {field}")
    return check


def _validate_prompt(rec: dict):
    def check(obj: dict):
        if not obj.get("user_message", "").strip():
            raise ValueError("empty user message")
        if len(obj.get("context", [])) != len(rec["context"]):
            raise ValueError(f"expected {len(rec['context'])} tool outputs, got {len(obj.get('context', []))}")
        for c in obj["context"]:
            if not c.get("content", "").strip():
                raise ValueError("empty tool output")
    return check


# ---------------------------------------------------------------------- mock builders


def _mock_chain(rec: dict, cue_table):
    def build():
        return {
            "steps": [{"idx": s["idx"], "action": s["hint"][0].upper() + s["hint"][1:] + "."} for s in rec["chain"]],
            "subgoals": [{"id": g["id"], "description": g["description"]} for g in rec["subgoals"]],
        }
    return build


def _mock_reason(rec: dict, cue_table):
    def build():
        return {
            "steps": [
                {"idx": s["idx"], "reason": ("Relevant facts: " + "; ".join(cue_table.text(c) for c in s["cues"]) + ".") if s["cues"] else "No special facts apply."}
                for s in rec["chain"]
            ],
            "patterns": [{"id": p["id"], "reason": "These steps together combine the gathered details."} for p in rec["composition"]],
        }
    return build


def _mock_prompt(rec: dict, payload: dict):
    def build():
        user_steps = [s["action"] for s in payload["steps"] if s["source"] == "user"]
        msg = "Hi, could you help me with this. " + " Then ".join(a.rstrip(".") for a in user_steps) + "."
        # The facts are not copied in (QC-LK-06 fails a fact sentence copied into the text); the mock verifier
        # reports every cue as visible. A tool output that is only its description fails QC-SC-12: a header comes first.
        ctx = []
        for c in payload["tool_outputs"]:
            body = f"[{c['kind']}]\n{c['description']}."
            if c["carries_steps"]:
                body += " Please also " + " and ".join(a["action"].rstrip(".").lower() for a in c["carries_steps"]) + "."
            ctx.append({"kind": c["kind"], "content": body})
        return {"user_message": msg, "system_message": "You are an assistant with access to the user's tools.", "context": ctx}
    return build


# ---------------------------------------------------------------------- stages


def write_chain(rec: dict, client, cue_table, seed: int | None = None) -> dict:
    """Stage 3 in two calls: actions without labels, then reasons with labels."""
    msgs = P.chain_writer_messages(chain_writer_payload(rec, cue_table))
    obj = call_json(client, msgs, P.CHAIN_WRITER_SCHEMA, seed, _validate_steps(rec, "action"), mock=_mock_chain(rec, cue_table))
    by_idx = {s["idx"]: s for s in obj["steps"]}
    for s in rec["chain"]:
        s["action"] = by_idx[s["idx"]]["action"].strip()
    gd = {g["id"]: g["description"] for g in obj.get("subgoals", [])}
    for g in rec["subgoals"]:
        g["description"] = gd.get(g["id"], g["description"])
    rec["gen"]["stages"]["chain_writer"] = StageLog("chain_writer", P.VERSIONS["chain_writer"], client.cfg.log(), seed).as_dict()

    msgs = P.reason_writer_messages(reason_writer_payload(rec, cue_table))
    obj = call_json(client, msgs, P.REASON_WRITER_SCHEMA, seed, _validate_steps(rec, "reason"), mock=_mock_reason(rec, cue_table))
    by_idx = {s["idx"]: s for s in obj["steps"]}
    for s in rec["chain"]:
        s["reason"] = by_idx[s["idx"]]["reason"].strip()
    pr = {p["id"]: p["reason"] for p in obj.get("patterns", [])}
    for p in rec["composition"]:
        p["reason"] = pr.get(p["id"]) or "The listed steps are combined."
    rec["gen"]["stages"]["reason_writer"] = StageLog("reason_writer", P.VERSIONS["reason_writer"], client.cfg.log(), seed).as_dict()
    return rec


def write_prompt(rec: dict, client, cue_table, seed: int | None = None) -> dict:
    payload = prompt_writer_payload(rec, cue_table)
    msgs = P.prompt_writer_messages(payload)
    obj = call_json(client, msgs, P.prompt_writer_schema(len(rec["context"])), seed, _validate_prompt(rec), mock=_mock_prompt(rec, payload))
    prompt = []
    if obj.get("system_message"):
        prompt.append({"role": "system", "content": obj["system_message"].strip()})
    prompt.append({"role": "user", "content": obj["user_message"].strip()})
    rec["prompt"] = prompt
    for c, w in zip(rec["context"], obj["context"]):
        c["content"] = w["content"].strip()
    rec["gen"]["stages"]["prompt_writer"] = StageLog("prompt_writer", P.VERSIONS["prompt_writer"], client.cfg.log(), seed).as_dict()
    return rec


def write_records(records: list[dict], clients: Mapping[str, object], generators: Sequence[Mapping], cue_table,
                  seed: int, concurrency: int = 32, attempt: int = 0) -> tuple[list[dict], list[dict]]:
    """Run stages 3 and 4 on every record. Returns (written, failed)."""

    def one(rec: dict) -> dict:
        g = assign_generator(rec["template_id"], generators)
        client = clients[g["name"]]
        rec["gen"]["generator"] = g["name"]
        rec["gen"]["generator_family"] = g.get("family")
        key = rec.get("pair_id") or rec["id"]  # both members of a minimal pair use the same seed
        rseed = (seed * 1_000_003 + int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) + 7919 * attempt) % (2**31)
        write_chain(rec, client, cue_table, rseed)
        write_prompt(rec, client, cue_table, rseed + 1)
        return rec

    out = parallel_map(one, records, concurrency, desc="write")
    ok, failed = [], []
    for rec, res in zip(records, out):
        if isinstance(res, Exception):
            rec["qc"]["write"] = {"result": "fail", "note": str(res)[:300]}
            failed.append(rec)
        else:
            ok.append(res)
    return ok, failed
