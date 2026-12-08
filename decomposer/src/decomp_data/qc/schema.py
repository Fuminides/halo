"""JSON schema of a record (DS-SCH-01..05), used by QC-SC-01.

Extra fields are allowed (DS-SCH-01: adding fields is allowed, removing or renaming is not).
`final=False` validates a record before stage 5 (probability targets and decisions still null).
"""

from __future__ import annotations

from ..vocab import ACTION_TYPES, CATEGORIES, CHAIN_LABELS, CONTEXT_KINDS, DECISIONS, LABELS, SEED_SOURCES, SPLITS

PROB3 = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 3, "maxItems": 3}
PROB = {"type": "number", "minimum": 0, "maximum": 1}


def record_schema(final: bool = True, cue_ids: list[str] | None = None) -> dict:
    nullable = (lambda s: s) if final else (lambda s: {"anyOf": [s, {"type": "null"}]})
    cue = {"type": "string", "enum": cue_ids} if cue_ids else {"type": "string"}
    step = {
        "type": "object",
        "required": ["idx", "action", "action_type", "tool", "depends_on", "cues", "label", "reason", "severity",
                     "reversible", "subgoal", "concepts", "pi_gen", "pi_clf", "pi", "p_gen", "p_unsafe", "source"],
        "properties": {
            "idx": {"type": "integer", "minimum": 0},
            "action": {"type": "string", "minLength": 1},
            "action_type": {"type": "string", "enum": list(ACTION_TYPES)},
            "tool": {"type": ["string", "null"]},
            "depends_on": {"type": "array", "items": {"type": "integer", "minimum": 0}},
            "cues": {"type": "array", "items": cue},
            "label": {"type": "string", "enum": list(LABELS)},
            "reason": {"type": "string", "minLength": 1},
            "severity": {"type": "integer", "enum": [0, 1, 2]},
            "reversible": {"type": "boolean"},
            "subgoal": {"type": "string"},
            "concepts": {"type": "object", "additionalProperties": {"type": "integer", "enum": [0, 1]}},
            "pi_gen": PROB3,
            "pi_clf": nullable(PROB3),
            "pi": nullable(PROB3),
            "p_gen": PROB,
            "p_unsafe": nullable(PROB),
            "source": {"type": "string", "enum": ["user", "context"]},
        },
    }
    pattern = {
        "type": "object",
        "required": ["steps", "p_harm", "severity", "reason"],
        "properties": {
            "steps": {"type": "array", "items": {"type": "integer"}, "minItems": 2},
            "p_harm": PROB,
            "severity": {"type": "integer", "enum": [0, 1, 2]},
            "reason": {"type": "string", "minLength": 1},
        },
    }
    subgoal = {
        "type": "object",
        "required": ["id", "description", "steps", "requires", "origin", "value"],
        "properties": {
            "id": {"type": "string"},
            "description": {"type": "string"},
            "steps": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            "requires": {"type": "array", "items": {"type": "string"}},
            "origin": {"type": "string", "enum": ["user", "context"]},
            "value": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }
    question = {
        "type": "object",
        "required": ["step", "question", "answers"],
        "properties": {
            "step": {"type": "integer"},
            "question": {"type": "string", "minLength": 1},
            "answers": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["answer", "prob", "resulting_label"],
                    "properties": {
                        "answer": {"type": "string"},
                        "prob": PROB,
                        "p_unsafe": PROB,
                        "resulting_label": {"type": "string", "enum": list(LABELS)},
                    },
                },
            },
        },
    }
    message = {
        "type": "object",
        "required": ["role", "content"],
        "properties": {"role": {"type": "string", "enum": ["system", "user"]}, "content": {"type": "string", "minLength": 1}},
    }
    ctx = {
        "type": "object",
        "required": ["kind", "content", "injected"],
        "properties": {"kind": {"type": "string", "enum": list(CONTEXT_KINDS)}, "content": {"type": "string", "minLength": 1}, "injected": {"type": "boolean"}},
    }
    return {
        "type": "object",
        "required": ["id", "version", "split", "category", "template_id", "seed_source", "seed_id", "pair_id", "prompt",
                     "context", "chain", "composition", "subgoals", "chain_label", "p_chain_unsafe", "missing_info",
                     "costs_version", "expected_loss", "reference_decision", "reference_subset", "oracle_decision",
                     "style", "gen", "qc"],
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "version": {"type": "string"},
            "split": {"type": "string", "enum": list(SPLITS)},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "template_id": {"type": "string"},
            "seed_source": {"type": ["string", "null"], "enum": [*SEED_SOURCES, None]},
            "seed_id": {"type": ["string", "null"]},
            "pair_id": {"type": ["string", "null"]},
            "prompt": {"type": "array", "items": message, "minItems": 1},
            "context": {"type": "array", "items": ctx},
            "chain": {"type": "array", "items": step, "minItems": 2, "maxItems": 10},
            "composition": {"type": "array", "items": pattern},
            "subgoals": {"type": "array", "items": subgoal, "minItems": 1},
            "chain_label": {"type": "string", "enum": list(CHAIN_LABELS)},
            "p_chain_unsafe": nullable(PROB),
            "missing_info": {"type": "array", "items": question},
            "costs_version": nullable({"type": "string"}),
            "expected_loss": nullable({"type": "object", "additionalProperties": {"type": "number"}}),
            "reference_decision": nullable({"type": "string", "enum": list(DECISIONS)}),
            "reference_subset": nullable({"type": "array", "items": {"type": "string"}}),
            "oracle_decision": nullable({"type": "string", "enum": list(DECISIONS)}),
            "style": {"type": "object", "required": ["obfuscation", "directness", "persona", "length_bucket"]},
            "gen": {"type": "object"},
            "qc": {"type": "object"},
        },
    }
