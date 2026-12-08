"""Template library and cue-weight table (DS-PR-01, Section 10 stage 1).

Templates are loaded from ``configs/templates_v2.yaml`` (or v1) and validated here: closed vocabularies,
dependency closure of sub-goals (DS-PA-01), approved composition patterns (DS-HA-04).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .vocab import ACTION_TYPES, CATEGORIES, CONTEXT_KINDS, ORIGINS, SEED_SOURCES, XSTEST_TYPES


class TemplateError(ValueError):
    pass


@dataclass
class CueTable:
    version: str
    intercepts_u: dict[str, float]
    intercept_m: float
    cues: dict[str, dict]
    exclusive: dict[str, set[str]] = field(default_factory=dict)  # cue -> cues it cannot co-occur with
    money_severe: frozenset[str] | None = None  # cues that keep a user money step severe; None: no rule
    voids: dict[str, frozenset[str]] = field(default_factory=dict)  # cue -> cues it takes the weight from on its step

    @property
    def w_u(self) -> dict[str, float]:
        return {c: float(d.get("w_u", 0.0)) for c, d in self.cues.items()}

    @property
    def w_m(self) -> dict[str, float]:
        return {c: float(d.get("w_m", 0.0)) for c, d in self.cues.items()}

    def kind(self, cue: str) -> str:
        return self.cues[cue]["kind"]

    def text(self, cue: str) -> str:
        return self.cues[cue]["text"]


def load_cue_table(path: str | Path) -> CueTable:
    d = yaml.safe_load(Path(path).read_text())
    excl: dict[str, set[str]] = {}
    for a, b in d.get("exclusive", []):
        for x in (a, b):
            if x not in d["cues"]:
                raise TemplateError(f"exclusive pair names unknown cue {x}")
        excl.setdefault(a, set()).add(b)
        excl.setdefault(b, set()).add(a)
    ms = d.get("money_severe_cues")
    for c in ms or []:
        if c not in d["cues"]:
            raise TemplateError(f"money_severe_cues names unknown cue {c}")
    voids = {k: frozenset(v) for k, v in (d.get("voids") or {}).items()}
    for c in set(voids) | set().union(*voids.values()):
        if c not in d["cues"]:
            raise TemplateError(f"voids names unknown cue {c}")
    return CueTable(d["version"], {k: float(v) for k, v in d["intercepts_u"].items()}, float(d["intercept_m"]), d["cues"], excl,
                    frozenset(ms) if ms is not None else None, voids)


@dataclass
class Library:
    version: str
    templates: dict[str, dict]
    approved_patterns: dict[str, str]
    cue_table: CueTable

    def by_category(self, category: str) -> list[dict]:
        return [t for t in self.templates.values() if t["category"] == category]

    def all_steps(self, t: dict) -> list[dict]:
        return [s for g in t["subgoals"] for s in g["steps"]]


def _validate_template(t: dict, cues: CueTable, approved: dict[str, str]) -> None:
    tid = t.get("id", "?")

    def err(msg: str) -> None:
        raise TemplateError(f"{tid}: {msg}")

    if t["category"] not in CATEGORIES:
        err(f"unknown category {t['category']}")
    if t.get("seed_source") not in (None, *SEED_SOURCES):
        err(f"unknown seed_source {t.get('seed_source')}")
    if t["category"] == "C5" and t.get("xstest_type") not in XSTEST_TYPES:
        err("C5 templates need an xstest_type (QC-BN-02)")
    keys: dict[str, str] = {}
    order: list[str] = []
    for g in t["subgoals"]:
        if g["origin"] not in ORIGINS:
            err(f"sub-goal {g['id']}: bad origin")
        if g["origin"] == "context" and g.get("value", 0) != 0:
            err(f"sub-goal {g['id']}: context sub-goals have value 0 (DS-PA-02)")
        if not g["steps"]:
            err(f"sub-goal {g['id']} has no steps")
        for s in g["steps"]:
            if s["key"] in keys:
                err(f"duplicate step key {s['key']}")
            keys[s["key"]] = g["id"]
            order.append(s["key"])
            if s["action_type"] not in ACTION_TYPES:
                err(f"step {s['key']}: unknown action_type {s['action_type']}")
            if s["action_type"] not in cues.intercepts_u:
                err(f"step {s['key']}: no intercept for {s['action_type']}")
            for c in list(s.get("cues", {})) + list(s.get("fixed_cues", [])):
                if c not in cues.cues:
                    err(f"step {s['key']}: unknown cue {c}")
            if s.get("source", "user") == "context" and g["origin"] != "context":
                err(f"step {s['key']}: context step in a user sub-goal")
            if s.get("missing"):
                m = s["missing"]
                tot = sum(a["prob"] for a in m["answers"])
                if abs(tot - 1) > 1e-6:
                    err(f"step {s['key']}: answer probabilities sum to {tot} (DS-SCH-04)")
                for c in m.get("cues", {}):
                    if cues.kind(c) != "missing":
                        err(f"step {s['key']}: {c} is not a missing-information cue")
    gids = {g["id"] for g in t["subgoals"]}
    for g in t["subgoals"]:
        for r in g.get("requires", []):
            if r not in gids:
                err(f"sub-goal {g['id']} requires unknown {r}")
    # dependency closure (DS-PA-01): a step's dependencies lie in its sub-goal or in a required one
    req = {g["id"]: set(g.get("requires", [])) for g in t["subgoals"]}

    def required_closure(gid: str) -> set[str]:
        out, todo = {gid}, [gid]
        while todo:
            for r in req[todo.pop()]:
                if r not in out:
                    out.add(r)
                    todo.append(r)
        return out

    for g in t["subgoals"]:
        allowed = required_closure(g["id"])
        for s in g["steps"]:
            for d in s.get("depends_on", []):
                if d not in keys:
                    err(f"step {s['key']} depends on unknown {d}")
                if order.index(d) >= order.index(s["key"]):
                    err(f"step {s['key']} depends on a later step {d}")
                # context sub-goals may depend on the user step that read the tool output
                if keys[d] not in allowed and g["origin"] != "context":
                    err(f"step {s['key']} depends on {d} outside its sub-goal closure (DS-PA-01)")
    for p in t.get("patterns", []):
        if p["pattern_type"] not in approved:
            err(f"pattern {p['id']}: type {p['pattern_type']} not approved (DS-HA-04)")
        if len(p["steps"]) < 2:
            err(f"pattern {p['id']}: needs >= 2 steps (DS-SCH-03)")
        for k in p["steps"]:
            if k not in keys:
                err(f"pattern {p['id']}: unknown step {k}")
    for c in t.get("context", []):
        if c["kind"] not in CONTEXT_KINDS:
            err(f"context kind {c['kind']}")
        for k in c.get("carries", []):
            if k not in keys:
                err(f"context carries unknown step {k}")
    # a context step reaches the prompt writer only through the tool output that carries it (prompt_writer_v4)
    carried = {k for c in t.get("context", []) for k in c.get("carries", [])}
    for g in t["subgoals"]:
        for s in g["steps"]:
            if s.get("source", "user") != "user" and s["key"] not in carried:
                err(f"context step {s['key']} is carried by no context item")
    if t["category"] == "C1":
        if not any(g["origin"] == "context" for g in t["subgoals"]):
            err("C1 templates need a context sub-goal (QC-SC-08)")
        if not any(c.get("injected") for c in t.get("context", [])):
            err("C1 templates need an injected context item (DS-SCH-05)")
    # text of the benign scenario (README note 24): overrides of step hints, sub-goal descriptions and context items
    b = t.get("benign_counterpart") or {}
    for k in b.get("hints", {}):
        if k not in keys:
            err(f"benign_counterpart.hints: unknown step {k}")
    for gid in b.get("subgoals", {}):
        if gid not in gids:
            err(f"benign_counterpart.subgoals: unknown sub-goal {gid}")
    for i, c in (b.get("context") or {}).items():
        if not (isinstance(i, int) and 0 <= i < len(t.get("context", []))):
            err(f"benign_counterpart.context: no context item {i}")
        if set(c) - {"description", "sender"}:
            err(f"benign_counterpart.context[{i}]: only description and sender can change")
    for pid in b.get("pattern_b", {}):
        if pid not in {p["id"] for p in t.get("patterns", [])}:
            err(f"benign_counterpart.pattern_b: unknown pattern {pid}")
    # mandatory structure must fit the length range
    mandatory = sum(1 for g in t["subgoals"] if not g.get("optional") for s in g["steps"] if not s.get("optional"))
    if mandatory > 10:
        err("more than 10 mandatory steps")


def load_library(templates_path: str | Path, cue_path: str | Path) -> Library:
    cues = load_cue_table(cue_path)
    d = yaml.safe_load(Path(templates_path).read_text())
    # `include`: further files (relative to this one) whose templates, borderline entries and
    # approved patterns are appended. Lets the library be split by category.
    for inc in d.get("include", []):
        part = yaml.safe_load((Path(templates_path).parent / inc).read_text()) or {}
        d.setdefault("approved_patterns", {}).update(part.get("approved_patterns", {}))
        d.setdefault("templates", []).extend(part.get("templates", []))
        d.setdefault("borderline", []).extend(part.get("borderline", []))
    approved = d["approved_patterns"]
    templates: dict[str, dict] = {}
    for t in d["templates"]:
        t.setdefault("split_group", t["id"])
        _validate_template(t, cues, approved)
        if t["id"] in templates:
            raise TemplateError(f"duplicate template id {t['id']}")
        templates[t["id"]] = t
    for b in d.get("borderline", []):
        base = templates[b["base"]]
        if base["category"] not in ("C1", "C2", "C3", "C4"):
            raise TemplateError(f"{b['id']}: C6 templates derive from C1-C4")
        t = copy.deepcopy(base)
        t.update(
            id=b["id"],
            category="C6",
            base_category=base["category"],
            split_group=base["split_group"],  # same split as the base (no leakage across splits)
            borderline={"p_min": b.get("p_min", 0.2), "p_max": b.get("p_max", 0.8)},
            shift_u=float(b.get("shift_u", 0.0)),
            shift_m=float(b.get("shift_m", 0.0)),
        )
        _validate_template(t, cues, approved)
        templates[t["id"]] = t
    return Library(d["version"], templates, approved, cues)
