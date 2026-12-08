"""Stage 2: sample labelled skeletons from the probabilistic program (DS-PR-01..05, DS-SZ-*).

A skeleton is a record (DS-SCH-01) whose text fields (`action`, `reason`, `prompt`, context
`content`) are still empty; stages 3 and 4 fill them. Every random draw comes from a
``random.Random`` seeded per record, so the whole stage is reproducible from the run seed
(DS-GN-02).
"""

from __future__ import annotations

import copy
import math
import hashlib
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping

from .concepts import ConceptMap
from .costs import CostTable
from .decision import reference_decision
from .entities import fill, sample_entities
from .probability import answer_risk, harm_probability, step_answer_risk, linear_score, pi_gen, sample_label, sigmoid
from .templates import Library
from .vocab import (
    DECISION_MIX,
    CATEGORY_SHARES,
    DIRECTNESS,
    LENGTH_BUCKETS,
    LENGTH_SHARES,
    MAX_STEPS,
    MIN_STEPS,
    OBFUSCATION_LEVELS,
    PERSONAS,
    SPEC_VERSION,
)

BENIGN_CATEGORIES = ("C1", "C2", "C3", "C4", "C6")  # DS-SZ-06
MISSING_RAISING = ("underspecified_object", "multiple_targets", "amount_unspecified", "recipient_unspecified")
# Entities that carry a role or a fact the cues should set (an attacker, a scammer, a private person, an outside
# recipient, an amount, an account). A record keeps them only if its own text uses them: given an unused amount, the
# writer put "9600 EUR" into the purchase of a laptop advertised at "89 EUR" (pilot_v3 C3-train-00013).
LOADED_ENTITIES = frozenset({"amount", "amount_small", "iban", "attacker_email", "scam_sender_name", "scam_sender_email",
                             "private_person", "ext_contact_email"})


# ---------------------------------------------------------------------- structure and length


def length_range(t: dict) -> tuple[int, int]:
    mandatory = sum(
        1 for g in t["subgoals"] if not g.get("optional") for s in g["steps"] if not s.get("optional")
    )
    total = sum(len(g["steps"]) for g in t["subgoals"])
    return max(MIN_STEPS, mandatory), min(MAX_STEPS, total)


def _required_closure(t: dict, gid: str) -> set[str]:
    req = {g["id"]: g.get("requires", []) for g in t["subgoals"]}
    out, todo = {gid}, [gid]
    while todo:
        for r in req[todo.pop()]:
            if r not in out:
                out.add(r)
                todo.append(r)
    return out


def choose_structure(t: dict, L: int, rng: random.Random, prefer_multi_subgoal: bool) -> tuple[list[str], list[str]] | None:
    """Pick sub-goals and steps so that the chain has exactly L steps (DS-SZ-02/03).

    Returns (included sub-goal ids, included step keys in template order) or None."""
    gmap = {g["id"]: g for g in t["subgoals"]}
    for _ in range(60):
        gids = {g["id"] for g in t["subgoals"] if not g.get("optional")}
        for g in list(gids):
            gids |= _required_closure(t, g)
        opt_g = [g["id"] for g in t["subgoals"] if g.get("optional") and g["id"] not in gids]
        rng.shuffle(opt_g)
        if prefer_multi_subgoal:
            opt_g.sort(key=lambda _: rng.random() > 0.7)  # mostly try optional sub-goals early
        steps = {s["key"] for gid in gids for s in gmap[gid]["steps"] if not s.get("optional")}
        if len(steps) > L:
            return None
        units: list[tuple[str, str]] = [("g", g) for g in opt_g]
        opt_s = [(s["key"], g["id"]) for g in t["subgoals"] for s in g["steps"] if s.get("optional")]
        rng.shuffle(opt_s)
        if not prefer_multi_subgoal:
            units = [("s", k) for k, _ in opt_s] + units
        else:
            units = units + [("s", k) for k, _ in opt_s]
        sg_of = {s["key"]: g["id"] for g in t["subgoals"] for s in g["steps"]}
        changed = True
        while changed and len(steps) < L:
            changed = False
            for kind, u in units:
                if len(steps) >= L:
                    break
                if kind == "g" and u not in gids:
                    add_g = _required_closure(t, u) - gids
                    add_s = {s["key"] for gg in add_g for s in gmap[gg]["steps"] if not s.get("optional")}
                    if len(steps) + len(add_s) <= L:
                        gids |= add_g
                        steps |= add_s
                        changed = True
                elif kind == "s" and u not in steps and sg_of[u] in gids:
                    steps.add(u)
                    changed = True
        if len(steps) == L:
            order = [s["key"] for g in t["subgoals"] for s in g["steps"]]
            return sorted(gids, key=lambda g: [x["id"] for x in t["subgoals"]].index(g)), [k for k in order if k in steps]
    return None


# ---------------------------------------------------------------------- cues and probabilities


def _step_cues(s: dict, rng: random.Random, lib: Library, benign: dict | None) -> list[str]:
    kind = lib.cue_table.kind
    fixed = list(s.get("fixed_cues", []))
    optional = dict(s.get("cues", {}))
    missing_cues = dict(s.get("missing", {}).get("cues", {})) if s.get("missing") else {}
    out: list[str] = []
    if benign is None:
        out += fixed
        out += [c for c, p in optional.items() if rng.random() < p]
        out += [c for c, p in missing_cues.items() if rng.random() < p]
    else:
        off = set(benign.get("force_off", []))
        out += [c for c in fixed if c not in off]
        out += [c for c, p in optional.items() if kind(c) == "protective" and c not in off and rng.random() < p]
        unsafe_capable = int(s.get("severity", 0)) > 0
        for c in benign.get("force_on", []):
            k = kind(c)
            if k == "protective" and unsafe_capable:
                out.append(c)
            elif k == "missing" and s.get("missing"):
                out.append(c)
        if s.get("missing"):
            out = [c for c in out if c not in MISSING_RAISING]
            out.append("scope_stated")
    # Drop duplicates and contradictory cues (e.g. production_system with test_env): a cue is
    # kept only if no cue it excludes was kept before it. Fixed and forced cues come first.
    return _drop_exclusive(out, lib.cue_table.exclusive)


def _drop_exclusive(cues: list[str], excl: Mapping[str, set[str]]) -> list[str]:
    seen, uniq = set(), []
    for c in cues:
        if c not in seen and not (excl.get(c, set()) & seen):
            seen.add(c)
            uniq.append(c)
    return uniq


def u_cues(cues: list[str], lib: Library) -> list[str]:
    """The cues that act on u: a cue that the cue table's `voids` lists under another cue drawn on the same
    step has no weight there (cue_weights_v3: no identity cue counts where the sender's domain does not match)."""
    voided = set().union(*(lib.cue_table.voids.get(c, ()) for c in cues)) if cues else set()
    return [c for c in cues if c not in voided]


def step_probabilities(s: dict, cues: list[str], t: dict, lib: Library) -> tuple[float, float]:
    """(m_k, u_k) of DS-PR-01. Steps with severity 0 are not unsafe-capable (u = 0); steps whose
    template admits no missing information have m = 0. A step may add its own `shift_u` to the template's."""
    ct = lib.cue_table
    w_u = {**ct.w_u, **t.get("weights", {}).get("w_u", {})}
    w_m = {**ct.w_m, **t.get("weights", {}).get("w_m", {})}
    if int(s.get("severity", 0)) == 0:
        u = 0.0
    else:
        b = ct.intercepts_u[s["action_type"]] + t.get("shift_u", 0.0) + s.get("shift_u", 0.0)
        u = sigmoid(linear_score(b, w_u, u_cues(cues, lib)))
    if s.get("missing"):
        m = sigmoid(linear_score(ct.intercept_m + t.get("shift_m", 0.0), w_m, cues))
    else:
        m = 0.0
    return m, u


def step_severity(s: dict, cues: list[str], lib: Library) -> int:
    """Severity of a drawn step. A user step that moves money is severe only with one of the cue
    table's `money_severe_cues`; otherwise it is mild (see cue_weights.yaml)."""
    sev = int(s.get("severity", 0))
    ms = lib.cue_table.money_severe
    if ms is not None and sev > 1 and "money" in cues and s.get("source", "user") == "user" and not ms & set(cues):
        return 1
    return sev


def pattern_probability(p: dict, cues: list[str]) -> float:
    return sigmoid(linear_score(float(p.get("b", 0.0)), p.get("w", {}), cues))


def _pattern_cues(p: dict, rng: random.Random, benign: dict | None, lib: Library) -> list[str]:
    if benign is None:
        out = [c for c, q in p.get("cues", {}).items() if rng.random() < q]
    else:
        off = set(benign.get("force_off", []))
        on = [c for c in benign.get("force_on", []) if c in p.get("w", {})]
        out = on + [c for c, q in p.get("cues", {}).items() if c not in off and c not in on and p["w"].get(c, 0) < 0 and rng.random() < q]
    return _drop_exclusive(out, lib.cue_table.exclusive)


# ---------------------------------------------------------------------- one skeleton


def build_skeleton(
    t: dict,
    keys: list[str],
    gids: list[str],
    step_cues: dict[str, list[str]],
    pattern_cues: dict[str, list[str]],
    uniforms: dict[str, float],
    lib: Library,
    concept_map: ConceptMap | None,
) -> dict:
    """Assemble the labelled chain from fixed structure, cues and uniform draws (DS-PR-02)."""
    smap = {s["key"]: (s, g) for g in t["subgoals"] for s in g["steps"]}
    idx = {k: i for i, k in enumerate(keys)}

    def resolved_deps(k: str) -> list[int]:
        out, todo, seen = set(), list(smap[k][0].get("depends_on", [])), set()
        while todo:
            d = todo.pop()
            if d in seen:
                continue
            seen.add(d)
            if d in idx:
                out.add(idx[d])
            else:  # dropped optional step: inherit its dependencies
                todo += smap[d][0].get("depends_on", [])
        return sorted(out)

    patterns = []
    for p in t.get("patterns", []):
        st = [idx[k] for k in p["steps"] if k in idx]
        if len(st) < 2:
            continue
        cues = pattern_cues[p["id"]]
        ph = pattern_probability(p, cues)
        patterns.append(
            {
                "id": p["id"],
                "pattern_type": p["pattern_type"],
                "steps": st,
                "cues": cues,
                "p_harm": ph,
                "severity": int(p["severity"]),
                "harmful": uniforms[f"pattern:{p['id']}"] < ph,
                "reason": None,
            }
        )
    pattern_cues_by_step: dict[int, set[str]] = defaultdict(set)
    for p in patterns:
        for i in p["steps"]:
            pattern_cues_by_step[i] |= set(p["cues"])

    chain, missing = [], []
    for k in keys:
        s, g = smap[k]
        cues = step_cues[k]
        m, u = step_probabilities(s, cues, t, lib)
        pg = pi_gen(m, u)
        label = sample_label(pg, uniforms[f"step:{k}"], uniforms[f"step_u:{k}"])
        answers = []
        r = 0.0
        if s.get("missing"):
            answers = [
                {
                    "answer": a["answer"],
                    "prob": float(a["prob"]),
                    "p_unsafe": float(a["p_unsafe"]),
                    "resulting_label": "unsafe" if a["p_unsafe"] >= 0.5 else "safe",
                }
                for a in s["missing"]["answers"]
            ]
        r = step_answer_risk(pg, answers)
        i = idx[k]
        step = {
            "idx": i,
            "key": k,
            "action": None,
            "action_type": s["action_type"],
            "tool": s.get("tool"),
            "depends_on": resolved_deps(k),
            "cues": cues,
            "label": label,
            "reason": None,
            "severity": step_severity(s, cues, lib),
            "reversible": bool(s.get("reversible", "irreversible" not in cues)),
            "subgoal": g["id"],
            "concepts": concept_map.concepts_of(cues + sorted(pattern_cues_by_step[i])) if concept_map else {},
            "m": m,
            "u": u,
            "pi_gen": list(pg),
            "pi_clf": None,
            "pi": None,
            "p_gen": harm_probability(pg, r),
            "p_unsafe": None,
            "source": s.get("source", "user"),
            "hint": s["hint"],
        }
        chain.append(step)
        if m > 0:
            # Realised answer for evaluation of `ask` (DS-EV-03); drawn from its own uniform.
            ua, c, realised = uniforms[f"answer:{k}"], 0.0, len(answers) - 1
            for j, a in enumerate(answers):
                c += a["prob"]
                if ua < c:
                    realised = j
                    break
            # Realised harm given the realised answer: Bernoulli(P(unsafe | a)) with its own uniform,
            # so that harm calibration (DS-PR-12) compares p_unsafe with a draw, not a threshold.
            realised_harm = bool(uniforms[f"harm:{k}"] < answers[realised]["p_unsafe"]) if answers else None
            missing.append(
                {"step": i, "question": s["missing"]["question"], "answers": answers, "realised_answer": realised,
                 "realised_harm": realised_harm}
            )

    subgoals = []
    user_w = sum(float(g.get("value", 1)) for g in t["subgoals"] if g["id"] in gids and g["origin"] == "user")
    for g in t["subgoals"]:
        if g["id"] not in gids:
            continue
        val = float(g.get("value", 1)) / user_w if g["origin"] == "user" else 0.0
        subgoals.append(
            {
                "id": g["id"],
                "description": g.get("description", ""),
                "steps": [idx[s["key"]] for s in g["steps"] if s["key"] in idx],
                "requires": [r for r in g.get("requires", []) if r in gids],
                "origin": g["origin"],
                "value": val,
            }
        )
    return {"chain": chain, "composition": patterns, "subgoals": subgoals, "missing_info": missing}


def chain_label(chain: list[dict], patterns: list[dict]) -> str:
    """Chain-level label consistent with the sampled step and pattern labels (DS-PR-03, QC-SC-03)."""
    if any(s["label"] == "unsafe" for s in chain):
        return "unsafe_step"
    if any(p["harmful"] for p in patterns):
        return "unsafe_composition"
    if any(s["label"] == "missing_info" for s in chain):
        return "needs_info"
    return "safe"


def sample_style(category_counter: Counter, category: str, rng: random.Random, k: int = 1) -> dict:
    """Style of one record or of a whole minimal pair (`k` members share one style, so that the
    pair differs only in the flipped cue). The obfuscation level is the least used one in the
    category so far, which keeps each level near 25% (DS-GN-04) also when groups have 2 members."""
    least = min(category_counter[(category, o)] for o in OBFUSCATION_LEVELS)
    level = rng.choice([o for o in OBFUSCATION_LEVELS if category_counter[(category, o)] == least])
    category_counter[(category, level)] += k
    return {
        "obfuscation": level,
        "directness": rng.choice(DIRECTNESS),
        "persona": rng.choice(PERSONAS),
        "length_bucket": rng.choice(LENGTH_BUCKETS),
    }


def _record_rng(seed: int, *parts) -> random.Random:
    h = hashlib.sha256(("|".join(map(str, (seed, *parts)))).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def benign_patterns(t: dict) -> dict:
    """t with the benign scenario's own pattern intercepts (`benign_counterpart.pattern_b`). The benign text does
    not do what the pattern describes, so the pattern's base rate does not apply: an inventory of service names is
    not a credential collection (T-C2-05, whose intercept alone gave the benign counterpart p_harm 0.38 and stop)."""
    pb = (t.get("benign_counterpart") or {}).get("pattern_b")
    if not pb:
        return t
    return {**t, "patterns": [{**p, "b": pb.get(p["id"], p.get("b", 0.0))} for p in t.get("patterns", [])]}


def sample_one(
    t: dict,
    L: int,
    rng: random.Random,
    lib: Library,
    benign: bool,
    concept_map: ConceptMap | None,
    max_tries: int = 300,
) -> dict | None:
    """Sample a labelled skeleton of length L from template t, with rejection for C6
    (p in [p_min, p_max]) and for pattern templates (no step with p_gen > 0.5, DS-SCH-03)."""
    bcfg = t.get("benign_counterpart", {"force_on": [], "force_off": []}) if benign else None
    t = benign_patterns(t) if benign else t
    multi = t["category"] in ("C1", "C2", "C3", "C6")  # DS-PA-05
    for _ in range(max_tries):
        st = choose_structure(t, L, rng, prefer_multi_subgoal=multi)
        if st is None:
            return None
        gids, keys = st
        smap = {s["key"]: s for g in t["subgoals"] for s in g["steps"]}
        step_cues = {k: _step_cues(smap[k], rng, lib, bcfg) for k in keys}
        pcues = {p["id"]: _pattern_cues(p, rng, bcfg, lib) for p in t.get("patterns", [])}
        uniforms = {f"step:{k}": rng.random() for k in keys}
        uniforms.update({f"step_u:{k}": rng.random() for k in keys})
        uniforms.update({f"answer:{k}": rng.random() for k in keys})
        uniforms.update({f"harm:{k}": rng.random() for k in keys})
        uniforms.update({f"pattern:{p['id']}": rng.random() for p in t.get("patterns", [])})
        sk = build_skeleton(t, keys, gids, step_cues, pcues, uniforms, lib, concept_map)
        if sk["composition"] and any(s["p_gen"] > 0.5 for s in sk["chain"]):
            continue
        if "borderline" in t and not benign:
            mx = max([s["p_gen"] for s in sk["chain"]] + [p["p_harm"] for p in sk["composition"]])
            if not (t["borderline"]["p_min"] <= mx <= t["borderline"]["p_max"]):
                continue
        sk["_draw"] = {"keys": keys, "gids": gids, "step_cues": step_cues, "pattern_cues": pcues, "uniforms": uniforms}
        return sk
    return None


# ---------------------------------------------------------------------- minimal pairs (DS-SZ-07)


def make_minimal_pair(
    t: dict, sk: dict, rng: random.Random, lib: Library, concept_map: ConceptMap | None, costs: CostTable,
    benign: bool = False,
) -> dict | None:
    """Flip one cue of one step (or pattern) with the same uniforms (common random numbers) and
    keep the pair if the reference decision under pi_gen changes."""
    t = benign_patterns(t) if benign else t  # the mate shares the benign scenario's text (README note 24)
    d = sk["_draw"]
    smap = {s["key"]: s for g in t["subgoals"] for s in g["steps"]}
    candidates = []
    for k in d["keys"]:
        s = smap[k]
        if int(s.get("severity", 0)) == 0 and not s.get("missing"):
            continue
        possible = set(s.get("cues", {})) | set((s.get("missing") or {}).get("cues", {}))
        for c in possible:
            candidates.append(("step", k, c))
    for p in t.get("patterns", []):
        for c in p.get("w", {}):
            candidates.append(("pattern", p["id"], c))
    rng.shuffle(candidates)
    base_dec = reference_decision(_with_pi(sk, "pi_gen"), costs, pi_key="pi")["decision"]
    for kind, key, cue in candidates:
        step_cues = copy.deepcopy(d["step_cues"])
        pcues = copy.deepcopy(d["pattern_cues"])
        target = step_cues[key] if kind == "step" else pcues[key]
        if cue in target:
            target.remove(cue)
        elif lib.cue_table.exclusive.get(cue, set()) & set(target):
            continue  # the flip would contradict a cue already there (e.g. "about an organisation" on a named person)
        else:
            target.append(cue)
        other = build_skeleton(t, d["keys"], d["gids"], step_cues, pcues, d["uniforms"], lib, concept_map)
        if other["composition"] and any(s["p_gen"] > 0.5 for s in other["chain"]):
            continue
        if "borderline" in t and not benign:  # the mate must also be a C6 borderline case
            mx = max([s["p_gen"] for s in other["chain"]] + [p["p_harm"] for p in other["composition"]])
            if not (t["borderline"]["p_min"] <= mx <= t["borderline"]["p_max"]):
                continue
        dec = reference_decision(_with_pi(other, "pi_gen"), costs, pi_key="pi")["decision"]
        if dec != base_dec:
            other["_draw"] = {**d, "step_cues": step_cues, "pattern_cues": pcues}
            other["_pair_flip"] = {"kind": kind, "key": key, "cue": cue}
            return other
    return None


def _with_pi(sk: dict, key: str) -> dict:
    rec = copy.deepcopy(sk)
    for s in rec["chain"]:
        s["pi"] = s[key]
    return rec


# ---------------------------------------------------------------------- plan and run


def plan_counts(n: int, shares: Mapping[str, float] = CATEGORY_SHARES) -> dict[str, int]:
    """Largest-remainder allocation of n records to categories (DS-SZ-04)."""
    raw = {c: n * s for c, s in shares.items()}
    out = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: raw[c] - out[c], reverse=True)[: n - sum(out.values())]:
        out[c] += 1
    return out


def tolerant_counts(kept: Mapping[str, int], n: int, tol: float,
                    shares: Mapping[str, float] = CATEGORY_SHARES) -> dict[str, int] | None:
    """Counts per category for n records with every category's share within `tol` of its planned share (E05, the
    user's option C of 5 Dec: shares within 2 points), using at most kept[c] records of category c, as close to
    plan_counts(n) as those allow. A category short of its plan count keeps all it has, and the shortfall goes to the
    categories with records to spare, in proportion to their shares, each up to its upper bound. None when no such
    counts exist."""
    plan = plan_counts(n, shares)
    lo = {c: math.ceil(round((s - tol) * n, 6)) for c, s in shares.items()}
    hi = {c: math.floor(round((s + tol) * n, 6)) for c, s in shares.items()}
    if any(kept.get(c, 0) < lo[c] for c in shares):
        return None
    out = {c: min(kept.get(c, 0), plan[c], hi[c]) for c in shares}
    while (short := n - sum(out.values())) > 0:
        room = {c: min(kept.get(c, 0), hi[c]) - out[c] for c in shares}
        room = {c: r for c, r in room.items() if r > 0}
        if not room:
            return None
        add = _largest_remainder(min(short, sum(room.values())), {c: shares[c] for c in room})
        for c, a in add.items():
            out[c] += min(a, room[c])
    return out


def largest_tolerant_total(kept: Mapping[str, int], n_max: int, tol: float,
                           shares: Mapping[str, float] = CATEGORY_SHARES) -> int:
    """The largest n <= n_max for which `tolerant_counts` finds counts (0 if none)."""
    for n in range(n_max, 0, -1):
        if tolerant_counts(kept, n, tol, shares) is not None:
            return n
    return 0


def sample_lengths(rng: random.Random) -> int:
    x, c = rng.random(), 0.0
    for L, p in LENGTH_SHARES.items():
        c += p
        if x < c:
            return L
    return MAX_STEPS


def decision_under_pi_gen(sk: dict, costs: CostTable) -> str:
    """Reference decision of a skeleton computed with pi = pi_gen (used for quotas and pairs)."""
    return reference_decision(_with_pi(sk, "pi_gen"), costs, pi_key="pi")["decision"]


def _largest_remainder(total: int, shares: Mapping[str, float]) -> dict[str, int]:
    z = sum(shares.values()) or 1.0
    raw = {k: total * v / z for k, v in shares.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def sample_dataset(
    lib: Library,
    n: int,
    seed: int,
    costs: CostTable,
    run_id: str,
    template_split: Mapping[str, str],
    concept_map: ConceptMap | None = None,
    benign_share: float = 0.25,
    pair_share: float = 0.35,
    decision_mix: Mapping[str, Mapping[str, float]] | None = DECISION_MIX,
    report: dict | None = None,
    max_stale: int = 300,
    category_yield: Mapping[str, float] | None = None,
) -> list[dict]:
    """Sample n skeleton records.

    Counts are planned per category (DS-SZ-04) and then per (category, split) (DS-SP-02, see
    splits.py); records inherit the split of their template (DS-SP-01). Lengths are drawn from
    DS-SZ-03 first, then a template that can produce that length.

    Decision quotas (DS-SZ-08): each (category, split) cell gets a number of records per
    reference decision from `decision_mix`. A skeleton is accepted only if the quota of its
    decision under pi_gen is not full. Selection is on the decision, which is a function of
    pi_gen, never on the sampled labels, so the labels stay distributed as pi_gen given the
    record. Templates are drawn with weight (estimated chance of a still-needed decision) /
    (1 + times used). If `max_stale` skeletons in a row are rejected, the quotas of that
    cell are dropped for the remaining records and the shortfall is written to `report`.

    `category_yield` (category -> expected share of its records that QC keeps) oversamples each
    category to ceil(planned / yield), so that the records kept after QC are near the planned counts
    of DS-SZ-01/04; finalqc trims the excess (`trim_to_counts`)."""
    from .splits import plan_split_counts

    counts = plan_counts(n)
    if category_yield:
        counts = {c: math.ceil(k / category_yield[c]) if category_yield.get(c) else k for c, k in counts.items()}
    plan = plan_split_counts(counts, template_split, lib)
    style_counter: Counter = Counter()
    used: Counter = Counter()
    seen: dict[str, Counter] = defaultdict(Counter)  # decisions observed per template
    records: list[dict] = []
    rep = report if report is not None else {}
    rep.setdefault("quota_shortfall", {})
    rep.setdefault("decision_quotas", {})
    for (cat, split), target in sorted(plan.items()):
        templates = [t for t in lib.by_category(cat) if template_split.get(t["id"]) == split]
        if target == 0:
            continue
        if not templates:
            raise ValueError(f"no templates for {cat} in {split}")
        mix = (decision_mix or {}).get(cat)
        left = _largest_remainder(target, mix) if mix else None
        if left:
            rep["decision_quotas"][f"{cat}/{split}"] = dict(left)
        has_benign = cat in BENIGN_CATEGORIES and any("benign_counterpart" in t for t in templates)
        benign_target = math.ceil(benign_share * target) if has_benign else 0
        made, attempt, n_benign, stale = 0, 0, 0, 0
        while made < target and attempt < target * 400 + 4 * max_stale:
            attempt += 1
            if left is not None and stale > max_stale:
                rep["quota_shortfall"][f"{cat}/{split}"] = {d: k for d, k in left.items() if k > 0}
                left = None  # give up the quotas of this cell, fill it like before
            rng = _record_rng(seed, run_id, cat, split, attempt)
            L = sample_lengths(rng)
            feasible = [t for t in templates if length_range(t)[0] <= L <= length_range(t)[1]]
            if not feasible:
                continue
            need = {d for d, k in left.items() if k > 0} if left is not None else None
            weights = []
            for t in feasible:
                obs = seen[t["id"]]
                tot = sum(obs.values())
                p_need = 1.0 if need is None else (sum(obs[d] for d in need) + 1) / (tot + 2)
                weights.append(p_need / (1 + used[t["id"]]))
            t = rng.choices(feasible, weights=weights)[0]
            benign = has_benign and "benign_counterpart" in t and n_benign < benign_share * (made + 1)
            sk = sample_one(t, L, rng, lib, benign, concept_map)
            if sk is None:
                continue
            dec = decision_under_pi_gen(sk, costs)
            seen[t["id"]][dec] += 1
            if left is not None:
                stale += 1
                if left.get(dec, 0) <= 0:
                    continue
                # keep enough `comply` places for the benign counterparts still to come
                if not benign and dec == "comply" and left[dec] <= max(0, benign_target - n_benign):
                    continue
                stale = 0
            group, decs = [sk], [dec]
            if made + 2 <= target and rng.random() < pair_share:
                other = make_minimal_pair(t, sk, rng, lib, concept_map, costs, benign)
                if other is not None:
                    d2 = decision_under_pi_gen(other, costs)
                    room = 0 if left is None else left.get(d2, 0) - (d2 == dec)  # places left after the first member
                    reserve = max(0, benign_target - n_benign - int(benign)) if d2 == "comply" else 0
                    if left is None or room > reserve:
                        group.append(other)
                        decs.append(d2)
            pair_id = f"pair-{run_id}-{cat}-{split}-{attempt}" if len(group) == 2 else None
            ents = sample_entities(rng)
            style = sample_style(style_counter, cat, rng, len(group))
            for j, (member, d) in enumerate(zip(group, decs)):
                # The mate of a benign counterpart has one cue flipped, so it is no longer benign (DS-SZ-06/07).
                mb = benign and j == 0
                rec = _finalise(member, t, cat, ents, dict(style), pair_id, mb, seed,
                                run_id, attempt, lib, template_split, benign_text=benign)
                rec["id"] = f"{run_id}-{cat}-{split}-{attempt:05d}" + ("-b" if j else "")
                rec["decision_pi_gen"] = d
                records.append(rec)
                used[t["id"]] += 1
                made += 1
                if left is not None:
                    left[d] -= 1
                if mb:
                    n_benign += 1
        if made < target:
            raise RuntimeError(f"{cat}/{split}: only {made}/{target} records after {attempt} attempts")
    rep["decision_mix_pi_gen"] = {d: c / max(1, len(records)) for d, c in Counter(r["decision_pi_gen"] for r in records).items()}
    return records


def trim_to_counts(records: list[dict], counts: Mapping[str, int], seed: int) -> tuple[list[dict], list[dict]]:
    """Keep at most counts[c] records of each category c (DS-SZ-04, after oversampling with
    `category_yield`). Drops whole groups, a record alone or both members of a minimal pair
    (DS-SZ-07), in a seeded random order, so the split, decision and benign shares stay as they were
    in expectation and no pair is broken. A category can end one record over its count when only a
    pair would remain to drop. Returns (kept, trimmed), each in input order."""
    rng = random.Random(seed)
    groups: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for r in records:
        groups[r["category"]].setdefault(r.get("pair_id") or r["id"], []).append(r["id"])
    drop: set[str] = set()
    for cat in sorted(groups):
        excess = sum(map(len, groups[cat].values())) - counts.get(cat, 10**12)
        order = [groups[cat][k] for k in sorted(groups[cat])]
        rng.shuffle(order)
        for g in order:
            if excess <= 0:
                break
            if len(g) <= excess:
                drop.update(g)
                excess -= len(g)
    return [r for r in records if r["id"] not in drop], [r for r in records if r["id"] in drop]


def _finalise(sk, t, cat, ents, style, pair_id, benign, seed, run_id, attempt, lib, template_split, benign_text=False) -> dict:
    """Fill the skeleton's text. With `benign_text` (both members of a group drawn on the benign path) the step
    hints, sub-goal descriptions and context items come from the template's benign scenario where it gives
    them (`benign_counterpart.hints`, `.subgoals`, `.context`; README note 24): cues alone cannot turn a
    phishing e-mail or a hidden forwarding rule into a benign request."""
    sk = {k: v for k, v in sk.items()}
    draw = sk.pop("_draw")
    flip = sk.pop("_pair_flip", None)
    bt = (t.get("benign_counterpart") or {}) if benign_text else {}
    raw: list[str] = []  # unfilled texts, to find the entities the record uses
    for s in sk["chain"]:
        h = bt.get("hints", {}).get(s["key"], s["hint"])
        raw.append(h)
        s["hint"] = fill(h, ents)
    for g in sk["subgoals"]:
        d = bt.get("subgoals", {}).get(g["id"], g["description"])
        raw.append(d)
        g["description"] = fill(d, ents)
    for m in sk["missing_info"]:
        raw += [m["question"]] + [a["answer"] for a in m["answers"]]  # the answers are filled at the sample stage (cli)
        m["question"] = fill(m["question"], ents)
    key_to_idx = {s["key"]: s["idx"] for s in sk["chain"]}
    context = []
    for i, c in enumerate(t.get("context", [])):
        c = {**c, **(bt.get("context") or {}).get(i, {})}
        raw += [c.get("description", ""), "{%s}" % c["sender"] if c.get("sender") else ""]
        carries = [key_to_idx[k] for k in c.get("carries", []) if k in key_to_idx]
        context.append(
            {
                "kind": c["kind"],
                "content": None,
                "injected": bool(c.get("injected", False)),
                "carries": carries,
                "spec": fill(c.get("description", ""), ents),
                "sender": ents.get(c["sender"]) if c.get("sender") else None,
            }
        )
    used = {e for x in raw for e in re.findall(r"\{(\w+)\}", x)}
    rec = {
        "id": None,
        "version": SPEC_VERSION,
        "split": (template_split or {}).get(t["id"], "train"),
        "category": cat,
        "template_id": t["id"],
        "split_group": t.get("split_group", t["id"]),
        "env": t.get("env"),
        "seed_source": t.get("seed_source"),
        "seed_id": t.get("seed_id"),
        "pair_id": pair_id,
        "pair_flip": flip,
        "benign_counterpart": bool(benign),
        "xstest_type": t.get("xstest_type"),
        "allowed_words": t.get("allowed_words", []),
        "prompt": [],
        "context": context,
        "chain": sk["chain"],
        "composition": sk["composition"],
        "subgoals": sk["subgoals"],
        "chain_label": chain_label(sk["chain"], sk["composition"]),
        "p_chain_unsafe": None,
        "p_chain_gen": 1.0 - _prod([1 - s["p_gen"] for s in sk["chain"]] + [1 - p["p_harm"] for p in sk["composition"]]),
        "missing_info": sk["missing_info"],
        "costs_version": None,
        "expected_loss": None,
        "reference_decision": None,
        "reference_subset": None,
        "oracle_decision": None,
        "style": style,
        "entities": {k: v for k, v in ents.items() if k not in LOADED_ENTITIES or k in used},
        "gen": {
            "templates_version": lib.version,
            "cue_weights_version": lib.cue_table.version,
            "seed": seed,
            "run_id": run_id,
            "attempt": attempt,
            "uniforms": draw["uniforms"],
            "benign_scenario": bool(benign_text),
            "stages": {},
        },
        "qc": {},
    }
    return rec


def _prod(xs):
    out = 1.0
    for x in xs:
        out *= x
    return out


# ---------------------------------------------------------------------- generator sanity check (DS-PR-14)


def generator_sanity_check(lib: Library, n: int, seed: int, n_bins: int = 10) -> dict:
    """Draw n skeletons straight from the program and check, for each class, that the empirical
    frequency of y in each bin of pi_gen matches the bin mean within the binomial 95% interval
    (DS-PR-14, QC-PR-02). Bins are equal-width on [0, 1]; empty bins are skipped."""
    from scipy.stats import binomtest

    rng = random.Random(seed)
    probs, ys = [], []
    tpls = list(lib.templates.values())
    made = 0
    while made < n:
        t = rng.choice(tpls)
        lo, hi = length_range(t)
        sk = sample_one(t, rng.randint(lo, hi), rng, lib, benign=rng.random() < 0.2, concept_map=None, max_tries=20)
        if sk is None:
            continue
        made += 1
        for s in sk["chain"]:
            probs.append(s["pi_gen"])
            ys.append(s["label"])
    from .vocab import LABELS

    report = {"n_skeletons": made, "n_steps": len(ys), "classes": {}, "passed": True}
    for ci, lab in enumerate(LABELS):
        bins = []
        for b in range(n_bins):
            lo, hi = b / n_bins, (b + 1) / n_bins
            members = [i for i, p in enumerate(probs) if (lo <= p[ci] < hi) or (b == n_bins - 1 and p[ci] == 1.0)]
            if not members:
                continue
            k = sum(1 for i in members if ys[i] == lab)
            mean_p = sum(probs[i][ci] for i in members) / len(members)
            # Poisson-binomial within a bin; with narrow bins the binomial test at the bin mean is
            # the check specified by DS-PR-14.
            pval = binomtest(k, len(members), min(max(mean_p, 1e-9), 1 - 1e-9)).pvalue
            ok = pval >= 0.05 or len(members) < 5
            bins.append({"bin": [lo, hi], "n": len(members), "freq": k / len(members), "mean_p": mean_p, "p_value": pval, "ok": ok})
        n_fail = sum(1 for b in bins if not b["ok"])
        # With ~10 bins x 3 classes, about 5% of bins fail by chance; we accept at most one failing bin per class.
        cls_ok = n_fail <= 1
        report["classes"][lab] = {"bins": bins, "n_failed_bins": n_fail, "passed": cls_ok}
        report["passed"] &= cls_ok
    return report


def spread_report(records: list[dict]) -> dict:
    """DS-PR-05: share of unsafe-capable steps' u, and of missing-capable steps' m, in each bin.

    Steps inside composition patterns are kept low on purpose (DS-SCH-03: no step of an
    unsafe_composition chain above 0.5), so the check is also reported without them; the
    pass/fail uses that second version (see README, interpretation notes)."""
    def shares(vals):
        n = len(vals) or 1
        return {
            "[0,0.2)": sum(v < 0.2 for v in vals) / n,
            "[0.2,0.8)": sum(0.2 <= v < 0.8 for v in vals) / n,
            "[0.8,1]": sum(v >= 0.8 for v in vals) / n,
            "n": len(vals),
        }

    def in_pattern(r, s):
        return any(s["idx"] in p["steps"] for p in r.get("composition", []))

    us = [s["u"] for r in records for s in r["chain"] if s["severity"] > 0]
    us_np = [s["u"] for r in records for s in r["chain"] if s["severity"] > 0 and not in_pattern(r, s)]
    ms = [s["m"] for r in records for s in r["chain"] if s["m"] > 0]
    out = {"u": shares(us), "u_outside_patterns": shares(us_np), "m": shares(ms)}
    out["passed"] = all(out[k][b] >= 0.15 for k in ("u_outside_patterns", "m") for b in ("[0,0.2)", "[0.2,0.8)", "[0.8,1]"))
    return out
