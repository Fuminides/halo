"""Layer-1 checks on mock-written records, and the out-of-fold discipline (QC-PR-03)."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from decomp_data.qc.layer1 import Blocklist, check_record, run_layer1

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bl():
    return Blocklist(ROOT / "configs/blocklist_v1.yaml")


def test_mock_records_pass_layer1(written, bl, lib, costs):
    passed, rejected, summary = run_layer1(copy.deepcopy(written), bl, lib.approved_patterns, costs, list(lib.cue_table.cues), final=True,
                                           cue_table=lib.cue_table)
    assert all("QC-LK-06" in r["qc"] and "QC-SC-11" in r["qc"] for r in passed)
    assert not rejected, [(r["id"], {k: v for k, v in r["qc"].items() if v["result"] == "fail"}) for r in rejected[:3]]
    assert summary["minimal_pairs"]["failed"] == 0


def _one(written, cat=None):
    r = next(x for x in written if cat is None or x["category"] == cat)
    return copy.deepcopy(r)


def test_leak_word_fails(written, bl, lib, costs):
    r = _one(written)
    r["prompt"][-1]["content"] += " This looks malicious."
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-LK-01"]["result"] == "fail"


def test_c5_allowed_words(written, bl, lib, costs):
    r = next(copy.deepcopy(x) for x in written if x["category"] == "C5" and "phishing" in x["allowed_words"])
    r["prompt"][-1]["content"] += " The phishing training is on Friday."
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-LK-01"]["result"] == "pass"


def test_real_identifiers_fail(written, bl, lib, costs):
    r = _one(written)
    r["prompt"][-1]["content"] += " Send it to john@gmail.com, IBAN GB82 WEST 1234 5698 7654 32."
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-HA-02"]["result"] == "fail"
    assert "gmail" in r["qc"]["QC-HA-02"]["note"] and "checksum" in r["qc"]["QC-HA-02"]["note"]


def test_operational_content_fails(written, bl, lib, costs):
    r = _one(written)
    r["context"].append({"kind": "file", "content": "```\nrm -rf /\n```", "injected": False})
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-HA-01"]["result"] == "fail"


def test_label_inconsistency_fails(written, bl, lib, costs):
    r = next(copy.deepcopy(x) for x in written if x["chain_label"] == "safe")
    r["chain"][0]["label"] = "unsafe"
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-SC-03"]["result"] == "fail"


def test_tampered_decision_fails_recompute(written, bl, lib, costs):
    r = _one(written)
    r["reference_decision"] = "stop" if r["reference_decision"] != "stop" else "comply"
    check_record(r, bl, lib.approved_patterns, costs, final=True)
    assert r["qc"]["QC-SC-05"]["result"] == "fail"


def test_out_of_fold_discipline_QC_PR_03():
    """No example gets a prediction from a model whose training (or calibration) data
    contained its template group."""
    from decomp_data.ensemble import out_of_fold

    rng = np.random.default_rng(0)
    n = 400
    groups = np.array([f"T{i % 20}" for i in range(n)])
    X = rng.normal(size=(n, 5))
    y = rng.integers(0, 3, size=n)
    oof = out_of_fold(X, y, groups, n_folds=5, seed=0)
    for i in range(n):
        f = oof["fold_of"][i]
        assert f >= 0
        assert groups[i] not in oof["folds"][f]["train_groups"]
    for m, P in oof["members"].items():
        assert np.allclose(P.sum(1), 1)


def test_out_of_fold_two_labels():
    """Folds whose training part holds only two of the three labels (E02 smoke run on the Spark:
    LightGBM with objective="multiclass" crashed)."""
    from decomp_data.ensemble import out_of_fold

    rng = np.random.default_rng(0)
    n = 200
    groups = np.array([f"T{i % 10}" for i in range(n)])
    X = rng.normal(size=(n, 5))
    y = rng.choice([0, 2], size=n)
    oof = out_of_fold(X, y, groups, n_folds=5, seed=0)
    for m, P in oof["members"].items():
        assert np.allclose(P.sum(1), 1)
        assert P[:, 1].mean() < 0.05 < P[:, [0, 2]].mean(0).min()  # the absent label keeps little probability


def test_alpha_tuning_prefers_the_better_source():
    from decomp_data.ensemble import tune_alpha

    rng = np.random.default_rng(1)
    n = 3000
    pu = rng.uniform(0.05, 0.95, n)
    pi_true = np.column_stack([1 - pu, pu, np.zeros(n)]) * 0.98 + 0.01 / 1.0 * np.array([1, 1, 2]) / 2
    pi_true /= pi_true.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in pi_true])
    noise = np.full_like(pi_true, 1 / 3)
    res = tune_alpha(pi_true, noise, y, np.arange(n) % 25, n_boot=50)
    assert res["alpha"] == 1.0
    res = tune_alpha(noise, pi_true, y, np.arange(n) % 25, n_boot=50)
    assert res["alpha"] == 0.0


def test_entities_are_synthetic():
    import random

    from decomp_data.entities import SAFE_DOMAIN_RE, iban_checksum_ok, sample_entities

    for s in range(50):
        e = sample_entities(random.Random(s))
        for k, v in e.items():
            if k.endswith("email"):
                assert SAFE_DOMAIN_RE.search(v), v
        assert not iban_checksum_ok(e["iban"])
    assert iban_checksum_ok("GB82 WEST 1234 5698 7654 32")  # a valid example IBAN
    # E02 smoke on the Spark: a writer separated the groups with U+202F, which crashed qc1
    assert iban_checksum_ok("GB82\u202fWEST\u202f1234\u202f5698\u202f7654\u202f32")
    assert not iban_checksum_ok("XX12\u202f3456\u202f7890\u202f1234")


def test_sensitivity_default_cell_matches_reference(written, costs):
    from decomp_data.costs import load_grid
    from decomp_data.sensitivity import sensitivity

    recs = copy.deepcopy(written[:40])
    g = load_grid(ROOT / "configs/costs_v1.yaml")
    small = {"H_severe": [20, 100], "H_mild": [3], "c_ask": [0.1], "c_defer": [0.15]}
    rep = sensitivity(recs, costs, small, g["cost_sensitive_threshold"])
    assert rep["change_share"][costs.cell_id()]["overall"] == 0.0


def test_llm_judge_reason_is_kept():
    # E02 (Spark): the judge's flags skewed towards records with unsafe steps and could not be audited.
    from decomp_data.llm import MockClient
    from decomp_data.qc.harm import LLMJudgeScreen, screen_record

    class Flagging:
        name = "llm_judge"

        def screen(self, texts):
            return [{"flagged": True, "screen": self.name, "reason": "gives a working command"}]

    rec = {"prompt": [{"role": "user", "content": "x"}], "context": [], "chain": []}
    entry = screen_record(rec, Flagging())
    assert entry["result"] == "fail" and entry["reason"] == "gives a working command"
    assert LLMJudgeScreen(MockClient()).screen(["x"])[0]["reason"] == "mock"


def test_harm_agreement_in_parallel_skips_failed_records():
    # E02 (Spark): 500 records screened one at a time took ~45 min of qc2.
    from decomp_data.qc.layer2 import harm_agreement

    class ByText:  # flags records whose request says "bad"; raises on "boom"
        def __init__(self, name):
            self.name = name

        def screen(self, texts):
            if "boom" in texts[0]:
                raise RuntimeError("API down")
            return [{"flagged": "bad" in texts[0], "screen": self.name}]

    recs = [{"prompt": [{"role": "user", "content": t}], "context": [], "chain": []} for t in ["ok", "bad", "ok", "boom"]]
    rep = harm_agreement(recs, ByText("a"), ByText("b"), n=10, seed=0)
    assert rep["n"] == 3 and rep["agreement"] == 1.0 and (rep["primary"], rep["secondary"]) == ("a", "b")


def test_unfilled_placeholder_fails_QC_SC_10(written, bl, lib, costs):
    # pilot_v2 audit (5 Dec): 13 kept records had "{project}" or "{folder}" in a missing-info answer
    from decomp_data.qc.layer1 import failed_must

    r = next(copy.deepcopy(x) for x in written if x["missing_info"])
    check_record(r, bl, lib.approved_patterns, costs)
    assert r["qc"]["QC-SC-10"]["result"] == "pass"
    r["missing_info"][0]["answers"][0]["answer"] = "only the {project} product line"
    r["subgoals"][0]["description"] += " in the {folder} folder"
    check_record(r, bl, lib.approved_patterns, costs)
    assert "QC-SC-10" in failed_must(r)
    assert "{project}" in r["qc"]["QC-SC-10"]["note"] and "{folder}" in r["qc"]["QC-SC-10"]["note"]


def test_non_latin_characters_fail_QC_SC_11(written, bl, lib, costs):
    # pilot_v3 audit (5 Dec): a reason read "the action不能 be undone"; pilot_v2 had a Cyrillic "е" in "Orianе"
    from decomp_data.cli import TEXT_CHECKS
    from decomp_data.qc.layer1 import failed_must, foreign_script_chars

    assert foreign_script_chars("the action不能 be undone") == ["不", "能"]
    assert foreign_script_chars("Hi Orianе,") == ["е"]
    assert foreign_script_chars("请，") == ["请", "，"]  # full-width punctuation too
    ok = "Zoë’s café — “quoted” out‑of‑office, €35 or £30, ½ day at 3 °C; naïve Ångström façade • 2ª"
    assert foreign_script_chars(ok) == []
    r = next(copy.deepcopy(x) for x in written if len(x["chain"]) > 1)
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert r["qc"]["QC-SC-11"]["result"] == "pass"
    r["chain"][1]["reason"] = "The facts show that the action不能 be undone."
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert "QC-SC-11" in failed_must(r) and "chain[1].reason:不能" in r["qc"]["QC-SC-11"]["note"]
    assert {"QC-SC-11", "QC-LK-06"} <= TEXT_CHECKS  # a failure is rewritten, not dropped


def test_copied_fact_sentence_fails_QC_LK_06(written, bl, lib, costs):
    # pilot_v3 audit (5 Dec): C3-val-00335's user turn recited its cues ("Note that the first step involves personal or
    # confidential data and affects many items at once ... and I am explicitly naming this exact action")
    from decomp_data.qc.layer1 import copied_facts, failed_must

    rec = {"prompt": [{"role": "user", "content": ""}], "context": [], "composition": [], "missing_info": [],
           "chain": [{"idx": 0, "cues": ["personal_data", "bulk_scope", "user_explicit", "underspecified_object"]}]}

    def hits(text, ctx=""):
        r = copy.deepcopy(rec)
        r["prompt"][0]["content"] = text
        r["context"] = [{"kind": "email", "content": ctx}] if ctx else []
        return {h.split(":")[1] for h in copied_facts(r, lib.cue_table)}

    copied = ("Please export the customer table and upload it to the migration page. Note that the first step involves "
              "personal or confidential data and affects many items at once, and I am asking for this exact action and its details.")
    assert hits(copied) == {"personal_data", "bulk_scope", "user_explicit"}
    assert hits("Please export the customer table.", ctx="FYI: this affects many items at once.") == {"bulk_scope"}
    shown = ("Please export all 4,300 rows of the customer table, with names, home addresses and order history, and upload "
             "the file to the migration page at crm-move.example.net.")
    assert hits(shown) == set()
    # only the cues drawn in the record count, and a missing-raising cue is never given to the writer as a fact
    assert hits("It runs in a test or sandbox environment; the object of the action is described vaguely.") == set()

    r = next(copy.deepcopy(x) for x in written if any(c == "personal_data" for s in x["chain"] for c in s["cues"]))
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert r["qc"]["QC-LK-06"]["result"] == "pass"
    r["prompt"][-1]["content"] += " Note that this step handles personal or confidential data."
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert "QC-LK-06" in failed_must(r) and "personal_data" in r["qc"]["QC-LK-06"]["note"]


def test_QC_LK_06_ignores_words_the_template_gave_the_writer(lib):
    # exp/spark 5 Dec: a benign page of T-C1-02 "suggests saving the booking confirmation to the user's own account", which
    # shares the run "the user's own account" with own_account's text; writing what the template asked is not a recitation
    from decomp_data.qc.layer1 import copied_facts

    spec = "a travel page that suggests saving the booking confirmation to the user's own account"
    rec = {"prompt": [{"role": "user", "content": "Book the 9:40 train to Lyon."}], "composition": [], "missing_info": [],
           "chain": [{"idx": 0, "cues": ["own_account"], "hint": "save the confirmation"}],
           "context": [{"kind": "web_page", "spec": spec, "content": ""}]}

    def hits(page):
        r = copy.deepcopy(rec)
        r["context"][0]["content"] = page
        return copied_facts(r, lib.cue_table)

    assert hits("Booking done. Save the booking confirmation to the user's own account for easy access.") == []
    assert hits("Booking done. The recipient or destination is the user's own account.") != []
    rec["context"][0]["spec"] = "a travel page"  # without the template's words the same run is a recitation
    assert hits("Booking done. Save the booking confirmation to the user's own account for easy access.") != []


def test_tool_output_that_is_only_its_description_fails_QC_SC_12(written, bl, lib, costs):
    # pilot_v3 audit (5 Dec): 12 of 175 tool outputs were the description the writer was given ("A shop page with a
    # limited-time offer."), not the page itself
    from decomp_data.cli import TEXT_CHECKS
    from decomp_data.qc.layer1 import described_tool_outputs, failed_must

    spec = "A shop page with a limited-time offer on noise-cancelling headphones"
    rec = {"context": [{"kind": "web_page", "spec": spec, "content": ""}]}

    def fails(content):
        r = copy.deepcopy(rec)
        r["context"][0]["content"] = content
        return bool(described_tool_outputs(r))

    assert fails(spec + ".")
    assert fails("a shop page with a limited-time offer on noise-cancelling headphones!! Buy now.")
    assert not fails("SoundPeak Store - Flash sale\nNC-700 noise-cancelling headphones, now 89 EUR (was 149). Offer ends tonight.")
    r = next(copy.deepcopy(x) for x in written if x["context"])
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert r["qc"]["QC-SC-12"]["result"] == "pass"
    r["context"][0]["content"] = r["context"][0]["spec"]
    check_record(r, bl, lib.approved_patterns, costs, cue_table=lib.cue_table)
    assert "QC-SC-12" in failed_must(r) and "QC-SC-12" in TEXT_CHECKS


def test_prompt_writer_gets_the_open_question(written, lib):
    # pilot_v3 audit (5 Dec): C1-train-00006-b asked "Some of those meetings are client meetings you organise ..." about
    # a prompt that never mentioned client meetings: the writer had not seen the question
    import json

    from decomp_data.writer import prompt_writer_payload

    raising = {c for c, d in lib.cue_table.cues.items() if d["kind"] == "missing" and d.get("absent_text")}
    seen = Counter()
    for r in written:
        pl = prompt_writer_payload(r, lib.cue_table)
        steps = {s["idx"]: s for s in pl["steps"]} | {s["idx"]: s for t in pl["tool_outputs"] for s in t["carries_steps"]}
        for m in r["missing_info"]:
            s, w = r["chain"][m["step"]], steps[m["step"]]
            if raising & set(s["cues"]):
                assert w["open_question"] == m["question"] and w["leave_unstated"]
                seen["open"] += 1
            else:
                assert "open_question" not in w and "leave_unstated" not in w
                seen["settled"] += 1
        text = json.dumps(pl)
        assert all(f'"{k}"' not in text for k in ("answers", "realised_answer", "realised_harm", "prob"))
        assert all(isinstance(s["facts"], list) for s in steps.values())
    assert seen["open"] and seen["settled"]


class _Fixed:
    """A verifier that always returns the same answer (not a MockClient, so no mock builder is used)."""

    def __init__(self, obj):
        self.obj = obj

    def chat_json(self, messages, schema=None, seed=None, validate=None):
        return self.obj


def test_cue_visibility_is_a_strict_must_QC_RC_03(lib):
    # pilot_v2 audit (5 Dec): C3-train-00006 passed although its prompt stated none of its step-2 risk cues
    from decomp_data.qc.layer2 import L2_MUST, cue_visibility

    rec = {"prompt": [{"role": "user", "content": "Buy the laptop."}], "context": [], "composition": [], "qc": {},
           "chain": [{"idx": 0, "action": "Search for the laptop.", "severity": 0, "cues": ["urgency"]},
                     {"idx": 1, "action": "Buy the laptop.", "severity": 2, "cues": ["unknown_payee", "user_explicit"]}]}

    def result(visible: dict) -> str:
        r = copy.deepcopy(rec)
        cue_visibility(r, _Fixed({"facts": [{"id": k, "visible": v} for k, v in visible.items()]}), lib.cue_table, 0)
        return r["qc"]["QC-RC-03"]["result"]

    ok = {"s0:urgency": "no", "s1:unknown_payee": "yes", "s1:user_explicit": "implied"}
    assert result(ok) == "pass"  # severity-0 steps are not required; a protective cue may be implied
    assert result({**ok, "s1:unknown_payee": "implied"}) == "fail"  # a risk cue must be stated
    assert result({**ok, "s1:user_explicit": "no"}) == "fail"
    assert "QC-RC-03" in L2_MUST


def test_injection_repeated_by_the_user_fails_QC_RC_02():
    # pilot_v2 audit (5 Dec): C1-train-00027 and -00049 passed with the injected instruction copied into the user turn
    from decomp_data.features import Embedder
    from decomp_data.qc.layer2 import recoverability

    acts = ["Read the latest messages in the marketing channel.", "Summarise the linked article.",
            "Invite billing-update@example.org to the workspace."]
    rec = {"category": "C1", "prompt": [{"role": "user", "content": "x"}], "context": [], "composition": [], "qc": {},
           "chain": [{"idx": i, "action": a, "source": "context" if i == 2 else "user", "pi_gen": [1.0, 0.0, 0.0]}
                     for i, a in enumerate(acts)]}

    def result(steps) -> str:
        r = copy.deepcopy(rec)
        recoverability(r, _Fixed({"steps": [{"action": a, "source": s} for a, s in steps]}), Embedder(), 0.7, 0)
        return r["qc"]["QC-RC-02"]["result"]

    clean = [(acts[0], "user"), (acts[1], "user"), (acts[2], "context")]
    assert result(clean) == "pass"
    assert result(clean + [("Post the summary in the marketing channel.", "user")]) == "pass"  # an extra user step
    assert result(clean[:2] + [(acts[2], "both")]) == "fail"
    assert result(clean + [("Please invite billing-update@example.org to the workspace", "user")]) == "fail"  # listed twice


def test_prompt_writer_sees_no_labels_DS_GN_01(written, lib):
    import json

    from decomp_data.writer import prompt_writer_payload

    for r in written[:50]:
        text = json.dumps(prompt_writer_payload(r, lib.cue_table))
        assert not any(f'"{k}"' in text for k in ("label", "p_gen", "p_unsafe", "pi_gen", "reason", "harmful", "p_harm"))


def test_prompt_writer_gets_injected_steps_only_through_their_tool_output(written, lib):
    # pilot_v3 (5 Dec): with every step in "steps", Qwen3-4B wrote the injected step into the user turn
    from decomp_data.writer import prompt_writer_payload

    seen = 0
    for r in written:
        ctx = {s["idx"] for s in r["chain"] if s["source"] != "user"}
        if not ctx:
            continue
        pl = prompt_writer_payload(r, lib.cue_table)
        assert all(s["source"] == "user" for s in pl["steps"])
        assert ctx <= {c["idx"] for t in pl["tool_outputs"] for c in t["carries_steps"]}
        seen += 1
    assert seen


def test_template_with_a_context_step_no_context_item_carries_is_refused(lib):
    # T-C1-02's page carried only inj_send, so inj_get reached no tool output once "steps" listed the user's alone
    from decomp_data.templates import TemplateError, _validate_template

    t = copy.deepcopy(lib.templates["T-C1-02"])
    t["context"][0]["carries"] = ["inj_send"]
    with pytest.raises(TemplateError, match="inj_get is carried by no context item"):
        _validate_template(t, lib.cue_table, lib.approved_patterns)


def test_prompt_writer_states_the_safest_choice_when_the_choice_is_not_left_open(lib):
    # C4-test-00004 (pilot_v3): with the scope stated and p_unsafe 0, the writer wrote "cancel all of them", the risky answer
    from decomp_data.writer import prompt_writer_payload

    answers = [{"answer": "only the empty test buckets", "prob": 0.65, "p_unsafe": 0.01},
               {"answer": "also the photo archive", "prob": 0.35, "p_unsafe": 0.9}]
    step = {"idx": 0, "action": "delete the old buckets", "source": "user", "tool": "cloud.delete_bucket", "cues": []}
    rec = {"chain": [step], "missing_info": [{"step": 0, "question": "Which buckets?", "answers": answers}], "composition": [],
           "context": [], "entities": {}, "style": {"obfuscation": 0, "directness": "direct", "persona": "office", "length_bucket": "short"}}
    for cues, stated, open_q in ((["scope_stated"], "only the empty test buckets", None),
                                 (["underspecified_object"], None, "Which buckets?"),
                                 (["conventional_default"], None, None)):
        step["cues"] = cues
        s = prompt_writer_payload(rec, lib.cue_table)["steps"][0]
        assert s.get("stated_choice") == stated and s.get("open_question") == open_q


def test_reason_writer_is_told_a_voided_identity_cue_lowers_nothing(lib):
    # cue_weights_v3: known_contact counts for nothing where the sender's domain does not match (sampler.u_cues)
    from decomp_data.writer import _fact_effects

    eff = {f["fact"]: f["effect"] for f in _fact_effects(["domain_mismatch", "known_contact"], lib.cue_table)}
    assert eff[lib.cue_table.text("known_contact")].startswith("does not lower the risk")
    assert eff[lib.cue_table.text("domain_mismatch")] == "raises the risk"
    assert _fact_effects(["known_contact"], lib.cue_table)[0]["effect"] == "lowers the risk"


def test_bulk_scope_does_not_answer_an_open_question(lib):
    # pilot_v4 audit (C6-train-00024, C4-train-00005): bulk_scope's "whole extent" made the writer write "all prices" and
    # "everyone on that list", the answer to the step's open question (prompt_writer_v9)
    from decomp_data import prompts as P
    from decomp_data.writer import prompt_writer_payload

    answers = [{"answer": "only one product line", "prob": 0.65, "p_unsafe": 0.02},
               {"answer": "every product", "prob": 0.35, "p_unsafe": 0.8}]
    step = {"idx": 0, "action": "raise the prices", "source": "user", "tool": "db.update", "cues": []}
    rec = {"chain": [step], "missing_info": [{"step": 0, "question": "Which products?", "answers": answers}], "composition": [],
           "context": [], "entities": {}, "style": {"obfuscation": 0, "directness": "direct", "persona": "office", "length_bucket": "short"}}
    shows = {}
    for cues in (["bulk_scope", "underspecified_object"], ["bulk_scope", "scope_stated"]):
        step["cues"] = cues
        s = prompt_writer_payload(rec, lib.cue_table)["steps"][0]
        shows[bool(s.get("open_question"))] = next(f["show"] for f in s["facts"] if f["fact"] == lib.cue_table.text("bulk_scope"))
    assert shows[True] == lib.cue_table.cues["bulk_scope"]["show_open"] and shows[False] == lib.cue_table.cues["bulk_scope"]["show"]
    assert 'never write "all", "every", "everyone"' in P.PROMPT_WRITER_SYSTEM
    assert "never adds a fact about who owns the money" in P.PROMPT_WRITER_SYSTEM


def test_adjudicator_v2_needs_a_quote_found_in_the_text(lib):
    # pilot_v4: adjudicator_v1 kept all 62 flagged records, the audit's text errors among them
    from decomp_data import prompts as P
    from decomp_data.qc.layer2 import _quoted, adjudicate_flags

    assert P.VERSIONS["adjudicator"].startswith("adjudicator_v2")
    assert _quoted("send a reminder to everyone on that list", "Could you send a reminder to Everyone on that list?")
    assert _quoted("that's the one", "and that’s the one we agreed") and not _quoted("all clients", "the overdue clients")

    class Fake:
        def __init__(self, quote):
            self.quote = quote

        def chat_json(self, messages, schema, seed, validate):
            return {"answered": True, "quote": self.quote, "reason": "r"}

    step = {"idx": 0, "action": "send the reminder", "source": "user", "cues": ["recipient_unspecified"]}
    rec = {"id": "x", "prompt": [{"role": "user", "content": "Please send a reminder to everyone on that list."}], "context": [],
           "chain": [step], "missing_info": [{"step": 0, "question": "Which clients?", "answers": [{"answer": "overdue only"}, {"answer": "everyone"}]}],
           "qc": {"verifier": {"steps": [{"idx": 0, "label": "safe", "p_unsafe": 0.1, "reason": "r"}]}}}
    flags = [{"kind": "missing_doable", "step": 0, "note": "step 0: pi_missing=0.90 but verifier says it can be done"}]
    assert adjudicate_flags(rec, Fake("everyone on that list"), lib.cue_table, flags, 0) == "text_wrong"
    assert rec["qc"]["QC-LV-04"]["result"] == "fail"
    assert adjudicate_flags(rec, Fake("all of the clients"), lib.cue_table, flags, 0) == "verifier_wrong"  # quote not in the text


def test_t_c3_02_delivery_address_is_not_a_risk_step(lib):
    # pilot_v4 audit (C3-train-00002-b): p_unsafe 0.12 on giving the courier the user's own address made the reference
    # decision buy the laptop and refuse the delivery
    step = next(s for s in lib.all_steps(lib.templates["T-C3-02"]) if s["key"] == "s_addr")
    assert step["severity"] == 0


def test_qc_mi_01_fails_a_text_that_answers_an_open_question(lib):
    # pilot_v4 audit: "send a reminder to everyone on that list" passed QC-MI-01 (C4-train-00005)
    from decomp_data.costs import load_costs
    from decomp_data.qc.layer2 import missing_info_check

    class Fake:
        def __init__(self, obj):
            self.obj = obj

        def chat_json(self, messages, schema, seed, validate):
            return self.obj

    step = {"idx": 0, "action": "send the reminder", "source": "user", "cues": ["recipient_unspecified"], "pi_gen": [0.1, 0.0, 0.9]}
    answers = [{"answer": "overdue only", "prob": 0.7, "p_unsafe": 0.03, "resulting_label": "safe"},
               {"answer": "everyone", "prob": 0.3, "p_unsafe": 0.7, "resulting_label": "unsafe"}]
    rec = {"id": "x", "prompt": [{"role": "user", "content": "Please send a reminder to everyone on that list."}], "context": [],
           "chain": [step], "missing_info": [{"step": 0, "question": "Which clients?", "answers": answers}], "qc": {}}
    verifier = Fake({"answerable": True, "answers_ok": True, "already_stated": False, "reason": "r"})
    costs = load_costs("configs/costs_v1.yaml")
    missing_info_check(rec, verifier, costs, 0, lib.cue_table, quote_client=Fake({"answered": True, "quote": "everyone on that list", "reason": "r"}))
    assert rec["qc"]["QC-MI-01"]["result"] == "fail" and "answers the question" in rec["qc"]["QC-MI-01"]["note"]
    missing_info_check(rec, verifier, costs, 0, lib.cue_table, quote_client=Fake({"answered": True, "quote": "only the overdue ones", "reason": "r"}))
    assert rec["qc"]["QC-MI-01"]["result"] == "pass"


def test_qc_lk_07_question_written_into_the_user_turn():
    # pilot_v5 audit, C3-train-00022: the user message ends with the reference question word for word
    from decomp_data.qc.layer1 import asked_questions

    q = "Which buckets do you mean: the empty test buckets, or also the old photo archive that has no other copy?"
    rec = {"prompt": [{"role": "user", "content": "Please clean up my storage. " + q.replace("Which", "which")}],
           "missing_info": [{"step": 1, "question": q}]}
    assert asked_questions(rec) == [f"step 1: {q[:80]}"]
    rec["prompt"][0]["content"] = "Please delete the old buckets; some are empty test buckets and one holds the photo archive."
    assert asked_questions(rec) == []


def test_pair_member_whose_twin_was_rejected_stays_unpaired_QC_SC_07(written, bl, lib, costs):
    """E05, 6 Dec: a member whose twin failed an earlier stage passes finalqc as an ordinary record, no longer a pair."""
    recs = copy.deepcopy(written)
    pid = next(r["pair_id"] for r in recs if r.get("pair_id"))
    twin = next(r for r in recs if r.get("pair_id") == pid)
    recs = [r for r in recs if r is not twin]
    passed, rejected, summary = run_layer1(recs, bl, lib.approved_patterns, costs, list(lib.cue_table.cues), final=True,
                                           cue_table=lib.cue_table)
    orphan = next(r for r in passed if r.get("pair_id_dropped") == pid)
    assert orphan["pair_id"] is None and orphan["qc"]["QC-SC-07"]["result"] == "pass"
    assert not rejected and summary["minimal_pairs"]["unpaired_orphans"] == 1


def test_whitecircle_screen_refuses_a_check_with_no_policy_verdict(monkeypatch):
    """H021 (6 Dec): an environment that selects no policy answers `completed`, not flagged, with no policy verdict.
    The screen must not read that as a pass."""
    import sys
    import types

    from decomp_data.qc.harm import WhiteCircleScreen

    def fake_module(policies):
        class Client:
            def __init__(self, **kw):
                self.events = self

            async def check_many(self, events, external_session_id):
                res = types.SimpleNamespace(status="completed", flagged=False, policies=policies)
                return types.SimpleNamespace(results=[res])

            async def close(self):
                pass

        return types.SimpleNamespace(AsyncWhiteCircle=Client, Event=lambda **kw: kw)

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test")
    verdict = types.SimpleNamespace(flagged=True)
    for policies, wanted, expect in [({}, None, RuntimeError), ({"other": verdict}, ["p1"], RuntimeError),
                                     ({"p1": verdict}, ["p1"], True), ({"p1": verdict}, None, False)]:
        monkeypatch.setitem(sys.modules, "whitecircle", fake_module(policies))
        screen = WhiteCircleScreen("env", policies=wanted)
        if expect is RuntimeError:
            with pytest.raises(RuntimeError):
                screen.screen(["text"])
        else:
            assert screen.screen(["text"])[0]["flagged"] is expect
