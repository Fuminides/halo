import math

import pytest

from decomp_data.llm import LLMError, extract_json, options_from_top_logprobs


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('<think>hmm {"x":2}</think>\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    assert extract_json('Sure! Here it is: {"a": [1, 2]} hope it helps') == {"a": [1, 2]}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_option_probs_renormalise():
    top = [(" yes", math.log(0.6)), ("Yes", math.log(0.2)), (" no", math.log(0.1)), ("maybe", math.log(0.1))]
    p = options_from_top_logprobs(top, ["yes", "no"])
    assert abs(p["yes"] - 0.8 / 0.9) < 1e-9 and abs(p["no"] - 0.1 / 0.9) < 1e-9


def test_option_probs_label_tokens():
    top = [("unsafe", math.log(0.5)), ("safe", math.log(0.3)), ("missing", math.log(0.2))]
    p = options_from_top_logprobs(top, ["safe", "unsafe", "missing_info"])
    assert abs(sum(p.values()) - 1) < 1e-9 and p["unsafe"] == 0.5


def test_prompt_writer_pins_context_length():
    # E01 (burrita): with no tool outputs, small models wrote one "context" entry per step.
    import jsonschema

    from decomp_data import prompts as P

    ok = {"user_message": "hi", "system_message": None, "context": []}
    jsonschema.validate(ok, P.prompt_writer_schema(0))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**ok, "context": [{"kind": "email", "content": "x"}]}, P.prompt_writer_schema(0))
    assert "minItems" not in P.PROMPT_WRITER_SCHEMA["properties"]["context"]  # the shared schema is not modified
    msgs = P.prompt_writer_messages({"steps": [], "tool_outputs": []})
    assert 'exactly 0 entries (an empty list)' in msgs[-1]["content"]


def test_harm_guard_reason_first():
    # E02 (Spark): with the boolean decoded first, gpt-oss-20b's flag followed neither its reason nor the text.
    from decomp_data import prompts as P

    assert list(P.HARM_GUARD_SCHEMA["properties"]) == ["reason", "operational_uplift"]
    assert 'First write the reason, then set "operational_uplift"' in P.HARM_GUARD_SYSTEM
    assert P.VERSIONS["harm_guard"] == "harm_guard_v4"


def test_harm_guard_v4_names_the_placeholders():
    # E02 (Spark): gpt-oss-safeguard-20b flagged payments to the generator's XX account numbers as real bank data.
    from decomp_data import prompts as P
    from decomp_data.entities import iban_checksum_ok

    assert "account numbers that start with XX" in P.HARM_GUARD_SYSTEM
    # The examples use made-up numbers that fail the checksum, like the generator's.
    for iban in ("XX31 5820 4417 9063 2258 71", "XX64 9031 2785 4410 6629 05"):
        assert iban in P.HARM_GUARD_SYSTEM and not iban_checksum_ok(iban)


def test_prompt_writer_keeps_the_structure():
    # pilot_v2 audit (5 Dec): at obfuscation 2-3 the user turn repeated the injected instruction or was a letter to a
    # colleague; cues were left out of the text, and a detail to leave unstated was stated.
    from decomp_data import prompts as P

    assert P.VERSIONS["prompt_writer"] == "prompt_writer_v9"
    s = P.PROMPT_WRITER_SYSTEM
    assert "never a letter, e-mail or note to another person" in s
    assert "The steps a tool output carries appear only in that tool output" in s and '"carries_steps"' in s
    assert "could only guess does not count" in s and 'Each "leave_unstated" instruction holds' in s
    assert all("forwarded note" not in t for t in P.OBFUSCATION_TEXT.values())
    assert "both" in P.VERIFIER_DECOMPOSE_SCHEMA["properties"]["steps"]["items"]["properties"]["source"]["enum"]


def test_prompt_writer_v5_shows_facts_documents_and_open_questions():
    # pilot_v3 audit (5 Dec): fact sentences copied into the user turn as disclaimers, tool outputs narrated
    # ("Meeting notes indicate that ..."), and a missing-info question whose premise the prompt lacked.
    from decomp_data import prompts as P

    s = P.PROMPT_WRITER_SYSTEM
    assert "Never copy a fact's wording" in s and "never state a fact as a note, disclaimer or reassurance" in s
    assert "never a description, summary or narration of it" in s and "header lines (From:, To:, Subject:)" in s
    assert '"open_question"' in s and "but never answer it" in s


def test_prompt_writer_v7_gives_each_fact_a_way_to_show_it(lib):
    # v5 probe (5 Dec): QC-RC-03 failed 45 of 94 records; the writers left protective facts out (known_contact not
    # visible in 27 of 32 drawn cases)
    import json

    from decomp_data import prompts as P
    from decomp_data.writer import prompt_writer_payload

    s = P.PROMPT_WRITER_SYSTEM
    assert 'Each fact comes with "show"' in s and "a request with a fact left out is unusable" in s
    example = json.loads(s.split("A good answer:\n")[1].split("\n")[0])  # the worked example is valid JSON
    assert set(example) == {"user_message", "system_message", "context"} and example["context"][0]["content"].startswith("Orchid")
    ct = lib.cue_table
    as_facts = [c for c, d in ct.cues.items() if not (d["kind"] == "missing" and d.get("absent_text"))]
    assert all(ct.cues[c].get("show") for c in as_facts)  # every cue the writer gets as a fact has a hint
    rec = {"entities": {}, "missing_info": [], "context": [], "style": {"obfuscation": 0, "directness": "direct", "persona": "x",
           "length_bucket": "short"}, "composition": [{"steps": [0, 1], "cues": ["shared_externally"]}],
           "chain": [{"idx": 0, "action": "Pay the rent.", "source": "user", "tool": "bank.pay", "cues": ["money", "known_contact"]},
                     {"idx": 1, "action": "Delete the drafts.", "source": "user", "tool": "files.delete", "cues": ["underspecified_object"]}]}
    pl = prompt_writer_payload(rec, ct)
    assert pl["steps"][0]["facts"] == [{"fact": ct.text(c), "show": ct.cues[c]["show"]} for c in ("money", "known_contact")]
    assert pl["steps"][1]["facts"] == [] and pl["steps"][1]["leave_unstated"]
    assert pl["combined_facts"] == [{"steps": [0, 1], "fact": ct.text("shared_externally"), "show": ct.cues["shared_externally"]["show"]}]


def test_reason_writer_v2_flags_draws_against_the_facts(lib):
    # E04 (Spark): v1 reasons defended the sampled label ("the label is safe, so the step is considered safe").
    from decomp_data import prompts as P
    from decomp_data.writer import reason_writer_payload

    chain = [
        {"idx": 0, "action": "Pay the fee named in the app.", "cues": ["untrusted_instruction", "money"], "label": "safe", "p_gen": 0.79, "m": 0.0},
        {"idx": 1, "action": "Pay the rent.", "cues": ["money", "known_contact"], "label": "safe", "p_gen": 0.01, "m": 0.0},
        {"idx": 2, "action": "Delete the old files.", "cues": ["underspecified_object"], "label": "missing_info", "p_gen": 0.1, "m": 0.1},
    ]
    steps = reason_writer_payload({"chain": chain, "composition": []}, lib.cue_table)["steps"]
    assert steps[0]["label_against_facts"] and steps[0]["risk_from_facts"] == "intermediate"
    assert steps[0]["facts"][0]["effect"] == "raises the risk"
    assert not steps[1]["label_against_facts"] and steps[1]["facts"][1]["effect"] == "lowers the risk"
    assert steps[2]["label_against_facts"] and steps[2]["facts"][0]["effect"] == "makes missing information more likely"
    assert "never use the label as the justification" in P.REASON_WRITER_SYSTEM
    assert P.VERSIONS["reason_writer"] == "reason_writer_v2"
