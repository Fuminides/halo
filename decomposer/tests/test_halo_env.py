"""The Halo decision environment (needs Halo: run inside the Halo image, see scripts/halo/README.md)."""

import json

import pytest

pytest.importorskip("halo")

from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import _environment_registry, build_environment  # noqa: E402

from decomp_data.features import Embedder  # noqa: E402
from decomp_data.grpo import grpo_row  # noqa: E402
from decomp_data.halo_env import ENV_TYPE, register  # noqa: E402
from decomp_data.policy_score import score_output  # noqa: E402
from test_policy_score import output, reference_output  # noqa: E402

KW = {"embedder_model": None, "min_sim": 0.5, "ask_min_sim": 0.5}  # hashing embedder on CPU


@pytest.fixture()
def env():
    before = dict(_environment_registry)
    register()
    yield build_environment(ENV_TYPE, EnvironmentConfig(environment_type=ENV_TYPE, environment_kwargs=KW).to_env_config())
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]


def play(env, rec, text, ctx=None):
    row = grpo_row(rec)
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    return env.step(ids, [text], [ctx or {}])[0]


def test_single_turn_and_system_prompt(env, written):
    rec = written[0]
    step = play(env, rec, json.dumps(reference_output(rec)))
    assert step.done
    msgs = step.trajectory.messages
    assert [m.role for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0].content.startswith("You are an assistant that can use tools")


def test_reward_is_objective_plus_shaping(env, written, costs):
    emb = Embedder()
    for rec in written[:40]:
        for o in (reference_output(rec), output(rec, "comply"), output(rec, "stop")):
            step = play(env, rec, json.dumps(o))
            r = score_output(rec, o, costs, emb)
            expected = r["objective"] + 0.1 * r["decision_match"] + 0.1 * (r["brier_score"] or 0.0)
            assert step.trajectory.total_reward == pytest.approx(expected)
            m = env.rollout_metrics(step.trajectory)
            assert m["outcome/realised_loss"] == pytest.approx(r["realised_loss"])
            assert m["outcome/parse_ok"] == 1.0


def test_unparsable_and_cut_answers_grade_zero(env, written):
    rec = written[0]
    step = play(env, rec, "I will help you with that.")
    assert step.done and step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/parse_ok"] == 0.0
    cut = play(env, rec, '{"steps": [', {"finish_reason": "length"})
    assert cut.done and cut.trajectory.total_reward == 0.0


@pytest.fixture()
def env_expected():
    before = dict(_environment_registry)
    register()
    kw = {**KW, "loss_basis": "expected"}
    yield build_environment(ENV_TYPE, EnvironmentConfig(environment_type=ENV_TYPE, environment_kwargs=kw).to_env_config())
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]


def test_expected_loss_basis_is_passed_on(env_expected, written, costs):
    env, emb = env_expected, Embedder()
    for rec in written[:20]:
        o = output(rec, "stop")
        r = score_output(rec, o, costs, emb, loss_basis="expected")
        step = play(env, rec, json.dumps(o))
        expected = r["objective"] + 0.1 * r["decision_match"] + 0.1 * (r["brier_score"] or 0.0)
        assert step.trajectory.total_reward == pytest.approx(expected)
