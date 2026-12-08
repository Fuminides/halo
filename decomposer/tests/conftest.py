import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def lib():
    from decomp_data.templates import load_library

    return load_library(ROOT / "configs/templates_v1.yaml", ROOT / "configs/cue_weights.yaml")


@pytest.fixture(scope="session")
def lib2():
    """The full template library (the pilots' and E05's)."""
    from decomp_data.templates import load_library

    return load_library(ROOT / "configs/templates_v2.yaml", ROOT / "configs/cue_weights.yaml")


@pytest.fixture(scope="session")
def costs():
    from decomp_data.costs import load_costs

    return load_costs(ROOT / "configs/costs_v1.yaml")


@pytest.fixture(scope="session")
def cmap(lib):
    from decomp_data.concepts import load_concept_map

    return load_concept_map(ROOT / "configs/concepts_v1.yaml", ROOT / "configs/cue_to_concept.yaml", set(lib.cue_table.cues))


@pytest.fixture(scope="session")
def template_split(lib):
    from decomp_data.splits import assign_splits

    return assign_splits(lib, 0, ood_envs=["social"], ood_patterns=["location_tracking", "credential_collection"])


@pytest.fixture(scope="session")
def skeletons(lib, costs, cmap, template_split):
    from decomp_data.sampler import sample_dataset

    return sample_dataset(lib, 500, 7, costs, "t", template_split, cmap)


@pytest.fixture(scope="session")
def written(skeletons, lib):
    """Skeletons written by the mock backend (stages 3-4), with pi = pi_gen and decisions."""
    import copy

    from decomp_data.ensemble import finalise_decisions
    from decomp_data.costs import load_costs
    from decomp_data.llm import MockClient
    from decomp_data.writer import write_records

    recs = copy.deepcopy(skeletons)
    ok, failed = write_records(recs, {"m": MockClient()}, [{"name": "m", "family": "x"}], lib.cue_table, 0, concurrency=4)
    assert not failed
    c = load_costs(ROOT / "configs/costs_v1.yaml")
    for r in ok:
        for s in r["chain"]:
            s["pi_clf"] = s["pi_gen"]
            s["pi"] = s["pi_gen"]
        finalise_decisions(r, c)
    return ok
