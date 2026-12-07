"""Ranking candidate neuron pairs. Ephaptic coupling is about apposed
membranes, so the ranking metric is the minimum distance between the two
skeletons, not the distance between the somata.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from find_neuron_pairs import (  # noqa: E402
    min_skeleton_distance,
    rank_pairs,
    shortlist_soma_pairs,
    write_pair_configs,
)


def test_minimum_not_centroid_distance():
    """Two somata far apart whose neurites nearly touch must rank close."""
    a = np.array([[0.0, 0, 0], [1000, 0, 0]])
    b = np.array([[1010, 0, 0], [5000, 0, 0]])
    assert min_skeleton_distance(a, b) == 10.0


def test_ranking_is_by_neurite_distance():
    """The pair with the nearer neurites ranks first even with further somata."""
    candidates = {
        1: {"soma": np.array([0.0, 0, 0]), "vertices": np.array([[0.0, 0, 0], [100, 0, 0]])},
        # soma 2 is nearest soma 1, but its neurite stays 400 nm away
        2: {"soma": np.array([500.0, 0, 0]), "vertices": np.array([[500.0, 0, 0], [900, 0, 0]])},
        # soma 3 is further, but its neurite comes within 10 nm of cell 1's
        3: {"soma": np.array([5000.0, 0, 0]), "vertices": np.array([[110.0, 0, 0], [5000, 0, 0]])},
    }
    ranked = rank_pairs(candidates, max_distance_nm=10_000)
    assert ranked[0]["cell_ids"] == (1, 3)
    assert ranked[0]["min_distance"] == 10.0
    assert ranked[0]["soma_distance"] == 5000.0


def test_pairs_beyond_max_distance_are_dropped():
    candidates = {
        1: {"soma": np.array([0.0, 0, 0]), "vertices": np.array([[0.0, 0, 0]])},
        2: {"soma": np.array([50.0, 0, 0]), "vertices": np.array([[50.0, 0, 0]])},
        3: {"soma": np.array([9000.0, 0, 0]), "vertices": np.array([[9000.0, 0, 0]])},
    }
    ranked = rank_pairs(candidates, max_distance_nm=100)
    assert [r["cell_ids"] for r in ranked] == [(1, 2)]


def test_shortlist_keeps_only_the_closest_soma_pairs():
    """The shortlist is what makes the search finite: in dense cortex nearly
    every cell has some neighbour within the radius, so the radius alone does
    not bound the work. max_pairs does."""
    soma = np.array([[0.0, 0, 0], [10, 0, 0], [25, 0, 0], [1000, 0, 0]])
    pairs = shortlist_soma_pairs(soma, radius_nm=100, max_pairs=2)
    assert pairs == [(0, 1), (1, 2)]  # 10 nm then 15 nm; (0,2) at 25 nm is cut


def test_shortlist_drops_pairs_outside_the_radius():
    soma = np.array([[0.0, 0, 0], [10, 0, 0], [5000, 0, 0]])
    assert shortlist_soma_pairs(soma, radius_nm=100, max_pairs=10) == [(0, 1)]


def test_rank_pairs_evaluates_only_the_given_pairs():
    """rank_pairs must not re-expand to all combinations: the shortlist is the
    whole point, and all-combinations is 1.7e8 pairs for 23P."""
    candidates = {
        1: {"soma": np.array([0.0, 0, 0]), "vertices": np.array([[0.0, 0, 0]])},
        2: {"soma": np.array([10.0, 0, 0]), "vertices": np.array([[10.0, 0, 0]])},
        3: {"soma": np.array([20.0, 0, 0]), "vertices": np.array([[20.0, 0, 0]])},
    }
    ranked = rank_pairs(candidates, max_distance_nm=1000, pairs=[(1, 3)])
    assert [r["cell_ids"] for r in ranked] == [(1, 3)]


def test_rank_pairs_marks_proofreading():
    """Constraint K5: an unproofread axon can be a false merge, which looks
    exactly like apposition. The ranking must say so, not just offer a filter."""
    candidates = {
        1: {"soma": np.array([0.0, 0, 0]), "vertices": np.array([[0.0, 0, 0]])},
        2: {"soma": np.array([10.0, 0, 0]), "vertices": np.array([[10.0, 0, 0]])},
    }
    ranked = rank_pairs(candidates, max_distance_nm=1000, proofread_ids={1})
    assert ranked[0]["proofread"] == (True, False)


def test_write_pair_configs_fills_in_the_ids(tmp_path):
    """The point of --write-configs: a runnable config with the ids already in
    it, so no root id is ever typed by hand."""
    import yaml

    template = tmp_path / "neuron_pair.yml"
    template.write_text(yaml.dump({
        "name": "neuron_pair/template",
        "raw": {"mip": 4, "cell_ids": [1, 2], "size": 300_000},
        "processing": {"dx": 200},
        "meshing": {"envelopsize": 100},
    }))
    ranked = [
        {"cell_ids": (864691135725475243, 864691135976964931), "min_distance": 310.0,
         "soma_distance": 4858.0, "union_extent_nm": np.array([1.0, 2, 3]),
         "proofread": (True, True)},
    ]

    written = write_pair_configs(ranked, tmp_path / "out", template, prefix="23P")

    assert len(written) == 1
    cfg = yaml.safe_load(written[0].read_text())
    assert cfg["raw"]["cell_ids"] == [864691135725475243, 864691135976964931]
    assert cfg["raw"]["mip"] == 4  # template settings carried through
    assert cfg["name"] == "neuron_pair/23P_rank0"
