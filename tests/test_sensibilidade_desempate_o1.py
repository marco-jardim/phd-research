from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from local_data import DATA_ROOT, requires_files

from scripts.sensibilidade_desempate_o1 import (
    COLUMNS,
    EXPECTED,
    TARGETS,
    check_original,
    evaluate,
    original_o1_order,
    permuted_o1_order,
    run_permutations,
    summarize,
    tie_structure,
)

SCORES = np.array([3.0, 3.0, 3.0, 2.0, 2.0, 1.0, 0.5, 0.5])


def small_fixture():
    labels = np.array([False, True, False, True, False, False, True, False])
    fixed = {
        "O3": np.array([1, 3, 6, 0, 2, 4, 5, 7]),
        "O3_MACD": np.array([3, 1, 0, 6, 2, 4, 5, 7]),
    }
    return labels, fixed


def test_original_order_is_score_then_lexical_index():
    assert original_o1_order(SCORES).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_permutation_only_moves_items_within_tied_blocks():
    rng = np.random.default_rng(1)
    blocks = [{0, 1, 2}, {3, 4}, {5}, {6, 7}]
    for _ in range(50):
        order = permuted_o1_order(SCORES, rng)
        start = 0
        for block in blocks:
            assert set(order[start : start + len(block)].tolist()) == block
            start += len(block)


def test_permutation_is_deterministic_by_seed_and_varies_across_seeds():
    labels, fixed = small_fixture()
    kw = {"targets": (1, 2, 3), "budgets": (2, 4)}
    a = run_permutations(SCORES, fixed, labels, 7, 30, **kw)
    b = run_permutations(SCORES, fixed, labels, 7, 30, **kw)
    c = run_permutations(SCORES, fixed, labels, 8, 30, **kw)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c) or a["O1_revisoes_3"].nunique() == 1


def test_evaluate_and_summarize_on_small_fixture():
    labels, fixed = small_fixture()
    kw = {"targets": (1, 2, 3), "budgets": (2, 4)}
    original = evaluate(original_o1_order(SCORES), fixed, labels, **kw)
    # O1 original: 0,1,2,3,...; positivos nas posições 2, 4 e 7 (1-based).
    assert [original[f"O1_revisoes_{t}"] for t in (1, 2, 3)] == [2.0, 4.0, 7.0]
    assert original["O1_par2_k2"] == 1.0
    runs = run_permutations(SCORES, fixed, labels, 3, 40, **kw)
    table = summarize(runs, original)
    assert list(table.columns) == COLUMNS
    row = table.set_index("metrica").loc["dif_O3_O1_revisoes_1"]
    assert 0.0 <= row.proporcao_menor_que_O1 <= 1.0
    assert row.minimo <= row.p2_5 <= row.mediana <= row.p97_5 <= row.maximo
    red = table.set_index("metrica").loc["reducao_pct_O3_O1_1"]
    assert 0.0 <= red.proporcao_reducao_ge_25 <= 1.0
    # O3 é fixa: sem variação.
    fixed_row = table.set_index("metrica").loc["O3_revisoes_3"]
    assert fixed_row.minimo == fixed_row.maximo == fixed_row.original


def test_tie_structure():
    t = tie_structure(SCORES)
    assert t == {
        "escores_distintos": 4,
        "blocos_empatados": 3,
        "pares_em_blocos_empatados": 7,
        "maior_bloco": 3,
    }


@pytest.fixture(scope="module")
def real():
    from scripts.fusao_filas import load_queues
    from scripts.comparador_mesma_carga import numeric

    queues, labels, data, _ = load_queues(DATA_ROOT)
    below = data["below"]
    aligned = np.argsort(data["ids"][below])
    scores = numeric(data["raw"].SCORE).to_numpy()[below][aligned]
    return queues, labels, scores


@requires_files(
    DATA_ROOT / "data/COMPARADORSEMIDENT.csv",
    DATA_ROOT / "data/pcal_ml_oof.csv",
    DATA_ROOT / "data/pcal_ml_oof.json",
)
def test_local_reproduction_and_seed_determinism(real):
    queues, labels, scores = real
    fixed, original = check_original(scores, queues, labels)
    for name, expected in EXPECTED.items():
        got = tuple(int(original[f"{name}_revisoes_{t}"]) for t in TARGETS)
        assert got == expected
    a = run_permutations(scores, fixed, labels, 20261212, 3)
    b = run_permutations(scores, fixed, labels, 20261212, 3)
    pd.testing.assert_frame_equal(a, b)
    assert a["O3_revisoes_9"].eq(29).all()
