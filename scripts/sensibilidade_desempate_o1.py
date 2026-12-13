"""Sensibilidade da O1 ao desempate dos blocos de escore empatado (T01).

Exploratório, post hoc, só CPU, sem LLM. A O1 original ordena por escore
decrescente e `pair_id` crescente. Aqui o desempate dentro de cada bloco de
escore empatado abaixo do corte é sorteado (permutações aleatórias independentes
do rótulo), e F3/F4 são recalculadas com a O1 permutada; O3 e O3 com MACD ficam
fixas. Saídas: só agregados (sem `pair_id`, sem linhas por par).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fusao_filas import (  # noqa: E402
    DEFINITIONS,
    load_queues,
    numeric,
    rrf,
    sha256,
    verify_baselines,
)

SEED = 20261212
N_PERMUTATIONS = 300
TARGETS = (9, 23, 36)
BUDGETS = (50, 96, 200, 400, 800)
MARGIN_PCT = 25.0
COMPARED = ("O3", "F3", "F4")
# Valores de referência do Estudo 4 (revisões para 9/23/36 PAR=2), desempate por hash.
EXPECTED = {
    "O1": (51, 501, 2521),
    "O3": (29, 125, 23443),
    "F3": (12, 64, 1777),
    "F4": (10, 112, 1387),
}
OUT_CSV = "sensibilidade_desempate_o1.csv"
OUT_META = "sensibilidade_desempate_o1_metadata.json"
COLUMNS = [
    "metrica",
    "original",
    "mediana",
    "p2_5",
    "p97_5",
    "minimo",
    "maximo",
    "proporcao_menor_que_O1",
    "proporcao_reducao_ge_25",
]


def tied_order(scores, priority):
    """Escore decrescente; `priority` crescente só decide dentro de empates."""
    return np.lexsort((priority, -np.asarray(scores, dtype=float)))


def original_o1_order(scores):
    """Desempate original: índice lexical do hash (os índices já estão nessa ordem)."""
    return tied_order(scores, np.arange(len(scores)))


def permuted_o1_order(scores, rng):
    return tied_order(scores, rng.permutation(len(scores)))


def effort(order, labels, targets):
    counts = labels[order].astype(int).cumsum()
    if counts[-1] < max(targets):
        raise ValueError("Meta não alcançável")
    return [int(np.searchsorted(counts, t) + 1) for t in targets], counts


def evaluate(o1_order, fixed, labels, targets=TARGETS, budgets=BUDGETS):
    """Métricas de uma permutação: O1, O3 e F3/F4 recalculadas com a O1 dada."""
    orders = {
        "O1": o1_order,
        "O3": fixed["O3"],
        "F3": rrf([fixed["O3"], o1_order, fixed["O3_MACD"]]),
        "F4": rrf([fixed["O3"], o1_order]),
    }
    result, curves = {}, {}
    for name, order in orders.items():
        values, counts = effort(order, labels, targets)
        curves[name] = counts
        for t, v in zip(targets, values, strict=True):
            result[f"{name}_revisoes_{t}"] = float(v)
        for k in budgets:
            result[f"{name}_par2_k{k}"] = float(counts[k - 1])
    for name in COMPARED:
        for t in targets:
            o1, x = result[f"O1_revisoes_{t}"], result[f"{name}_revisoes_{t}"]
            result[f"dif_{name}_O1_revisoes_{t}"] = x - o1
            result[f"reducao_pct_{name}_O1_{t}"] = 100.0 * (o1 - x) / o1
    return result


def run_permutations(scores, fixed, labels, seed, n_perm, targets=TARGETS, budgets=BUDGETS):
    rng = np.random.default_rng(seed)
    runs = [
        evaluate(permuted_o1_order(scores, rng), fixed, labels, targets, budgets)
        for _ in range(n_perm)
    ]
    return pd.DataFrame(runs)


def summarize(runs, original):
    rows = []
    for metric in runs.columns:
        v = runs[metric].to_numpy(dtype=float)
        lo, med, hi = np.quantile(v, [0.025, 0.5, 0.975], method="linear")
        row = {
            "metrica": metric,
            "original": float(original[metric]),
            "mediana": float(med),
            "p2_5": float(lo),
            "p97_5": float(hi),
            "minimo": float(v.min()),
            "maximo": float(v.max()),
            "proporcao_menor_que_O1": (
                float((v < 0).mean()) if metric.startswith("dif_") else np.nan
            ),
            "proporcao_reducao_ge_25": (
                float((v >= MARGIN_PCT).mean())
                if metric.startswith("reducao_pct_")
                else np.nan
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def check_original(scores, queues, labels):
    """Reproduz a O1 do Estudo 4 e as quatro filas de referência; senão, para."""
    if not np.array_equal(original_o1_order(scores), queues["O1"]):
        raise ValueError("O1 por (escore, hash) não coincide com a fila do Estudo 4")
    verify_baselines({n: labels[q].astype(int).cumsum() for n, q in queues.items()})
    fixed = {"O3": queues["O3"], "O3_MACD": queues["O3_MACD"]}
    original = evaluate(queues["O1"], fixed, labels)
    for name, expected in EXPECTED.items():
        got = tuple(int(original[f"{name}_revisoes_{t}"]) for t in TARGETS)
        if got != expected:
            raise ValueError(f"{name}: {got} difere do esperado {expected}")
    return fixed, original


def tie_structure(scores):
    _, counts = np.unique(scores, return_counts=True)
    return {
        "escores_distintos": int(len(counts)),
        "blocos_empatados": int((counts > 1).sum()),
        "pares_em_blocos_empatados": int(counts[counts > 1].sum()),
        "maior_bloco": int(counts.max()),
    }


def generate(data_root=ROOT, out=ROOT / "data", seed=SEED, n_perm=N_PERMUTATIONS):
    data_root, out = Path(data_root), Path(out)
    queues, labels, data, _ = load_queues(data_root)
    below = data["below"]
    aligned = np.argsort(data["ids"][below])  # ordem lexical do hash, como as filas
    scores = numeric(data["raw"].SCORE).to_numpy()[below][aligned]
    fixed, original = check_original(scores, queues, labels)
    runs = run_permutations(scores, fixed, labels, seed, n_perm)
    table = summarize(runs, original)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / OUT_CSV, index=False, lineterminator="\n")
    metadata = {
        "analysis": "exploratory_post_hoc",
        "registered": False,
        "cpu_only": True,
        "llm_calls": 0,
        "item": "T01 auditoria do deck de defesa 2026-12-12",
        "seed": seed,
        "rng": "numpy.default_rng PCG64",
        "permutations": n_perm,
        "rule": (
            "prioridade aleatória independente do rótulo só dentro de blocos de "
            "escore empatado da O1; F3/F4 recalculadas com a O1 permutada (RRF 60, "
            "desempate do RRF inalterado); O3 e O3 com MACD fixas"
        ),
        "targets": list(TARGETS),
        "budgets": list(BUDGETS),
        "margin_pct": MARGIN_PCT,
        "quantiles": "P2,5/P97,5 lineares (sensibilidade, não IC)",
        "definitions": {n: DEFINITIONS[n] for n in ("F3", "F4")},
        "below_cutoff": int(len(labels)),
        "PAR2": int(labels.sum()),
        "tie_structure": tie_structure(scores),
        "reproduction": {
            "expected_reviews_9_23_36": {k: list(v) for k, v in EXPECTED.items()},
            "passed": True,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "input_sha256": {
            n: sha256(data_root / n)
            for n in (
                "data/COMPARADORSEMIDENT.csv",
                "data/pcal_ml_oof.csv",
                "data/pcal_ml_oof.json",
            )
        },
        "code_sha256": {
            n: sha256(ROOT / n)
            for n in (
                "scripts/sensibilidade_desempate_o1.py",
                "scripts/fusao_filas.py",
            )
        },
        "output_sha256": {OUT_CSV: sha256(out / OUT_CSV)},
        "outputs_contain": "somente agregados; sem pair_id nem linhas por par",
    }
    (out / OUT_META).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return table, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    args = parser.parse_args()
    result, meta = generate(args.data_root, args.out, args.seed, args.permutations)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(result.to_string(index=False))
    print(json.dumps(meta["tie_structure"]))
