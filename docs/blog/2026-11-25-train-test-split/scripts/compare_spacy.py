"""Compare DaCy medium models trained on each training set with spaCy's da_core_news_trf,
on the held-out sentences and on the full DDT test set.

Scores are the mean over seeds, with 95% confidence intervals from a bootstrap over
documents; the differences to spaCy are paired (the same documents are resampled for both).

Usage: python compare_spacy.py <experiment dir>
  expects scores.json and scores_models.json (from evaluate.py), scores_ddt_test.json
  (from evaluate_test.py on data/eval_ddt_test_documents.spacy: the DDT test sentences
  in their full documents) and data/H_documents.json
"""

import json
import sys
from pathlib import Path

import numpy as np

X = Path(sys.argv[1])
SPACY = "da_core_news_trf"
SEEDS = [0, 1, 2]
N_BOOT = 5000
NAMES = {
    "B": "A: fragments",
    "C": "B: single sentences",
    "D": "C: whole, test unlabelled",
    "D-H": "C−H: as C, without the test sentences",
    "E": "D: whole, fully labelled",
    "E_sm": "D_sm: as D, same size as A",
}
METRICS = {
    "POS": lambda t: t["pos"] / t["tok"],
    "Lemma": lambda t: t["lemma"] / t["tok"],
    "LAS": lambda t: t["las"] / t["dep"],
    "NER F": lambda t: 2 * t["ent_tp"] / (2 * t["ent_tp"] + t["ent_fp"] + t["ent_fn"]),
    "Sentence F": lambda t: 2
    * t["sent_tp"]
    / (2 * t["sent_tp"] + t["sent_fp"] + t["sent_fn"]),
}


def per_document(
    sentences: dict, doc_of: dict, n_docs: int
) -> tuple[np.ndarray, list[str]]:
    keys = [k for k in next(iter(sentences.values())) if k != "doc"]
    arr = np.zeros((n_docs, len(keys)))
    for sent_id, counts in sentences.items():
        arr[doc_of[sent_id]] += [counts[k] for k in keys]
    return arr, keys


def samples(runs: list[dict], doc_of: dict, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Each metric for each bootstrap sample, averaged over the runs (seeds)."""
    n_docs = max(doc_of.values()) + 1
    out = {m: [] for m in METRICS}
    for sentences in runs:
        arr, keys = per_document(sentences, doc_of, n_docs)
        sums = arr[idx].sum(axis=1)
        totals = {k: sums[:, j] for j, k in enumerate(keys)}
        for m, f in METRICS.items():
            out[m].append(100 * f(totals))
    return {m: np.mean(v, axis=0) for m, v in out.items()}


def fmt(v: np.ndarray, signed: bool = False) -> str:
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    if signed:
        return f"{v[0]:+.1f} ({lo:+.1f} to {hi:+.1f})".replace("-", "−")
    return f"{v[0]:.1f} ({lo:.1f}–{hi:.1f})"


def compare(
    title: str, spacy_scores: dict, models: dict[str, list[dict]], doc_of: dict
) -> list[str]:
    n_docs = max(doc_of.values()) + 1
    idx = np.vstack(
        [
            np.arange(n_docs),
            np.random.default_rng(0).integers(0, n_docs, size=(N_BOOT, n_docs)),
        ]
    )
    base = samples([spacy_scores], doc_of, idx)
    lines = [
        f"### {title}",
        "",
        "| | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    lines.append(
        "| spaCy `da_core_news_trf` | "
        + " | ".join(fmt(base[m]) for m in METRICS)
        + " |"
    )
    diffs = []
    for name, runs in models.items():
        s = samples(runs, doc_of, idx)
        lines.append(
            f"| DaCy medium, {name} | " + " | ".join(fmt(s[m]) for m in METRICS) + " |"
        )
        diffs.append(
            f"| {name.split(':')[0]} − spaCy | "
            + " | ".join(fmt(s[m] - base[m], True) for m in METRICS)
            + " |"
        )
    lines += [
        "",
        "| Difference to spaCy | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
        *diffs,
        "",
    ]
    return lines


def main() -> None:
    held = json.loads((X / "scores.json").read_text())
    held_models = json.loads((X / "scores_models.json").read_text())
    held_doc = json.loads((X / "data" / "H_documents.json").read_text())
    test = json.loads((X / "scores_ddt_test.json").read_text())  # full-document context
    test_doc = {sent_id: c["doc"] for sent_id, c in test[SPACY].items()}

    lines = compare(
        "Full DDT test set in full documents (565 sentences, 221 documents)",
        test[SPACY],
        {
            NAMES[a]: [test[f"runs/{a}-{s}/model-last"] for s in SEEDS]
            for a in ["B", "C", "D"]
        },
        test_doc,
    )
    lines += compare(
        "Held-out sentences (300 sentences, 35 documents)",
        held_models[SPACY]["context"],
        {NAMES[a]: [held[f"{a}-{s}"]["context"] for s in SEEDS] for a in NAMES},
        held_doc,
    )
    text = "\n".join(lines)
    (X / "spacy_comparison.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
