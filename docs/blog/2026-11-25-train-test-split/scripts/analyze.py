"""Summarise scores.json for the post: scores on the held-out sentences, processed in their
full documents, as the mean over seeds with 95% confidence intervals.

The confidence intervals come from a cluster bootstrap over the held-out documents:
sentences from the same document are not independent, so whole documents are resampled.

Usage: python analyze.py <experiment dir>
"""

import json
import sys
from pathlib import Path

import numpy as np

X = Path(sys.argv[1])
scores = json.loads((X / "scores.json").read_text())
doc_of = json.loads((X / "data" / "H_documents.json").read_text())
SEEDS = [0, 1, 2]
N_BOOT = 5000
MODE = "context"
# training sets as labelled in the scripts -> as named in the post
TRAINING_SETS = {
    "B": "A: fragments",
    "C": "B: single sentences",
    "D": "C: whole, test unlabelled",
    "D-H": "C−H: as C, without the test sentences",
    "E": "D: whole, fully labelled",
    "E_sm": "D_sm: as D, same size as A",
}
SHORT = {"B": "A", "C": "B", "D": "C", "D-H": "C−H", "E": "D", "E_sm": "D_sm"}
METRICS = {
    "POS": lambda t: t["pos"] / t["tok"],
    "Morph": lambda t: t["morph"] / t["tok"],
    "Lemma": lambda t: t["lemma"] / t["tok"],
    "LAS": lambda t: t["las"] / t["dep"],
    "NER F": lambda t: 2 * t["ent_tp"] / (2 * t["ent_tp"] + t["ent_fp"] + t["ent_fn"]),
    "Sentence F": lambda t: 2
    * t["sent_tp"]
    / (2 * t["sent_tp"] + t["sent_fp"] + t["sent_fn"]),
}


def per_document(name: str) -> tuple[np.ndarray, list[str]]:
    """Counts summed per held-out document: array (seeds, documents, keys)."""
    runs = [scores[f"{name}-{s}"][MODE] for s in SEEDS]
    keys = sorted(next(iter(runs[0].values())))
    n_docs = max(doc_of.values()) + 1
    arr = np.zeros((len(SEEDS), n_docs, len(keys)))
    for i, run in enumerate(runs):
        for sent_id, counts in run.items():
            arr[i, doc_of[sent_id]] += [counts[k] for k in keys]
    return arr, keys


def samples(name: str, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Each metric for each bootstrap sample (rows of idx), averaged over seeds."""
    arr, keys = per_document(name)
    sums = arr[:, idx, :].sum(axis=2)  # (seeds, samples, keys)
    totals = {k: sums[:, :, j] for j, k in enumerate(keys)}
    return {m: f(totals).mean(axis=0) for m, f in METRICS.items()}


def fmt_ci(v: np.ndarray, signed: bool = False) -> str:
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    if signed:
        star = "*" if lo > 0 or hi < 0 else ""
        return f"{v[0]:+.1f} ({lo:+.1f}, {hi:+.1f}){star}"
    return f"{v[0]:.1f} ({lo:.1f}–{hi:.1f})"


def main() -> None:
    rng = np.random.default_rng(0)
    n_docs = max(doc_of.values()) + 1
    idx = np.vstack([np.arange(n_docs), rng.integers(0, n_docs, size=(N_BOOT, n_docs))])
    s = {
        name: {m: 100 * v for m, v in samples(name, idx).items()}
        for name in TRAINING_SETS
    }
    names = list(METRICS)
    lines = [
        "| Training data | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for name, label in TRAINING_SETS.items():
        lines.append(
            f"| {label} | " + " | ".join(fmt_ci(s[name][m]) for m in names) + " |"
        )
    lines += [
        "",
        "Difference to fragments (A). * marks differences whose 95% confidence interval excludes 0.",
        "",
    ]
    lines += [
        "| Difference | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for name in TRAINING_SETS:
        if name != "B":
            lines.append(
                f"| {SHORT[name]} − A | "
                + " | ".join(fmt_ci(s[name][m] - s["B"][m], True) for m in names)
                + " |"
            )
    lines.append(
        "| C − C−H (seeing the test text) | "
        + " | ".join(fmt_ci(s["D"][m] - s["D-H"][m], True) for m in names)
        + " |"
    )
    lines += ["", "Standard deviation over the 3 seeds:", ""]
    for name in TRAINING_SETS:
        arr, keys = per_document(name)
        per_seed = {
            m: [
                100 * METRICS[m]({k: arr[i, :, j].sum() for j, k in enumerate(keys)})
                for i in range(len(SEEDS))
            ]
            for m in names
        }
        lines.append(
            f"- {SHORT[name]}: "
            + ", ".join(f"{m} {np.std(v):.2f}" for m, v in per_seed.items())
        )
    text = "\n".join(lines)
    (X / "results.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
