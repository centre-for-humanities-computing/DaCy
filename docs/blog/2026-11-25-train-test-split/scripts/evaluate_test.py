"""Score models on the DDT test sentences of a set of gold documents, e.g. the full DDT
test set in its full CDT documents (eval_ddt_test_documents.spacy from build_training_sets.py),
or in its test fragments (cdt_full/test.spacy).

The documents are processed as running text, and only the DDT test sentences are scored; the
other sentences are context. The counts are saved per sentence with the index of its document,
for a bootstrap over documents.

Usage: python evaluate_test.py <gold .spacy> <output .json> <model> [<model> ...]
  (models are installed pipelines or paths; an existing output file is extended)
"""

import json
import sys
from pathlib import Path

import spacy
from evaluate import run, score_range
from spacy.tokens import DocBin


def main() -> None:
    gold_path, out_path, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    if spacy.prefer_gpu():
        print("using GPU", flush=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for model in models:
        nlp = spacy.load(model)
        golds = list(DocBin().from_disk(gold_path).get_docs(nlp.vocab))
        sentences = {}
        for doc_index, (gold, pred) in enumerate(
            zip(golds, run(nlp, golds), strict=True)
        ):
            sents = list(gold.sents)
            assert len(sents) == len(gold._.sent_ids)
            for sent, sent_id in zip(sents, gold._.sent_ids, strict=True):
                if sent_id.split("-")[0] not in ("test", "test2"):
                    continue
                counts = score_range(gold, pred, sent.start, sent.end, with_sents=True)
                sentences[sent_id] = {"doc": doc_index, **counts}
        results[model] = sentences
        out_path.write_text(json.dumps(results))
        print(
            "scored",
            model,
            len(sentences),
            "sentences in",
            len(golds),
            "documents",
            flush=True,
        )


if __name__ == "__main__":
    main()
