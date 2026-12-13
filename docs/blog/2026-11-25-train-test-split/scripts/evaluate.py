"""Score every trained model on the held-out sentences (H), per sentence.

Two settings:
  sentence: each H sentence on its own
  context:  the full held-out documents are processed, and only the H sentences are scored

For each sentence, the counts needed for micro-averaged metrics are saved, so the
analysis can bootstrap over sentences.

Usage:
    python evaluate.py <experiment dir>                  # every runs/*/model-last
    python evaluate.py <experiment dir> <model> [...]    # installed pipelines or paths,
                                                         # saved to scores_models.json
"""

import json
import sys
from pathlib import Path

import spacy
from spacy.tokens import Doc, DocBin

Doc.set_extension("sent_id", default=None)
Doc.set_extension("sent_ids", default=None)
Doc.set_extension("doc_id", default=None)
Doc.set_extension("domain", default=None)


def load(path, vocab):
    return list(DocBin().from_disk(path).get_docs(vocab))


def score_range(gold, pred, start, end, with_sents):
    s = {"tok": 0, "pos": 0, "morph": 0, "lemma": 0, "dep": 0, "uas": 0, "las": 0}
    for i in range(start, end):
        g, p = gold[i], pred[i]
        s["tok"] += 1
        s["pos"] += g.pos_ == p.pos_
        s["morph"] += str(g.morph) == str(p.morph)
        s["lemma"] += g.lemma_ == p.lemma_
        if g.dep_.lower() not in ("punct", "p"):
            s["dep"] += 1
            s["uas"] += g.head.i == p.head.i
            s["las"] += g.head.i == p.head.i and g.dep_.lower() == p.dep_.lower()
    g_ents = {(e.start, e.end, e.label_) for e in gold.ents if start <= e.start < end}
    p_ents = {(e.start, e.end, e.label_) for e in pred.ents if start <= e.start < end}
    s["ent_tp"], s["ent_fp"], s["ent_fn"] = (
        len(g_ents & p_ents),
        len(p_ents - g_ents),
        len(g_ents - p_ents),
    )
    if with_sents:
        p_starts = {i for i in range(start, end) if pred[i].is_sent_start}
        s["sent_tp"] = int(start in p_starts)
        s["sent_fp"] = len(p_starts - {start})
        s["sent_fn"] = int(start not in p_starts)
    return s


def run(nlp, gold_docs):
    inputs = [
        Doc(
            nlp.vocab,
            words=[t.text for t in d],
            spaces=[bool(t.whitespace_) for t in d],
        )
        for d in gold_docs
    ]
    return list(nlp.pipe(inputs))


def main() -> None:
    X = Path(sys.argv[1])
    H = set(json.loads((X / "data" / "info.json").read_text())["H"])
    if spacy.prefer_gpu():
        print("using GPU", flush=True)
    names = sys.argv[2:]
    models = [(n, n) for n in names] or [
        (m.parent.name, m) for m in sorted((X / "runs").glob("*/model-last"))
    ]
    results = {}
    for name, model in models:
        nlp = spacy.load(model)
        out = {"sentence": {}, "context": {}}

        sentences = load(X / "data" / "eval_H_sentences.spacy", nlp.vocab)
        for gold, pred in zip(sentences, run(nlp, sentences), strict=True):
            out["sentence"][gold._.sent_id] = score_range(
                gold, pred, 0, len(gold), with_sents=False
            )

        documents = load(X / "data" / "eval_H_documents.spacy", nlp.vocab)
        for gold, pred in zip(documents, run(nlp, documents), strict=True):
            sents = list(gold.sents)
            assert len(sents) == len(gold._.sent_ids)
            for sent, sent_id in zip(sents, gold._.sent_ids, strict=True):
                if sent_id in H:
                    out["context"][sent_id] = score_range(
                        gold, pred, sent.start, sent.end, with_sents=True
                    )
        assert len(out["sentence"]) == len(out["context"]) == len(H), name
        results[name] = out
        print("scored", name, flush=True)
    (X / ("scores_models.json" if names else "scores.json")).write_text(
        json.dumps(results)
    )


if __name__ == "__main__":
    main()
