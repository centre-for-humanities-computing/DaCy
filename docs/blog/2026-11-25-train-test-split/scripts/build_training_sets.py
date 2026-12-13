"""Build the training sets and evaluation sets for the train/test split experiment.

Training sets:
  A    default/train (v2.9.0, the data of DaCy 1.0.0)
  B    cdt_full/train (from cdt_full.py): documents cut into fragments by DDT split
  C    dane/train: DDT train sentences, one per document
  D    whole documents; only DDT train sentences are labelled
  D-H  as D, but the held-out sentences (H) are removed from the text
  E    whole documents, except the held-out documents, fully labelled
  E_sm E, subsampled (whole documents) to the number of tokens in B

Evaluation:
  H: DDT test sentences in the held-out documents, excluding the DDT test
     sentences in default/train (leaked into A). No training set contains their labels;
     only D has seen their text.
  eval_ddt_test_documents: every CDT document with a DDT test sentence, in full, for
     scoring the full DDT test set in document context (evaluate_test.py)

Usage: python build_training_sets.py <dacy-data dir> <output dir>
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(DATA / "scripts"))

from cdt_full import download_texts, place  # noqa: E402
from spacy.tokens import Doc, DocBin  # noqa: E402
from utils import nlp, read_docbin, read_subset  # noqa: E402

CDT_COMMIT = "f72eb56a05f0105f4f20e242bde2131685240653"
PREF = {"dev2": "dev", "test2": "test"}
H_TARGET = 300  # minimum number of held-out sentences


def ddt_split(sent_id: str) -> str:
    prefix = sent_id.split("-")[0]
    return PREF.get(prefix, prefix)


def merge(sents: list[Doc], labelled: set[str]) -> Doc:
    """One document of the sentences, with labels only on the labelled sentences."""
    words, spaces, tags, pos, morphs, lemmas, heads, deps, ents = ([] for _ in range(9))
    offset = 0
    for sent in sents:
        keep = sent._.sent_id in labelled
        iob = {
            t.i: ("O" if t.ent_iob_ == "O" else f"{t.ent_iob_}-{t.ent_type_}")
            for t in sent
        }
        for t in sent:
            words.append(t.text)
            spaces.append(bool(t.whitespace_))
            tags.append(t.tag_ if keep else "")
            pos.append(t.pos_ if keep else "")
            morphs.append(str(t.morph) if keep else None)
            lemmas.append(t.lemma_ if keep else "")
            heads.append(t.head.i + offset if keep else None)
            deps.append(t.dep_ if keep else None)
            ents.append(iob[t.i] if keep else None)
        # the last sentence must end with whitespace for the next one
        if words and not spaces[-1]:
            spaces[-1] = True
        offset += len(sent)
    doc = Doc(
        nlp.vocab,
        words=words,
        spaces=spaces,
        tags=tags,
        pos=pos,
        lemmas=lemmas,
        heads=heads,
        deps=deps,
        ents=ents,
    )
    # Leave the morphology of unlabelled tokens unset: an empty morphology ("") is
    # read back as "_" and would be learned as a label with no POS and no features.
    for token, morph in zip(doc, morphs, strict=True):
        if morph is not None:
            token.set_morph(morph)
    doc._.sent_ids = [s._.sent_id for s in sents]
    return doc


def save(docs: list[Doc], name: str) -> int:
    db = DocBin(store_user_data=True)
    for d in docs:
        db.add(d)
    db.to_disk(OUT / f"{name}.spacy")
    return sum(len(d) for d in docs)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dane = {d._.sent_id: d for docs in read_subset("dane").values() for d in docs}
    _, texts = download_texts(CDT_COMMIT)
    dacoref = read_subset("dacoref")
    dacoref_doc = {
        s: d._.doc_id.split("/")[1]
        for ds in dacoref.values()
        for d in ds
        for s in d._.sent_ids
    }
    placement = place(list(dane.values()), texts, dacoref_doc)

    # whole documents, sentences in text order; unplaced sentences are their own document
    documents = defaultdict(list)
    for sid in dane:
        number, position = placement.get(sid, (sid, 0))
        documents[number].append((position, sid))
    documents = {k: [sid for _, sid in sorted(v)] for k, v in documents.items()}

    a_train = {
        s for d in read_docbin(DATA / "default" / "train.spacy") for s in d._.sent_ids
    }
    a_leak = {s for s in a_train if ddt_split(s) == "test"}

    # held-out documents: highest share of usable test sentences first
    def usable(sids):
        return [s for s in sids if ddt_split(s) == "test" and s not in a_leak]

    candidates = sorted(
        (k for k, v in documents.items() if usable(v)),
        key=lambda k: (-len(usable(documents[k])) / len(documents[k]), k),
    )
    held_docs, H = [], set()
    for k in candidates:
        if len(H) >= H_TARGET:
            break
        held_docs.append(k)
        H |= set(usable(documents[k]))

    ddt_train = {s for s in dane if ddt_split(s) == "train"}
    all_ids = set(dane)
    tokens = {}
    tokens["B"] = sum(len(d) for d in read_docbin(DATA / "cdt_full" / "train.spacy"))

    # D: all documents, labels only on DDT train sentences
    D = [merge([dane[s] for s in sids], ddt_train) for sids in documents.values()]
    # D-H: as D, without the held-out sentences
    DH = [
        merge([dane[s] for s in sids if s not in H], ddt_train)
        for sids in documents.values()
    ]
    DH = [d for d in DH if len(d)]
    # E: whole documents except the held-out documents, fully labelled
    e_keys = [k for k in documents if k not in set(held_docs)]
    E = [merge([dane[s] for s in documents[k]], all_ids) for k in e_keys]
    # E_sm: E subsampled to the number of tokens in B
    rng = random.Random(0)
    order = list(range(len(E)))
    rng.shuffle(order)
    E_sm, n = [], 0
    for i in order:
        if n >= tokens["B"]:
            break
        E_sm.append(E[i])
        n += len(E[i])

    for name, docs in [("D", D), ("D-H", DH), ("E", E), ("E_sm", E_sm)]:
        tokens[name] = save(docs, f"train_{name}")

    # evaluation: H sentences on their own, and the held-out documents with gold labels
    save([dane[s] for s in sorted(H)], "eval_H_sentences")
    save(
        [merge([dane[s] for s in documents[k]], all_ids) for k in held_docs],
        "eval_H_documents",
    )
    # the held-out document of each H sentence, for the bootstrap over documents
    doc_of = {s: i for i, k in enumerate(held_docs) for s in documents[k] if s in H}
    (OUT / "H_documents.json").write_text(json.dumps(doc_of, indent=2))
    # the full DDT test set in its full documents (the comparison with spaCy): every document
    # with a DDT test sentence, fully labelled; only the test sentences are scored
    test_docs = [
        k for k, v in documents.items() if any(ddt_split(s) == "test" for s in v)
    ]
    save(
        [merge([dane[s] for s in documents[k]], all_ids) for k in test_docs],
        "eval_ddt_test_documents",
    )

    labelled = {"D": len(ddt_train), "D-H": len(ddt_train)}
    info = {
        "held_out_documents": len(held_docs),
        "H_sentences": len(H),
        "H_tokens": sum(len(dane[s]) for s in H),
        "documents": len(documents),
        "train_tokens": tokens,
        "train_docs": {"D": len(D), "D-H": len(DH), "E": len(E), "E_sm": len(E_sm)},
        "labelled_sentences": labelled,
        "H": sorted(H),
    }
    (OUT / "info.json").write_text(json.dumps(info, indent=2))
    print({k: v for k, v in info.items() if k != "H"})


if __name__ == "__main__":
    main()
