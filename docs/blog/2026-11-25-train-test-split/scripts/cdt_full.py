"""Build the `cdt_full` set used in the experiment: all DDT sentences placed in their CDT
documents, with each document cut into one fragment per DDT split.

This builds on version 2.9.0 of chcaa/dacy-data (the data of DaCy 1.0.0) and is not
part of the dataset. Run it from the dacy-data directory, checked out at v2.9.0 and
built with `make`.

DDT is a sentence-level conversion of the Copenhagen Dependency Treebank (CDT), which
shuffled the sentences across documents and splits. This script places each `dane`
sentence in its CDT document:

1. Sentences in DaCoref get the document given by DaCoref.
2. Other sentences are matched to the raw texts of CDT (letters and digits only). A
   sentence that occurs in exactly one text is placed in that document, otherwise a
   unique match of its first or last 30 characters is used.
3. Sentences that cannot be placed become single-sentence documents.

The sentences of a document are ordered by their position in the CDT text. To keep
the DDT splits, each document is split into one document per DDT split, so a document
can appear in several splits. Coreference clusters from `dacoref` are kept within each
of these documents, if they have at least two mentions.

Inputs ``dane/`` and ``dacoref/``. Outputs ``cdt_full/``, including
``cdt_full/source.json`` with the commit of CDT that was used.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))  # the scripts of dacy-data v2.9.0

from spacy.tokens import Doc  # noqa: E402
from utils import (  # noqa: E402
    ASSETS,
    ROOT,
    SPLITS,
    document_row,
    download,
    log,
    read_subset,
    write_subset,
)

REPOSITORY = "https://github.com/mbkromann/copenhagen-dependency-treebank"
API_URL = "https://api.github.com/repos/mbkromann/copenhagen-dependency-treebank"
RAW_URL = "https://raw.githubusercontent.com/mbkromann/copenhagen-dependency-treebank/{commit}/{path}"
TEXT_FILE = re.compile(r"da/(\d{4})-da\.txt")
# DDT has a few sentences with the prefixes dev2 and test2
SPLIT_PREFIXES = {"dev2": "dev", "test2": "test"}
AFFIX_LENGTH = 30


def github_json(url: str, accept: str = "application/vnd.github+json") -> str:
    request = urllib.request.Request(url, headers={"Accept": accept})
    with urllib.request.urlopen(request) as response:
        return response.read().decode()


def download_texts(ref: str) -> tuple[str, dict[str, str]]:
    """The commit of CDT and its raw Danish texts by document number."""
    commit = github_json(
        f"{API_URL}/commits/{ref}", accept="application/vnd.github.sha"
    ).strip()
    tree = json.loads(github_json(f"{API_URL}/git/trees/{commit}?recursive=1"))["tree"]
    texts = {}
    for item in tree:
        if match := TEXT_FILE.fullmatch(item["path"]):
            path = download(
                RAW_URL.format(commit=commit, path=item["path"]),
                ASSETS / "cdt" / commit / item["path"],
            )
            texts[match.group(1)] = path.read_text(encoding="utf-8", errors="replace")
    return commit, texts


def normalize(text: str) -> str:
    return re.sub(r"[^0-9a-zæøåéü]", "", text.lower())


def find(texts: dict[str, str], query: str) -> list[tuple[str, int]]:
    return [
        (number, text.find(query)) for number, text in texts.items() if query in text
    ]


def place(
    sentences: list[Doc], texts: dict[str, str], dacoref_doc: dict[str, str]
) -> dict[str, tuple[str, int]]:
    """Map each sent_id to a document number and position in its text."""
    texts = {number: normalize(text) for number, text in texts.items()}
    placement, counts = {}, defaultdict(int)
    for sent in sentences:
        query = normalize(sent.text)
        number = dacoref_doc.get(sent._.sent_id)
        matches = find(texts, query)
        if number is not None:
            position = dict(matches).get(number, -1)
            placement[sent._.sent_id] = (number, position)
            counts["dacoref"] += 1
            continue
        if len(matches) != 1:
            affix_matches = {
                m
                for affix in (query[:AFFIX_LENGTH], query[-AFFIX_LENGTH:])
                for m in find(texts, affix)
            }
            matches = (
                list(affix_matches) if len({n for n, _ in affix_matches}) == 1 else []
            )
            counts["affix" if matches else "unplaced"] += 1
        else:
            counts["text"] += 1
        if matches:
            placement[sent._.sent_id] = min(matches, key=lambda m: m[1])
    log.info("Placed sentences: %s", dict(counts))
    return placement


def coref_mentions(
    dacoref: dict[str, list[Doc]],
) -> dict[str, list[list[tuple[str, int, int]]]]:
    """The coreference clusters of each DaCoref document as (sent_id, start, end) in the sentence."""
    clusters = {}
    for docs in dacoref.values():
        for doc in docs:
            sent_starts = [sent.start for sent in doc.sents]
            assert len(sent_starts) == len(doc._.sent_ids)
            doc_clusters = []
            for key in sorted(k for k in doc.spans if k.startswith("coref_clusters_")):
                mentions = []
                for span in doc.spans[key]:
                    index = max(
                        i for i, start in enumerate(sent_starts) if start <= span.start
                    )
                    start = span.start - sent_starts[index]
                    mentions.append((doc._.sent_ids[index], start, start + len(span)))
                doc_clusters.append(mentions)
            clusters[doc._.doc_id] = doc_clusters
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--commit", default="master", help="Commit or branch of CDT (default: master)"
    )
    commit, texts = download_texts(parser.parse_args().commit)

    dacoref = read_subset("dacoref")
    dacoref_doc = {
        s: d._.doc_id for docs in dacoref.values() for d in docs for s in d._.sent_ids
    }
    number_to_doc_id = {
        doc_id.split("/")[1]: doc_id for doc_id in set(dacoref_doc.values())
    }
    domains = {d._.doc_id: d._.domain for docs in dacoref.values() for d in docs}
    clusters = coref_mentions(dacoref)

    sentences = [doc for docs in read_subset("dane").values() for doc in docs]
    placement = place(
        sentences, texts, {s: d.split("/")[1] for s, d in dacoref_doc.items()}
    )

    # group by (document, DDT split), ordered by the position in the text
    groups: dict[tuple[str, str], list[tuple[int, Doc]]] = defaultdict(list)
    for sent in sentences:
        prefix = sent._.sent_id.split("-")[0]
        split = SPLIT_PREFIXES.get(prefix, prefix)
        number, position = placement.get(sent._.sent_id, (None, 0))
        doc_id = number_to_doc_id.get(number, number) if number else None
        groups[(doc_id or sent._.sent_id, split)].append((position, sent))

    docs: dict[str, list[Doc]] = {split: [] for split in SPLITS}
    for (doc_id, split), items in groups.items():
        parts = [sent for _, sent in sorted(items, key=lambda item: item[0])]
        doc = Doc.from_docs(parts)
        sent_ids = [sent._.sent_id for sent in parts]
        doc._.sent_ids = sent_ids
        if doc_id not in sent_ids:  # placed in a document
            doc._.doc_id = doc_id
            doc._.domain = domains.get(doc_id)
        starts = dict(zip(sent_ids, [sent.start for sent in doc.sents], strict=True))
        for i, cluster in enumerate(clusters.get(doc_id, [])):
            spans = [
                doc[starts[s] + a : starts[s] + b] for s, a, b in cluster if s in starts
            ]
            if len(spans) >= 2:
                doc.spans[f"coref_clusters_{i}"] = spans
        docs[split].append(doc)

    write_subset("cdt_full", docs, document_row)
    source = {"repository": REPOSITORY, "commit": commit}
    (ROOT / "cdt_full" / "source.json").write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    main()
