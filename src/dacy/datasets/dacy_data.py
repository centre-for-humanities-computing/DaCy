"""Load the data DaCy is trained on, from the Hugging Face dataset chcaa/dacy-data."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from spacy.tokens import Doc
from spacy.training.corpus import Corpus

from ..download import DEFAULT_CACHE_DIR

REPOSITORY = "chcaa/dacy-data"
SUBSETS = ("default", "ddt", "dane", "dacoref", "daned")
SPLITS = ("train", "dev", "test")

# metadata stored on the documents of the dataset ("domain" in versions before 2.12.0)
for _extension in ("sent_id", "sent_ids", "doc_id", "domain", "metadata"):
    if not Doc.has_extension(_extension):
        Doc.set_extension(_extension, default=None)


def download_dacy_data(
    subset: str = "default",
    split: str = "train",
    revision: str = "main",
    cache_dir: str | PathLike | None = None,
    force_download: bool = False,
) -> Path:
    """Download one split of a subset of chcaa/dacy-data as a spaCy DocBin.

    Args:
        subset: The subset of the dataset, one of "default", "ddt", "dane",
            "dacoref" and "daned".
        split: The split, one of "train", "dev" and "test".
        revision: The version of the dataset: a tag such as "v2.10.0", a branch or
            a commit. Defaults to "main", the latest version.
        cache_dir: Where to store the data. Defaults to the "datasets" folder in
            DaCy's cache directory.
        force_download: Download the file even if it is already in the cache.

    Returns:
        The path to the downloaded ``.spacy`` file.
    """
    from huggingface_hub import hf_hub_download

    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}, expected one of {SUBSETS}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
    if cache_dir is None:
        cache_dir = Path(DEFAULT_CACHE_DIR) / "datasets"
    path = hf_hub_download(
        repo_id=REPOSITORY,
        repo_type="dataset",
        filename=f"{subset}/{split}.spacy",
        revision=revision,
        cache_dir=str(cache_dir),
        force_download=force_download,
    )
    return Path(path)


def load_dacy_data(
    subset: str = "default",
    splits: str | list[str] = ["train", "dev", "test"],  # noqa: B006
    revision: str = "main",
    cache_dir: str | PathLike | None = None,
) -> Corpus | list[Corpus]:
    """Load a subset of the data DaCy is trained on as spaCy corpora.

    The data is the Hugging Face dataset `chcaa/dacy-data
    <https://huggingface.co/datasets/chcaa/dacy-data>`_, which combines the Danish
    Dependency Treebank (DDT) with named entities (DaNE), coreference (DaCoref) and
    entity linking (DaNED). From version 2.10.0, all subsets are whole documents
    with a document-level split, which differs from the standard DDT and DaNE
    splits. From version 2.12.0, the split follows the recommendations of
    Universal Dependencies, and each document has its metadata in
    ``doc._.metadata``: its PAROLE medium, genre and topic, and its DaCoref domain.
    Version 2.9.0 has the standard splits (one sentence per document in the "ddt"
    and "dane" subsets).

    Args:
        subset: The subset of the dataset:

            - "default": syntax, named entities and coreference (where available).
              The data DaCy is trained on.
            - "ddt": syntax.
            - "dane": syntax and named entities.
            - "dacoref": the documents with coreference.
            - "daned": the documents with entity linking (Wikidata QIDs).
        splits: The split or splits to load: "train", "dev", "test" or "all" (all
            three in one corpus). Defaults to ["train", "dev", "test"].
        revision: The version of the dataset: a tag such as "v2.10.0", a branch or
            a commit. Defaults to "main", the latest version. Pass a tag to make
            your results reproducible.
        cache_dir: Where to store the data. Defaults to the "datasets" folder in
            DaCy's cache directory.

    Returns:
        A spaCy corpus, or a list of corpora if several splits are given.

    Example:
        >>> from dacy.datasets import load_dacy_data
        >>> train, dev, test = load_dacy_data("default")
        >>> test = load_dacy_data("dane", splits="test", revision="v2.10.0")
    """
    if isinstance(splits, str):
        splits = [splits]
    corpora = []
    for split in splits:
        if split == "all":
            paths = [download_dacy_data(subset, s, revision, cache_dir) for s in SPLITS]
            # a corpus reads all .spacy files in a folder; the splits are stored together
            assert len({p.parent for p in paths}) == 1
            corpora.append(Corpus(paths[0].parent))
        else:
            corpora.append(
                Corpus(download_dacy_data(subset, split, revision, cache_dir))
            )
    if len(corpora) == 1:
        return corpora[0]
    return corpora
