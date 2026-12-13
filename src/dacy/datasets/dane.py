"""The DaNE dataset as a spaCy corpus (deprecated, see load_dacy_data)."""

from __future__ import annotations

import warnings
from os import PathLike
from pathlib import Path

from spacy.lang.da import Danish
from spacy.tokens import Doc, DocBin
from spacy.training.corpus import Corpus

from ..download import DEFAULT_CACHE_DIR
from .dacy_data import SPLITS, download_dacy_data

# version 2.9.0 of chcaa/dacy-data has the standard DaNE splits, one sentence per document
DANE_REVISION = "v2.9.0"


def dane(  # noqa
    save_path: PathLike | None = None,
    splits: list[str] = ["train", "dev", "test"],  # noqa
    redownload: bool = False,
    n_sents: int = 1,
    open_unverified_connection: bool = False,
    **kwargs,  # noqa
) -> list[Corpus] | Corpus:
    """Reads the DaNE dataset as a spacy Corpus.

    .. deprecated::
        Use :func:`dacy.datasets.load_dacy_data` instead, e.g.
        ``load_dacy_data("dane", revision="v2.9.0")`` for the standard DaNE splits.

    The data is the "dane" subset of version 2.9.0 of `chcaa/dacy-data
    <https://huggingface.co/datasets/chcaa/dacy-data>`_: the sentences, splits and
    named entities of DaNE, with the syntax of the Universal Dependencies release
    of DDT (the original DaNE files use an older conversion of DDT).

    Args:
        save_path (str, optional): Where to store the dataset. Defaults to None
            corresponding to dacy.where_is_my_dacy() in the datasets subfolder.
        splits (list[str], optional): Which splits of the dataset should be returned.
            Possible options include "train", "dev", "test", "all". Defaults to
            ["train", "dev", "test"].
        redownload (bool, optional): Should the dataset be redownloaded. Defaults to
            False.
        n_sents (int, optional): Number of sentences per document. Defaults to 1.
        open_unverified_connection (bool, optional): Should you download from an
            unverified connection. Defaults to False.

    Returns:
        Union[list[Corpus], Corpus]: Returns a SpaCy corpus or a list thereof.

    Example:
        >>> from dacy.datasets import dane
        >>> train, dev, test = dane(splits=["train", "dev", "test"])
    """
    warnings.warn(
        "dacy.datasets.dane() is deprecated and will be removed in a future version. Use "
        "dacy.datasets.load_dacy_data('dane', revision='v2.9.0') for the standard DaNE "
        "splits, or load_dacy_data('dane') for the latest version (whole documents).",
        DeprecationWarning,
        stacklevel=2,
    )
    if open_unverified_connection:
        import ssl

        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore

    cache_dir = (
        Path(save_path)
        if save_path is not None
        else Path(DEFAULT_CACHE_DIR) / "datasets"
    )
    paths = {}
    for split in SPLITS:
        path = download_dacy_data(
            "dane", split, DANE_REVISION, cache_dir, force_download=redownload
        )
        paths[split] = (
            path
            if n_sents == 1
            else _group_sentences(path, n_sents, cache_dir / "dane")
        )

    if isinstance(splits, str):
        splits = [splits]
    corpora = []
    for split in splits:
        if split == "all":
            folder = paths["train"].parent
            assert all(p.parent == folder for p in paths.values())
            corpora.append(Corpus(folder))
        else:
            corpora.append(Corpus(paths[split]))
    if len(corpora) == 1:
        return corpora[0]
    return corpora


def _group_sentences(path: Path, n_sents: int, folder: Path) -> Path:
    """Write a copy of a DocBin of sentences with n_sents consecutive sentences per doc."""
    out = folder / f"n_sents_{n_sents}" / path.name
    if not out.exists():
        nlp = Danish()
        sentences = list(DocBin().from_disk(path).get_docs(nlp.vocab))
        doc_bin = DocBin()
        for i in range(0, len(sentences), n_sents):
            doc_bin.add(
                Doc.from_docs(sentences[i : i + n_sents], ensure_whitespace=True)
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        doc_bin.to_disk(out)
    return out
