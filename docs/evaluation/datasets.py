from __future__ import annotations

import random
from typing import Any

import augmenty
import catalogue
import numpy as np
import spacy
from datasets import load_dataset
from spacy.tokens import Doc
from spacy.training import Example

from .augmentations import get_gender_bias_augmenters, get_robustness_augmenters, get_robustness_augmenters_pos

datasets = catalogue.create("dacy", "datasets")

# Fix for augmenty's WordNet synonym augmenter on Python >= 3.11:
# it calls random.sample() on a set, which newer Python rejects.
# import random as _random
# import augmenty.token.replace as _aug_replace
# 
# class _SetSafeRandom:
#     def __getattr__(self, name):
#         return getattr(_random, name)
# 
#     def sample(self, population, k, **kwargs):
#         if isinstance(population, (set, frozenset, dict)):
#             population = sorted(population)
#         return _random.sample(population, k, **kwargs)

# _aug_replace.random = _SetSafeRandom()

@datasets.register("dane")
def dane() -> dict[str, list[Example]]:
    from dacy.datasets import dane as _dane

    train, dev, test = _dane(splits=["train", "dev", "test"])  # type: ignore
    nlp_da = spacy.blank("da")

    datasets = {}
    for nam, split in zip(["train", "dev", "test"], [train, dev, test], strict=False):  # type: ignore
        examples = list(split(nlp_da))
        datasets[nam] = examples

    return datasets


def augment_dataset(
    dataset: str,
    augmenters: dict,
    n_rep: int = 20,
    split: str = "test",
) -> list[Example]:
    # ensure seed
    random.seed(42)
    np.random.seed(42)

    nlp_da = spacy.blank("da")
    _dataset = datasets.get(dataset)
    ds_split = _dataset()[split]
    docs = [example.reference for example in ds_split]

    if not Doc.has_extension("meta"):
        Doc.set_extension("meta", default={}, force=True)

    # augment
    aug_docs = []
    for aug_name, aug in augmenters.items():
        for i in range(n_rep):
            _aug_docs = list(augmenty.docs(docs, augmenter=aug, nlp=nlp_da))
            for doc in _aug_docs:
                doc._.meta["augmenter"] = aug_name
                doc._.meta["n_rep"] = i
            aug_docs.extend(_aug_docs)

    # convert to examples
    examples = [Example(doc, doc) for doc in aug_docs]
    return examples


@datasets.register("gender_bias_dane")
def dane_gender_bias() -> dict[str, list[Example]]:
    return {"test": augment_dataset("dane", augmenters=get_gender_bias_augmenters())}


@datasets.register("robustness_dane")
def dane_robustness() -> dict[str, list[Example]]:
    return {"test": augment_dataset("dane", augmenters=get_robustness_augmenters())}


@datasets.register("dansk")
def dansk(**kwargs: Any) -> dict[str, list[Example]]:
    splits = ["train", "dev", "test"]

    if not Doc.has_extension("meta"):
        Doc.set_extension("meta", default={}, force=True)

    nlp = spacy.blank("da")

    def convert_to_doc(example: dict) -> Doc:
        doc = Doc(nlp.vocab).from_json(example)
        # set metadata
        for k in ["dagw_source", "dagw_domain", "dagw_source_full"]:
            doc._.meta[k] = example[k]
        return doc

    dataset = {}
    for split in splits:
        ds = load_dataset("chcaa/DANSK", split=split, **kwargs)
        docs = [convert_to_doc(example) for example in ds]  # type: ignore
        examples = [Example(doc, doc) for doc in docs]
        dataset[split] = examples

    return dataset

@datasets.register("dacy_data")
def dacy_data(**kwargs: Any) -> dict[str, list[Example]]:
    """The DDT, DaNE and CDT dataset combined.

    see https://huggingface.co/datasets/chcaa/dacy-data
    """
    splits = ["train", "dev", "test"]

    nlp = spacy.blank("da")

    def convert_to_doc(example: dict) -> Doc:
        return Doc(nlp.vocab).from_json(example)

    dataset = {}
    for split in splits:
        ds = load_dataset("chcaa/dacy-data", split=split, **kwargs)
        docs = [convert_to_doc(example) for example in ds]  # type: ignore
        examples = [Example(doc, doc) for doc in docs]
        dataset[split] = examples

    return dataset

@datasets.register("robustness_dacy_data")
def dacy_data_robustness() -> dict[str, list[Example]]:
    return {"test": augment_dataset("dacy_data", augmenters=get_robustness_augmenters_pos())}

@datasets.register("hist_pos_dk")
def hist_pos_dk(**kwargs: Any) -> dict[str, list[Example]]:
    """Historical Danish POS dataset. see https://huggingface.co/datasets/chcaa/hist-dk-pos

    The dataset has flat token-level columns ("word", "pos"), so tokens are
    grouped into docs by splitting on sentence-ending punctuation.
    """
    sentence_enders = {".", "!", "?"}
    nlp = spacy.blank("da")

    def rows_to_docs(ds) -> list[Doc]:
        docs = []
        current_words = []
        current_pos = []

        for word, pos in zip(ds["word"], ds["pos"]):
            current_words.append(word)
            current_pos.append(pos)
            if word in sentence_enders:
                docs.append(Doc(nlp.vocab, words=current_words, pos=current_pos))
                current_words = []
                current_pos = []

        if len(current_words) > 0:
            docs.append(Doc(nlp.vocab, words=current_words, pos=current_pos))
        return docs

    dataset = {}
    for split in ["train"]:
        ds = load_dataset("chcaa/hist-dk-pos", split=split, **kwargs)
        docs = rows_to_docs(ds)
        dataset[split] = [Example(doc, doc) for doc in docs]
    return dataset