import pytest
from spacy.lang.da import Danish
from spacy.training import Example
from spacy.training.corpus import Corpus

import dacy
from dacy.datasets import load_dacy_data
from dacy.resources import female_names, male_names, muslim_names

skip_dane = pytest.mark.skip(
    reason="DaNE download from sciencedata.dk times out on CI runners. See "
    "https://github.com/centre-for-humanities-computing/DaCy/issues/333"
)

@skip_dane
def test_dane():
    train, dev, test = dane(open_unverified_connection=True)  # type: ignore
    all_ = dacy.datasets.dane(splits=["all"])  # type: ignore
    for d in [train, dev, test, all_]:
        assert isinstance(d, Corpus)

    nlp = Danish()
    examples = list(test(nlp))
    assert isinstance(examples[0], Example)


def test_load_dacy_data_version():
    test = load_dacy_data("dane", splits="test", revision="v2.10.0")
    docs = [e.reference for e in test(Danish())]
    assert len(docs) == 62
    assert sum(len(d._.sent_ids) for d in docs) == 549

    all_ = load_dacy_data("dacoref", splits="all", revision="v2.10.0")
    assert sum(1 for _ in all_(Danish())) == 341


def test_dane():
    with pytest.deprecated_call():
        train, dev, test = dacy.datasets.dane()  # type: ignore
    nlp = Danish()
    # the standard DaNE splits, one sentence per document
    assert [sum(1 for _ in c(nlp)) for c in (train, dev, test)] == [4383, 564, 565]

    with pytest.deprecated_call():
        all_ = dacy.datasets.dane(splits=["all"])  # type: ignore
    assert sum(1 for _ in all_(nlp)) == 5512


def test_names():
    for names in [muslim_names(), female_names(), male_names()]:
        assert isinstance(names["first_name"], list)
        assert len(names["first_name"]) > 0
        assert isinstance(names["last_name"], list)
        assert len(names["last_name"]) > 0
