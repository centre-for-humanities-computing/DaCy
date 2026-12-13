# Word lists and dictionaries

`dacy.resources` contains Danish word lists and dictionaries. Unlike the [datasets](datasets.ipynb), they are not annotated text but lookup tables, e.g. for data augmentation or for checking whether a word form exists.

## Names

Lists of first names and last names, e.g. for replacing the names in a text to test whether a model's predictions depend on the names (see the tutorial on [robustness](../tutorials/robustness.ipynb)):

```python
from dacy.resources import danish_names, female_names, male_names, muslim_names

names = female_names()
names["first_name"][:3]
names["last_name"][:3]
```

| Function | Content |
|---|---|
| {func}`~dacy.resources.names.danish_names` | Danish first names and last names |
| {func}`~dacy.resources.names.female_names` | Danish first names held mostly by women, and Danish last names |
| {func}`~dacy.resources.names.male_names` | Danish first names held mostly by men, and Danish last names |
| {func}`~dacy.resources.names.muslim_names` | Muslim first names and last names |
| {func}`~dacy.resources.names.load_names` | Any combination of the above, filtered by how common a name is and by the share of people with the name who have a given gender |

The lists contain 1,290 Danish first names, 1,198 Danish last names, 1,134 Muslim first names and 526 Muslim last names, with the number of people holding each name. The sources of each list are described in the [API documentation](../api/dacy.resources.md).

## Dictionaries

{func}`~dacy.resources.dictionaries.load_ods_fullforms` loads the full-form list of [Ordbog over det danske Sprog (ODS)](https://korpus.dsl.dk/resources/details/ods-fullforms.html), a historical dictionary of Danish from about 1700 to 1950. It has about 1.3 million word forms, including inflected forms, each with its headword, part of speech and dictionary entry:

```python
from dacy.resources import load_ods_fullforms

entries = load_ods_fullforms()
entries.loc[entries["form"] == "Hesten"]
```

The list is published by the Society for Danish Language and Literature (DSL). [DSL's terms of use](https://korpus.dsl.dk/resources/licences/dsl-open.html) allow reuse and redistribution, including commercial use, but not publishing a dictionary or a product that competes with DSL's products, and ask for attribution. Downloading the list accepts these terms.
