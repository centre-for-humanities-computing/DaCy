<!-- WEASEL: AUTO-GENERATED DOCS START (do not remove) -->

# 🪐 Weasel Project: DaCy: NLP for Danish

Train, evaluate, and package the DaCy models (tiny, edge, small, medium and large).

The models are trained on [chcaa/dacy-data](https://huggingface.co/datasets/chcaa/dacy-data),
which combines DDT (part-of-speech, morphology, lemmas and dependencies), DaNE (named entities)
and CDT/DaCoref (documents and coreference). The code for building the data is stored with the
dataset in `dacy-data/`, a git submodule of
[chcaa/dacy-data](https://huggingface.co/datasets/chcaa/dacy-data). Fetch it with
`git submodule update --init training/dacy-data` (requires [git-lfs](https://git-lfs.com)).

Run everything with `weasel run all`. Set the model to train with `vars.model` (and its config
in `configs/`), e.g. `weasel run all --vars.model dacy_small --vars.config dacy_small`.

`project.yml` also has a command, `evaluate_llm`, to evaluate LLM-based components from
[spacy-llm](https://spacy.io/usage/large-language-models).


## 📋 project.yml

The [`project.yml`](project.yml) defines the data assets required by the
project, as well as the available commands and workflows. For details, see the
[Weasel documentation](https://github.com/explosion/weasel).

### ⏯ Commands

The following commands are defined by the project. They
can be executed using [`weasel run [name]`](https://github.com/explosion/weasel/tree/main/docs/cli.md#rocket-run).
Commands are only re-run if their inputs have changed.

| Command | Description |
| --- | --- |
| `verify_gpu` | Check if GPU is available to spaCy and CuPy |
| `install_vectors_lg` | Installs pretrained vectors from assets/da_core_news_lg for DaCy tiny |
| `train` | Train dacy_large on chcaa/dacy-data |
| `evaluate` | Evaluate trained pipeline and save the metrics |
| `evaluate_llm` | Evaluate LLM-based pipeline and save the metrics |
| `package` | Package trained model (NOTE: uses `--build wheel` to override `sdist` default as per [HuggingFace recommendations](https://huggingface.co/docs/hub/main/en/spacy#using-the-spacy-cli-recommended)) |
| `clean` | Remove intermediate files |

### ⏭ Workflows

The following workflows are defined by the project. They
can be executed using [`weasel run [name]`](https://github.com/explosion/weasel/tree/main/docs/cli.md#rocket-run)
and will run the specified commands in order. Commands are only re-run if their
inputs have changed.

| Workflow | Steps |
| --- | --- |
| `all` | `install_vectors_lg` &rarr; `train` &rarr; `evaluate` &rarr; `package` |

### 🗂 Assets

The following assets are defined by the project. They can
be fetched by running [`weasel assets`](https://github.com/explosion/weasel/tree/main/docs/cli.md#open_file_folder-assets)
in the project directory.

| File | Source | Description |
| --- | --- | --- |
| `assets/da_core_news_lg-3.8.0-py3-none-any.whl` | URL | Vectors for DaCy tiny |

<!-- WEASEL: AUTO-GENERATED DOCS END (do not remove) -->
## Previous versions

This folder only contains the training setup for the latest version of DaCy. The setups for earlier versions are in the git history:

| DaCy version | Setup |
| --- | --- |
| 1.0.0 (tiny, edge, small, medium and large) | [`training_1.0.0/main`](https://github.com/centre-for-humanities-computing/DaCy/tree/5daeb162dc0be04ec69c534116217f89a444f59e/training_1.0.0/main), which also builds the data from DDT, DaNE and CDT |
| 0.2.0 (small, medium and large) | [`training_0.2.0/main`](https://github.com/centre-for-humanities-computing/DaCy/tree/5daeb162dc0be04ec69c534116217f89a444f59e/training_0.2.0/main) |
| 0.1.0 fine-grained NER | [`training_0.2.0/ner_fine_grained`](https://github.com/centre-for-humanities-computing/DaCy/tree/5daeb162dc0be04ec69c534116217f89a444f59e/training_0.2.0/ner_fine_grained) |

The release post for DaCy 1.0.0 is on the [DaCy blog](https://centre-for-humanities-computing.github.io/DaCy/blog/2026-10-02-dacy-v2-9-0/).
