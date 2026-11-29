#!/bin/bash
# Train dacy_edge on every training set with 3 seeds, 10 runs in parallel, using the
# post's config (5,000 steps, fixed batch size of 1,000 words).
# Usage: scripts/train_all.sh <experiment dir> (run from training/; the experiment dir
# must contain data/ from build_training_sets.py)
X=$(cd "$1" && pwd)
CFG=$(cd "$(dirname "$0")/../configs" && pwd)/dacy_edge.cfg
D=$(pwd)/dacy-data
mkdir -p "$X/runs"
unset VIRTUAL_ENV
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# warm the uv environment once so the parallel runs don't all install it
uv run --no-project --python 3.12 --with "spacy>=3.8,<3.9" --with spacy-lookups-data python -c "import spacy" 
path() {
  case $1 in
    A) echo $D/default/train.spacy ;; B) echo $D/cdt_full/train.spacy ;; C) echo $D/dane/train.spacy ;;
    *) echo $X/data/train_$1.spacy ;;
  esac
}
for name in B C D D-H E E_sm; do for seed in 0 1 2; do echo "$name $seed $(path $name)"; done; done |
  xargs -P 10 -L 1 bash -c 'uv run --no-project --python 3.12 --with "spacy>=3.8,<3.9" --with spacy-lookups-data python -m spacy train '$CFG' --output '$X'/runs/$0-$1 --paths.train $2 --paths.dev '$D'/dane/dev.spacy --system.seed $1 > '$X'/runs/$0-$1.log 2>&1; echo "finished $0 $1"'
echo ALL DONE
