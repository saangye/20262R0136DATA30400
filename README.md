# DATA304 Final Project — Review-to-Product Retrieval

Given five reviews, rank the ten most likely products from a catalog of
50,000 items. **V24-C1** is the final submission. It achieved **0.77923
Kaggle Public Recall@10**. Recall@10 counts a query as correct when its
gold product appears anywhere in the first ten predictions.

## 1. Reproduce the submitted CSV result.

This reproducion recomputes the final ranking from
frozen model scores, candidate IDs and upstream rankings.

### Set up the environment

From the root of the cloned repository, run:

```bash
conda env create -f environment.yml -n data304-2022320108
conda activate data304-2022320108
```
If conda is unavailable, install Miniforge before creating the environment below. 
https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl

### Restore the artifacts

**Google Drive download link:** 

https://drive.google.com/file/d/1qqIGT9Tys7TkAqF-LVJV1PdwFaFhkxs8/view?usp=sharing


Extract the downloaded archive into the repository root. It contains bert and electra models, checkpoints, cache.. etc required to reproduce our experiment. Make sure that the unziped folder is named 'artifacts' and is placed like the example below.

```text
20262R0136DATA30400/
├── README.md
├── environment.yml
├── run.sh
├── run_from_scratch.sh
└── artifacts/
```


### Generate and verify the prediction file
```bash
bash run.sh
```
The script writes `2022320108_final.csv` in the repository root. 

The verified output has 19,858 queries and ten distinct valid product IDs per query. 

## 2. Rebuild the final pipeline from scatch (Estimated runtime: 10+ hours on NVIDIA L4)

Use a CUDA host with BF16 support, a compatible CUDA-enabled PyTorch
installation, and room for training checkpoints and inference caches.
The scratch runner expects the original course files and pinned model
snapshots at the following locations by default.

| Input | Default path |
|---|---|
| Course data | `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt` |
| BERT-base-uncased | `artifacts/models/bert-base-uncased-26c976d/` |
| ELECTRA-base discriminator | `artifacts/models/electra-base-discriminator-1ae76a9/` |

```bash
bash run_from_scratch.sh --check
bash run_from_scratch.sh --output artifacts/scratch-final
```

The first command checks the inputs and CUDA BF16 support without training. Run it seperately before the second command.
The second command retrains the models in the fixed final configuration
and writes `artifacts/scratch-final/2022320108_final.csv`. It uses seed 42
and the original product-grouped split. If inputs live elsewhere, pass
`--data`, `--bert` or `--electra`. For a budget pause, rerun with the same
output directory and increase `--budget-minutes` if needed. It is currently set to 720 (12 hours) 
Go to /tools/train_final_from_scratch.py to find it and edit the default value.


## 3. Final method and experiment history

V5.1 retrieves 500 products. V6.3 BERT and V8.0 ELECTRA score the first
200. The V15 LambdaMART ranker uses neural, lexical and temporal features,
and V17-D can promote one candidate from ranks 201–500. V19-C and V20-C
supply metadata-based rankings for V23-A3 disagreement resolution.
V24-C1 may replace one of the last two items based on relative
reference-backed matching evidence.

- [Experiment notebook](2022320108_bda_final_project.ipynb) contains the neural experiment controls and comparisons.
- [Archived experiment notes](docs/experiment-notes.md) preserve the development workflows and intermediate experiments.
- [Environment specification](environment.yml) lists the dependencies used by both entry points.
