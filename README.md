# DATA304 Fall 2026 Final Project

The project ranks catalog products for queries made up of five reviews. The
primary evaluation metric is Recall@10.

## Reproduce V0

Open `2022320108_bda_final_project.ipynb` with the same `esci-env` Conda kernel used for the course assignments. The notebook contains the complete pipeline and uses the dependencies in `environment.yml`.

Keep the supplied `catalog.json`, `train_gold.json`, `test_queries.json`, and
`category_taxonomy.txt` in a directory readable by your local notebook kernel.
The default is the working directory. Set `DATA304_DATA_DIR` before starting
the kernel to use another directory.

Select `RUN_MODE` in the setup cell, then run all cells.

| Mode | Work performed |
| --- | --- |
| `smoke` | Check the schema, build the BM25 index, and benchmark deterministic validation and test samples. Review the estimated total times before proceeding. |
| `validation` | Run the smoke steps, evaluate the full fixed validation split, and display the result table and Recall@K plot. |
| `full` | Run the validation steps and generate the complete Kaggle submission. |

V0 uses standard BM25 with the course's `k1=1.5` and `b=0.75`. The notebook
checks sparse scoring against `rank_bm25.BM25Okapi` on synthetic data.
The shared validation split holds out entire labeled products with seed 42
and leaves the full catalog available for ranking.

The full run writes `artifacts/V0/2022320108_final.csv` for manual submission.
The notebook saves aggregate run metrics in
`artifacts/experiment_registry.json`. Enter the public Kaggle Recall@10
manually in the V0 entry after submission. Smoke timings and dataset
statistics are saved separately under `artifacts/V0/`. The last notebook
cell prints an aggregate summary suitable for sharing.

## Run V1 with a local BERT checkpoint

Set `EXPERIMENT = "V1"` in the notebook. From the project directory, V1
looks for the approved local model and tokenizer in
`artifacts/models/bert-base-uncased-26c976d`. If you store the files elsewhere,
set `DATA304_BERT_MODEL_DIR` before launching the kernel, or set `BERT_MODEL_DIR`
in the setup cell. The notebook loads the files offline.
Set `EXPERIMENT = "V0"` to reproduce BM25.

Start with `RUN_MODE = "smoke"` to estimate V1 encoding time from small
samples. In `validation` mode, V1 evaluates the same split as V0 and
compares Recall@10 against the saved baseline. `full` writes
`artifacts/V1/2022320108_final.csv` for manual submission. The V1 registry
entry is separate from V0. Record the exact approved checkpoint revision
with your results.

V1 defaults to `artifacts/models/bert-base-uncased-26c976d`. To recreate
that directory on another machine, download the pinned weights and tokenizer
once from the repository root, using the course environment:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google-bert/bert-base-uncased",
    revision="26c976dcb042f61e05f27fe2d9836a2c5237bfb3",
    local_dir="artifacts/models/bert-base-uncased-26c976d",
    allow_patterns=[
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.txt", "model.safetensors",
    ],
)
```

This setup fetches model files only. Notebook inference uses the local copy.

## Run V2 learning-to-rank

Use the same local checkpoint as V1 (bert-base-uncased) Set `EXPERIMENT = "V2"`.
Start with `RUN_MODE = "smoke"` to check gradient updates and sample ranking.
For an approved SageMaker run, set `BERT_DEVICE = "cuda"` and keep the
repository and `OUTPUT_DIR` on the persistent SageMaker volume.

`validation` trains on the fixed training fold and scores the full validation
split. `full` also writes `artifacts/V2/2022320108_final.csv` for manual upload.
Both modes reuse a compatible `artifacts/V2/training.pt` checkpoint. Preserve
the input files, model files, configuration, and device when resuming. Changing
the training configuration requires a fresh output directory or moving the
previous checkpoint aside. The full run uses the same trained model as
validation. The validation fold is excluded from gradient updates.
