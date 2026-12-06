# DATA304 Fall 2026 Final Project

The project ranks catalog products for queries made up of five reviews. The
primary evaluation metric is Recall@10.

## Project structure

Open `2022320108_bda_final_project.ipynb` from the repository root and use
**Restart Kernel → Run All**. Use the existing `esci-env` Conda kernel on
macOS or the CUDA-enabled kernel on SageMaker. The notebook remains the
single execution interface and defines the settings, experiment selection,
results table, plots, and shareable summaries.

| Path | Responsibility |
| --- | --- |
| `pipelines/common.py` | Data loading, split, ranking metrics, submission validation, and result files |
| `pipelines/bm25.py` | V0 and the BM25 index used by later stages |
| `pipelines/bert.py`, `pipelines/training.py` | Shared BERT encoding, dense ranking, diagnostics, and the V2/V3 training loop |
| `pipelines/v1.py`, `pipelines/v2.py`, `pipelines/v3.py`, `pipelines/v5.py` | Individual experiment implementations |
| `pipelines/audits.py`, `pipelines/automation.py` | BM25/V2 audits and bounded V5 experimentation with resumable checkpoints |
| `artifacts/` | Local model files, checkpoints, summaries, and submissions |

Sync the notebook **and** `pipelines/` when updating SageMaker. The modules
use the existing dependencies and artifact layout. V4 implementations
stay out of the active pipeline. Existing V4 results remain in the
experiment registry and local artifacts.

## Reproduce V0

Select `EXPERIMENT = "V0"` in the notebook's setup cell.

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

## Run V3 BM25 + BERT reranking

In the notebook, set `EXPERIMENT = "V3"`, `RUN_MODE = "smoke"`, and
`BERT_DEVICE = "cuda"` on your assigned SageMaker GPU. V3 starts from the
same pinned base BERT files as V1 and V2. Smoke mode performs a few training
updates and estimates reranking time on a small validation sample.

Use `RUN_MODE = "validation"` to compare BM25 and BERT reranking on the same
held-out queries. The registry includes BM25 shortlist Recall@10 and
Recall@50, plus reranked Recall@10. A full run scores up to 50 pairs per test
query and writes `artifacts/V3/2022320108_final.csv` for manual upload.

Keep `artifacts/V3/training.pt` on persistent storage. Runs with matching
settings can resume from it. A full run after validation reuses the trained
model and recomputes validation and test rankings.

## Retrieval audits and V5 hard-negative bi-encoder

- On the Mac, select `EXPERIMENT = "BM25-audit"` and run the notebook with
  `esci-env`. This requires SQLite FTS5. It compares the historical FTS5
  ranking and V0 on the old 500-query sample and on the shared validation
  fold. Results go to `artifacts/diagnostics/bm25.json`.
- On SageMaker, use the CUDA-enabled notebook kernel and the pinned local
  BERT directory. Select `EXPERIMENT = "V2-audit"`, set `BERT_DEVICE = "cuda"`,
  and set `V2_AUDIT_CHECKPOINT` to the completed original V2 checkpoint.
  The paired audit performs inference and writes `artifacts/diagnostics/v2.json`.
- Set `EXPERIMENT = "V5"`, `BERT_DEVICE = "cuda"`, and
  `RUN_MODE = "smoke"`. Use **Restart Kernel → Run All**.
  Then use `"controlled"` to train on 512 queries and compare checkpoints
  on 256 held-out queries, searching the full catalog each time. Use
  `"validation"` for all 16,000 training and 4,000 validation queries
  after evaluating the controlled results.

V5 saves its metrics trajectory and best trained weights by mode under
`artifacts/V5/`. It starts fresh at the approved base encoder on every
run and evaluates checkpoints by Recall@200, then Recall@10. Save or rename
the mode folder before repeating a run you want to keep. V5 does not start
test inference. Package installation and the pinned download are one-time setup steps.

V2 used FP32 AdamW with a fixed learning rate and gradient clipping. It
uses distinct product columns, mask-aware mean pooling, L2 normalization,
and the same five-review mean during training and inference. The existing
checkpoint and aggregate paired diagnostics show a large retrieval drop
after training, with fewer distinct products ranked first. The code audit
did not identify a target-index or pooling defect. V2 did not save a
batch-level loss trajectory, and the cause of the degradation remains open.

## Automated SageMaker workflow

Open the notebook under `/home/ec2-user/SageMaker/` using the CUDA-enabled
kernel. Keep the supplied data and pinned checkpoint in their documented
locations. With `EXPERIMENT = "AUTO"` and `BERT_DEVICE = "cuda"`, select one
of these modes and run all cells:

| Mode | Purpose |
| --- | --- |
| `SMOKE` | Check ranking invariants, dataset structure, BM25 hard-negative mining, and up to three gradient updates. |
| `EXPERIMENT` | Run the optional V2 endpoint audit and a bounded three-trial V5 comparison. Evaluate intermediate checkpoints against the full catalog and verify the best eligible dense candidate on the shared full validation fold. |
| `FINAL` | Generate one Kaggle-format CSV with the selected validation winner. No training or upload. |

`AUTO_BUDGET_MINUTES` defaults to 60 per experiment session. The budget is
cooperative and checked between batches and before full-catalog evaluation.
When the report says `budget_paused`, rerun `EXPERIMENT` with the same inputs
to resume. You can change the time budget without invalidating recovery.
The budget does not stop the SageMaker instance. FINAL is explicitly
requested and can take substantially longer if V3 wins.

The latest report path is stored in `artifacts/auto/latest.json`. Each
session folder stores periodic recovery checkpoints, selected weights,
aggregate results, and reusable candidate caches. The session fingerprint
includes file contents, training settings, validation split, and device.
Using a different configuration creates a different session folder.
The best dense checkpoint must improve monitor Recall@200 over frozen
BERT while preserving Recall@50 and Recall@100. FINAL compares that model
on full-fold Recall@10 with V0 and an available, recorded V3 run. If a
V3 result is on another machine, copy its registry entry and V3 checkpoint
into the existing artifact layout to make it eligible.
