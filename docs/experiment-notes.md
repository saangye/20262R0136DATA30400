# DATA304 Fall 2026 Final Project

The project ranks catalog products for queries made up of five reviews. The
primary evaluation metric is Recall@10.

## Project structure

Open `2022320108_bda_final_project.ipynb` from the repository root and use
**Restart Kernel → Run All**. Use the existing `esci-env` Conda kernel on
local or the CUDA-enabled kernel on SageMaker. The notebook remains the
single execution interface and defines the settings, experiment selection,
results table, plots, and shareable summaries.

| Path | Responsibility |
| --- | --- |
| `pipelines/common.py` | Data loading, split, ranking metrics, submission validation, and result files |
| `pipelines/bm25.py` | V0 and the BM25 index used by later stages |
| `pipelines/bert.py`, `pipelines/training.py` | Shared BERT encoding, dense ranking, diagnostics, and the V2/V3 training loop |
| `pipelines/v1.py`, `pipelines/v2.py`, `pipelines/v3.py`, `pipelines/v5.py`, `pipelines/v51.py` | Individual experiment implementations |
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

## Retrieval audits and historical V5-BM25 comparison

- On the Mac, select `EXPERIMENT = "BM25-audit"` and run the notebook with
  `esci-env`. This requires SQLite FTS5. It compares the historical FTS5
  ranking and V0 on the old 500-query sample and on the shared validation
  fold. Results go to `artifacts/diagnostics/bm25.json`.
- On SageMaker, use the CUDA-enabled notebook kernel and the pinned local
  BERT directory. Select `EXPERIMENT = "V2-audit"`, set `BERT_DEVICE = "cuda"`,
  and set `V2_AUDIT_CHECKPOINT` to the completed original V2 checkpoint.
  The paired audit performs inference and writes `artifacts/diagnostics/v2.json`.
- Set `EXPERIMENT = "V5-BM25"`, `BERT_DEVICE = "cuda"`, and
  `RUN_MODE = "smoke"`. Use **Restart Kernel → Run All**.
  Then use `"controlled"` to train on 512 queries and compare checkpoints
  on 256 held-out queries, searching the full catalog each time. Use
  `"validation"` for all 16,000 training and 4,000 validation queries
  after evaluating the controlled results.

V5-BM25 saves its metrics trajectory and best trained weights by mode under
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

## V5 supervised neural retrieval on SageMaker

Under `/home/ec2-user/SageMaker/`, sync the notebook and `pipelines/`.
Select a CUDA-enabled kernel and keep the approved, pinned base BERT
checkpoint available. Set `EXPERIMENT = "V5"` and `BERT_DEVICE = "cuda"`.

| Run mode | Purpose |
| --- | --- |
| `SMOKE` | Test ranking, duplicate-positive masking, and gradient updates using synthetic data and the local checkpoint. Also works on Mac with `BERT_DEVICE = "mps"`. |
| `EXPERIMENT` | Compare a bounded set of random and dense-mined negative strategies, then promote an eligible candidate for iterative dense mining and longer training. |
| `FINAL` | Generate one Kaggle CSV from the selected model. Dense retrieval uses the entire catalog. There is no automatic upload. |

The screening runs compare **8 random**, **8 frozen-BERT semantic**, and
**16 frozen-BERT semantic negatives** per query, all with distinct in-batch
negatives. The promotion phase mines negatives once with the best screening
checkpoint and continues from it. The default limit is 2,048 screening
queries, a 512-query inner holdout from the training fold, and up to two
promotion epochs on 8,192 training queries. Every retrieval evaluation
searches the full catalog, and the selected dense checkpoint is evaluated
on the separate 4,000-query outer fold. The final method is selected by
outer Recall@10 against V0 and any available validated V3 fallback.
V5 training, mining, and inference do not use BM25. BM25 is scored
separately as the V0 reference and remains available as a fallback.

Set `AUTO_BUDGET_MINUTES` to fit your remaining allocation. The default is
240 **wall-clock minutes per run**, not a prediction or an AWS billing
limit. The code checks between batches and before longer passes. A pass
already running can finish past its estimate. The notebook cannot stop
the SageMaker instance. When the report says `budget_paused`, rerun
with the same experiment settings to resume. Changing only the time
budget does not invalidate recovery.

`artifacts/auto/latest.json` points to the consolidated report. Each
compatible session persists cached frozen catalog vectors, negative IDs,
aggregate metrics and checkpoint files. The fingerprint incorporates
input files, the pinned checkpoint files, device, relevant dependency
versions, split and model settings. The neural workflow uses a new
fingerprint namespace. Historical files remain available. No raw review
output is saved in the report or sent to an external service.

Review the report before choosing `FINAL`. If the original V3 result is
stored on another machine, copy its registry entry and V3 checkpoint into
the existing artifact layout to make it an eligible fallback.

## Confirmed Recall@10 results

| Version | Validation | Public Kaggle |
| --- | ---: | ---: |
| V0 BM25 | 0.12325 | 0.12800 |
| V1 frozen BERT | 0.01500 | 0.01822 |
| V3 BM25 + BERT cross-encoder | 0.18150 | Not submitted |
| V5 supervised BERT | 0.24775 | 0.27092 |
| V5.1 full-scale BERT (epoch 3) | 0.40750 | 0.44707 |

V5's validation Recall@50, @100, @200, and @500 are **0.5065**,
**0.6385**, **0.7625**, and **0.8925**, respectively. Public Kaggle scores
and validation scores are recorded separately in the notebook and the
experiment registry.

## V5.1 single full-scale training run

On SageMaker, sync this notebook and the `pipelines/` directory. Use the
approved pinned base checkpoint, set `EXPERIMENT = "V5.1"` and
`BERT_DEVICE = "cuda"`, and run `"SMOKE"` followed by `"EXPERIMENT"`.
Set `V51_BUDGET_MINUTES` to match your available allocation. A budget
pause is resumable with the same configuration. Keep the project and
artifacts under `/home/ec2-user/SageMaker/`.

V5.1 uses all 16,000 training queries, eight distinct random negatives
per query, and the V5 in-batch ranking loss. It keeps the V5 encoder,
pooling, review aggregation, AdamW optimizer, clipping and scheduler.
The peak learning rate is `2e-5` and the schedule spans a maximum of
three epochs. It validates on the existing 4,000 queries against all
50,000 products after each epoch. There are no screening trials or BM25
stages in V5.1.

Train at least two epochs unless a non-finite loss or gradient, zero
gradient, or clear embedding collapse calls for stopping. A collapse flag
requires Recall@200 below 0.02 plus either at least half of queries sharing
one top-ranked product or nearly identical query or product embeddings.
Start epoch three only if epoch two meets either rule:

- Recall@10 gains at least 0.005 and neither Recall@200 nor Recall@500
  falls by more than 0.005.
- At least one of Recall@200 and Recall@500 gains 0.01, neither falls by
  more than 0.005, and Recall@10 falls by at most 0.0025.

All thresholds are absolute recall fractions. Select the best checkpoint
by Recall@10, then Recall@200, then Recall@500. The report at the path in
`artifacts/V5.1/latest.json` contains the results and decision. After a
completed run, switch only to `"FINAL"` to generate the Kaggle CSV with
the selected V5.1 checkpoint. That mode performs test inference without
training or validation and leaves the Kaggle score blank until recorded.

## V6 frozen retrieval and neural reranking

Sync the notebook and `pipelines/` to SageMaker's persistent directory.
Set `EXPERIMENT = "V6"` and `BERT_DEVICE = "cuda"`. Keep the approved
base BERT checkpoint, the completed V5.1 `best.pt` and adjacent
`report.json`, and the completed V3 checkpoint available. The setup
cell defines their paths. V6 never updates the V5.1 retriever.

1. **SMOKE** checks synthetic training and reranking with the local
   base checkpoint. It can run on Mac or CUDA without course data.
2. **EXPERIMENT** benchmarks CUDA throughput, scores the existing V3
   reranker on 256 held-out queries when its checkpoint is compatible,
   then trains one cross-encoder from the approved base weights on all
   16,000 training queries. It uses one positive and eight wrong
   products sampled across V5.1 ranks 1–8, 9–24, 25–64, and 65–128.
   Batch size is four query groups (36 pairs), with dynamic padding
   to the existing 256-token limit and BF16 on supported CUDA devices.
   Use the 2e-5 peak learning rate with the V5 warmup/decay schedule.
3. **FINAL** reads the selected full-validation result and runs test
   inference. It reuses model weights and compatible cached scores,
   generates missing candidate caches without training, and validates
   the Kaggle CSV. Submit it manually.

Per-epoch proxy scoring uses one pass for all screened depths. The
default 51,200-pair limit screens depths 50, 100, and 200 on 256
queries. Set `V6_PROXY_PAIR_LIMIT = 128000` to also screen 500 if
the compute budget permits. Both pure cross-encoder ranking and fixed
weighted reciprocal-rank fusion are compared. Rank fusion uses
0.75 cross-encoder and 0.25 retriever weight with reciprocal-rank
offset 20. Every option uses retrieved candidates only at inference.
Select by proxy Recall@10, breaking ties in favor of smaller depth and
then pure reranking. Continuing to epoch three requires at least two
net additional proxy top-10 hits at epoch two. The best feasible
option gets a full 4,000-query check. If it fails to beat dense V5.1
on that fold, FINAL reuses V5.1.

Check `V6_EXPERIMENT_MINUTES` (default 360) and
`V6_FINAL_MINUTES` (default 240) against the remaining AWS allocation.
The defaults are caps and do not establish available runtime. The
benchmark reports projected validation and final costs separately, with
a 20% inference margin. Training gets its own estimate after eight
batches. Checkpoints are written every 250 batches and at epoch
boundaries. A budget pause can resume with matching settings. The final
budget can be raised without retraining. Budget checks are cooperative
and do not stop SageMaker.

`artifacts/V6/latest.json` points to the consolidated report.
`artifacts/V6/cache/` contains fingerprinted catalog vectors and
rankings. The run directory contains the best reranker checkpoint,
training recovery checkpoint, and reusable row blocks of relevance
scores. Keep these on persistent SageMaker storage, and back up the
selected models and reports before AWS access expires December 19.

## V6.2 Balanced-384

V6.2 freezes the V5.1 retriever and uses the approved BERT-base checkpoint to
initialize a fresh cross-encoder. The audit and the model share the same
384-token allocator. It reserves the three BERT pair tokens and four review
separators, starts with a 60/40 review-to-product content budget, and
redistributes unused space. Reviews receive equal quotas where their lengths
allow. Product fields are kept in priority order of title, features,
description, and store. Batches use dynamic padding.

1. In the notebook, select `EXPERIMENT = "V6.2"` and `RUN_MODE = "SMOKE"`.
   Restart Kernel and Run All to run the synthetic check with the local
   checkpoint.
2. On SageMaker, keep `V6_RETRIEVER` pointed at the V5.1 checkpoint and
   `V62_V61_REPORT` pointed at the V6.1 report or its `latest.json`. Switch to
   `RUN_MODE = "EXPERIMENT"` and Restart Kernel and Run All. Keep
   `BERT_DEVICE = "auto"` to select CUDA when available. The run benchmarks
   training and scoring, uses BF16 on supported CUDA devices, and can reduce
   the physical batch while preserving the effective training batch through
   gradient accumulation. It trains for two epochs on 16,000 queries with
   eight V6.1 rank-band hard negatives per query and the existing listwise
   loss and AdamW schedule at a peak learning rate of `2e-5`.
3. Review `artifacts/V6.2/<run>/report.json`. Each epoch uses the same proxy
   queries as V6.1 and evaluates depths 50, 100, and 200. Fused proxy Recall@10
   at depth 200 selects the checkpoint, with ties going to the earlier epoch.
   The chosen model then scores the 4,000 validation queries once at depth 200
   to report both depths 100 and 200. The report includes the V6.1 reference
   where available. The confirmed V6.1 full validation Recall@10 at depth 200
   was 0.50000. Public Kaggle Recall@10 was 0.44707 for V5.1 and 0.54980 for V6.1.
4. To submit, choose `RUN_MODE = "FINAL"` and set `V62_FINAL_DEPTH` to 50,
   100, or 200. The default is 100. This reuses the selected checkpoint and
   reciprocal-rank fusion and writes
   `artifacts/V6.2/<run>/final-depth-100/2022320108_final.csv` at the default
   depth.

Epoch checkpoints, recovery state, and score blocks live under
`artifacts/V6.2/<run>/`. Existing V6 candidate caches can be reused when their
fingerprints match. If a run pauses at the `V62_EXPERIMENT_MINUTES` or
`V62_FINAL_MINUTES` budget, rerun with the same configuration to resume.
Each budget applies to one invocation. The report records the measured
benchmark throughput and estimated runtimes. With a 256-query proxy, the
experiment scores 102,400 proxy pairs and 800,000 full-validation pairs,
besides the 288,000 training pairs. FINAL at depth 100 scores 1,985,800 pairs.

## V7 and V6.3

Select `EXPERIMENT = "V6.3"` in the notebook. `SMOKE` uses synthetic data.
On SageMaker, keep `BERT_DEVICE = "auto"` and point `V6_RETRIEVER` at the
selected V5.1 checkpoint and `V62_V61_REPORT` at the prior proxy report.
Run `EXPERIMENT` with Restart Kernel → Run All.

- V5.1 retrieves 500 candidates per query. V7 learns a 128-dimensional
  projection on the V5.1 BERT backbone, with 128 query tokens split across
  the five reviews and 96 product tokens. Masked MaxSim works in small
  chunks against a memory-mapped FP16 product index. Each epoch uses four
  V5.1 hard negatives plus four distinct random negatives per training query.
- V7 validates both epochs over the full validation split. Candidate
  Recall@100 selects the epoch, with Recall@200 breaking ties. V5.1 remains
  the candidate generator if neither candidate recall criterion improves in
  that order. Recall@500 measures the shared shortlist ceiling.
- V6.3 assigns the same 60/40 token budgets as V6.2 but uses a 512-token
  limit. It embeds sentence text once with frozen V5.1 and uses each
  candidate's V5.1 product vector to select sentences from the review.
  It reserves 25% of each review quota for opening context by default.
  It fills the remaining quota with complete sentences where possible and
  restores original order. Review text itself stays in memory during the run.
- V6.3 trains a fresh BERT-base cross-encoder on 16,000 training queries for
  two epochs. It chooses the checkpoint by fused Recall@10 on the original
  proxy at depth 200 and scores full validation at depths 100 and 200.
  The report compares V6.3 with the V6.2 depth-200 baseline of 0.62525.

The preflight benchmark runs before full training and records warm-up and
steady-state timing, projected disk use, and estimated runtime under
`artifacts/V6.3/<run>/report.json`. Set `V7_BENCHMARK_ONLY = True` for a
preflight-only session. The run stops before full training if projected
disk use or `V7_MAX_ESTIMATED_HOURS` is exceeded. MaxSim can be
host-bandwidth bound, especially during training-candidate refinement and
final inference. Each V7 product index uses roughly 1.23 GB on the course
catalog at the default projection dimension. Sentence cache size depends
on the sentence count. The budget `V63_BUDGET_MINUTES` applies per
invocation. Rerun with the same model settings after a budget pause to reuse
completed shards and recover the training state.

After reviewing validation, switch to `FINAL`. Set `V63_FINAL_DEPTH` to
50, 100, or 200. FINAL preserves the initial V5.1 retrieval depth of 500 and
reuses the selected checkpoints without training or validation. The default
submission path is
`artifacts/V6.3/<run>/final-depth-200/2022320108_final.csv`.

## V6.4 continued training

V6.4 starts from `artifacts/V6.3/69c6632b070bd37c/cross/best.pt` and trains
epochs 3 and 4. It uses the same frozen V5.1 candidates, input construction,
negative sampling, effective batch size, split, and precision as the source
V6.3 run. It reuses V6.3's sentence-vector shards and encodes only missing
or invalid shards into V6.4's artifact directory. V6.3 stores sentence
vectors on disk and builds WordPiece IDs in memory, so V6.4 rebuilds the
in-memory IDs when it starts.

The original V6.3 scheduler decays to zero at the last update. V6.4 records
the actual end LR when the source recovery state is readable. When
`cross/resume.pt` contains optimizer state for the exact epoch-2 weights,
V6.4 restores the AdamW moments. Otherwise it starts with fresh AdamW
moments and records the run as checkpoint-based continued fine-tuning.
Both paths use a dedicated linear decay from `V64_LEARNING_RATE` (default
`5e-6`) to zero over the two added epochs, without warm-up. Each epoch
reports the first, last, and mean learning rates used for its updates.

1. Keep the V6.3 run, its `cross/resume.pt` if available, and the V5.1
   retriever and caches on the same SageMaker volume. Use the same
   environment as the source run.
2. Set `EXPERIMENT = "V6.4"` and `RUN_MODE = "EXPERIMENT"`, then choose
   Restart Kernel → Run All. Keep `BERT_DEVICE = "auto"`. The notebook
   estimates runtime using the source run's measured throughput before
   launching training. Rerunning with the same settings resumes from the
   V6.4 recovery checkpoint after a budget pause.
3. Review the report linked in `artifacts/V6.4/latest.json`. The original
   epoch 2 competes with epochs 3 and 4 by fused proxy Recall@10 at depth
   200 and wins ties. If a new checkpoint wins, one full validation pass
   reports depths 100 and 200. Otherwise the report reuses V6.3's results.
   The V6.3 validation references are 0.62850 at depth 100 and 0.65000 at
   depth 200. Its public Kaggle result was 0.66351 at depth 100.
4. Set `RUN_MODE = "FINAL"` after reviewing validation. Keep the same
   continuation settings and choose `V64_FINAL_DEPTH` of 50, 100, or 200.
   At the default depth of 100, the submission is saved to
   `artifacts/V6.4/<run>/final-depth-100/2022320108_final.csv`.

## V6.5 Balanced-512 head-tail

V6.5 compares head-tail truncation with V6.3 semantic selection. It starts
from the approved pretrained BERT-base weights and reuses the frozen V5.1
shortlist, original split and proxy, rank-band hard negatives, original
`2e-5` AdamW schedule, effective batch size, and score fusion. Each review
keeps its full text if it fits. Otherwise it keeps the beginning and end
in the original order, with the extra token going to the beginning for
odd quotas. The existing 60/40 initial allocation, redistribution, and
metadata priorities still apply.

On SageMaker, keep `EXPERIMENT = "V6.5"` and `BERT_DEVICE = "auto"`. Set
`V65_V63_REPORT` to the completed V6.3 report if its location changed.
V6.5 reads that report to verify the environment, proxy, and configuration
and to compare validation scores. Run `SMOKE` for the synthetic check or
`EXPERIMENT` for the runtime benchmark and two training epochs. Rerun
with the same settings to resume after a budget pause.

Open `artifacts/V6.5/latest.json` to find the run report. It includes
epoch-level proxy results at depths 50, 100, and 200, with the highest fused
Recall@10 at depth 200 selecting the checkpoint. Full validation scores
once at depth 200 and reports both depths 100 and 200 alongside the V6.2
and V6.3 results. After reviewing the report, set `RUN_MODE = "FINAL"`.
`V65_FINAL_DEPTH` defaults to 100 and also accepts 50 or 200. The default
submission path is `artifacts/V6.5/<run>/final-depth-100/2022320108_final.csv`.

## V8.0 ELECTRA with multi-source negatives

V8.0 retains V5.1 dense retrieval and the Balanced-512 semantic inputs from
V6.3. It initializes a fresh ELECTRA discriminator backbone with a scalar
relevance head and trains for two epochs. Training mixes V6.3 relevance
negatives, V5.1 dense negatives, BM25 negatives, and random negatives in
a 4/2/1/1 ratio by default. Sampling excludes the gold product and previously
selected IDs, advances through each source's ranked list to fill quotas, and
uses seeded random fallback when a source runs out. Epoch 1 starts at the
top of each pool. Epoch 2 can skip one eligible rank for controlled diversity.
Inference uses V5.1 and ELECTRA with the original V6.3 score fusion.

### Checkpoint eligibility and setup

The pinned checkpoint is `google/electra-base-discriminator` at revision
`1ae76a97c7e84a4e640876a07453fccd636f0667`. The publisher identifies its
released English uncased Base as ELECTRA-Base++. The paper describes its
training mixture as the XLNet corpus, which extends Wikipedia and
BooksCorpus with ClueWeb, Common Crawl, and Gigaword. Its objective is
self-supervised replaced-token detection. The release is a pretraining
checkpoint. The public sources do not give a document-level manifest or an
Amazon exclusion list for the web corpora. Confirm eligibility with the
course staff if the course requires certifying that Amazon text is absent.
[Checkpoint card](https://huggingface.co/google/electra-base-discriminator)
[Publisher's release](https://github.com/google-research/electra#released-models)
[Paper, sections 3.1 and appendix D](https://arxiv.org/html/2003.10555)

On SageMaker, download the pinned files using the existing environment.
This downloads model files from Hugging Face. Pipeline model loads are local.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/electra-base-discriminator",
    revision="1ae76a97c7e84a4e640876a07453fccd636f0667",
    local_dir="artifacts/models/electra-base-discriminator-1ae76a9",
    allow_patterns=["config.json", "pytorch_model.bin", "tokenizer.json",
                    "tokenizer_config.json", "vocab.txt"],
)
```

1. Sync the notebook and modules. Keep `EXPERIMENT = "V8.0"` and
   `BERT_DEVICE = "auto"`. Point `V8_V63_REPORT` to the completed V6.3
   report next to the teacher's `cross/best.pt`. Keep the source V5.1
   checkpoint and caches on the SageMaker volume.
2. Set `RUN_MODE = "BENCHMARK"` and leave `V8_ALLOW_TRAINING = False`.
   Restart Kernel → Run All. The report linked in
   `artifacts/V8.0/latest.json` includes steady scoring and training rates,
   peak CUDA memory, estimated disk use, and a warning if the cold-cache
   runtime exceeds four hours. Cache loading and full candidate preparation
   can add startup time.
3. Once eligible and approved after reviewing the benchmark, set
   `V8_ALLOW_TRAINING = True` and `RUN_MODE = "EXPERIMENT"`. Restart
   Kernel → Run All. Use the same configuration to resume. The default
   per-invocation budget is `V8_BUDGET_MINUTES = 240`.
4. Review the proxy and full validation results, then select `FINAL`
   separately. `V8_FINAL_DEPTH` accepts 50, 100, 200, or 500 and defaults
   to 100. The default CSV path is
   `artifacts/V8.0/<run>/final-depth-100/2022320108_final.csv`.

The model-independent `artifacts/hard_negative_mining/<key>/` cache
stores training dense and BM25 catalog row indices plus the V6.3 raw
pair scores in resumable shards. Its key includes the split, teacher and
retriever identities, mining depth, BM25 parameters, and precision. V8.0
reuses V6.3's sentence-vector shards after checking tokenizer equivalence,
source identity, shape, type, and finiteness. V6.3 builds product WordPieces
in memory, so V8.0 tokenizes the catalog once per invocation.

At the default depth the workload includes 800,000 teacher scoring pairs,
288,000 training pairs, and 902,400 validation scoring pairs over both
epochs and full validation. FINAL at depth 100 scores 1,985,800 pairs.

### V8.0 paired benchmark diagnostics

Rerun `BENCHMARK` after syncing the attention update. The revised report
uses a new benchmark fingerprint and keeps the existing retrieval and
teacher-mining cache keys. It benchmarks BERT and ELECTRA on the same
packed inputs with matched physical batch limits. Check
`benchmark.v63.diagnostics` for ELECTRA,
`estimate.paired_bert_benchmark.diagnostics` for BERT, and
`estimate.paired_batches_match` for the observed batch shapes. Each model
records scorer output dtype, its attention module, and CUDA allocation
before each phase. CUDA peak figures are reported separately. PyTorch
chooses the applicable kernel for SDPA on the installed GPU and runtime.

## Post-V8.0 CPU diagnostics

On SageMaker, pull the updated code and set `RUN_MODE = "DIAGNOSTIC"`.
Keep `EXPERIMENT = "V8.0"` for clarity. Select **Restart Kernel → Run All**.
This mode bypasses the training and FINAL dispatch and uses CPU only.
It reads the course files on the instance and prints aggregate results.
It requires the local approved BERT tokenizer files for token counts,
and does not load model weights.

The audit looks for the established V6.3 and V8.0 run folders, falling
back to their `latest.json` pointers. V6.3 identifies the shared V5.1
candidate cache through its report. V8.0 identifies it through the
hard-negative mining manifest. Cached scores must reproduce the published
single-model baselines before the audit uses them. Incompatible or missing
files yield a partial report and recovery-cost estimates.

Find the Markdown and JSON paths in `artifacts/diagnostics/latest.json`.
Each completed diagnostic section is saved as it finishes. Rerunning with
the same inputs reuses those sections, and updated source files get a new
diagnostic report directory. Keep all files under `artifacts/` on SageMaker.
Only share aggregate report outputs.

The ensemble sweep is exploratory on the same 4,000 validation queries.
The truncation diagnostic measures token quotas on gold pairs and does not
assess which facts survived semantic selection. Review-aware GPU costs are
planning scenarios based on the paired L4 benchmark and assumed shorter
sequence caps. This mode never recovers missing score shards by inference.

## V9.0 hierarchical 3+2 reranker

V9.0 reranks frozen V5.1 candidates directly. It sends reviews 1–3 and 4–5
through one shared BERT encoder in one batched call per microbatch. Each
review–product branch has up to 384 tokens, with the original semantic
selection and a 60/40 starting budget. A learned gate combines the two
CLS vectors. The relevance head also sees their absolute difference and
elementwise product. The benchmark reports both complete query–product
pairs per second and twice that amount in BERT branch pairs per second.

V9.0 loads only the shared encoder weights from the V6.3 checkpoint and
initializes a new head. The initial learning rates are `5e-6` for the
pretrained encoder and `2e-5` for the fresh head, with the V6.3 linear
warmup and decay shape. Both groups train jointly through one listwise
loss per query. The effective batch remains four queries, with gradient
accumulation if the benchmark has to lower the microbatch.

### SageMaker execution

1. Sync the notebook, `pipelines/v9.py`, and `pipelines/balanced.py`. Keep
   `EXPERIMENT = "V9.0"` and `BERT_DEVICE = "auto"`.
   `V9_SOURCE_CHECKPOINT` defaults to
   `artifacts/V6.3/69c6632b070bd37c/cross/best.pt`.
2. Set `RUN_MODE = "BENCHMARK"`, leave both approval flags `False`, then
   **Restart Kernel → Run All**. The benchmark uses a bounded training
   sample and discards all benchmark updates. Check the report linked by
   `artifacts/V9.0/latest.json` for real BF16 output dtype, SDPA profiling,
   throughput, peak VRAM, unique metadata/review retention and time
   estimates for two epochs, proxy and full validation, and test depths
   50, 100, 150, and 200. Estimates use complete two-branch pairs.
3. After separate approval, select `RUN_MODE = "EXPERIMENT"` and
   `V9_ALLOW_TRAINING = True`. The run stops at `proxy_complete` after
   selecting a checkpoint by depth-200 fused proxy Recall@10. It reports
   paired wins and losses where archived V6.3 proxy scores reproduce the
   published baselines. A lower proxy score or a small difference should
   be reviewed before spending on full validation.
4. After reviewing the proxy, select `RUN_MODE = "VALIDATE"` and
   `V9_ALLOW_FULL_VALIDATION = True` to score full validation once at
   depth 200 and report depths 100 and 200.
5. Select `RUN_MODE = "FINAL"` separately once validation is complete.
   The default is `V9_FINAL_DEPTH = 100`. The test score bundle and CSV
   appear under `artifacts/V9.0/<run>/final-depth-100/<test-fingerprint>/`.

Full-validation and test score bundles store query IDs, catalog item IDs,
ordered candidate row indices, V5.1 cosine scores, V9.0 relevance scores,
and fusion settings. For example,
`pipelines.v9.rerank_saved(bundle_path, depth=50, cross_weight=.75)`
returns the top-10 catalog row indices using a saved depth prefix on CPU.
The notebook does not automatically advance between benchmark, training,
full validation, or test inference. Compatible disk caches and progress
checkpoints can be reused after a restart.

### V6.3 + V9.0 cached ensemble

From the SageMaker repository root, run the CPU-only validation sweep:

```bash
python -m pipelines.ensemble_v9 --artifacts artifacts --data-dir .
```

Use the dataset directory for `--data-dir` if it differs from the repository
root. The command uses the established V6.3 and V9.0 run directories. It
reads query and product ID fields to reconstruct ground truth and verifies the
selected checkpoint metadata, ordered shortlists, V9.0 score manifest and
published single-model validation results. Missing or incompatible
validation shards stop the experiment. This command never regenerates scores
or calls a model. V6.3's legacy shards carry no independent per-row IDs, so
their alignment is checked against the reconstructed order and reports.

Reports go to `artifacts/diagnostics/v63-v90-ensemble/{report.json,report.md}`.
The JSON includes the full grid and paired counts. The Markdown includes
exploratory ranks, configurations chosen on the seeded selection half and
scored on the held-out half, and extra test scoring estimates. At greater
depths, V6.3 test-prefix reuse requires the same first 100 candidates.

## V6.6 continuation with cached hard negatives

V6.6 keeps the V6.3 Balanced-512 semantic cross-encoder and frozen V5.1
candidates. It starts from the established V6.3 epoch-2 checkpoint and
trains epoch 3 with fresh AdamW, a `5e-6` peak LR, and linear decay after
5% warmup. One listwise cross-entropy loss sees all 16 candidates per query.
It uses six teacher negatives, four V5.1 dense negatives, one BM25 negative,
and four random negatives. The sampler excludes gold and duplicates,
spreads hard negatives across ranked bands, and fills exhausted source quotas
with distinct seeded random products. The report separates the four planned
random negatives per query from random fallback.

1. Sync the notebook and modules to SageMaker. Select
   `EXPERIMENT = "V6.6"`, `RUN_MODE = "BENCHMARK"`, and
   `BERT_DEVICE = "auto"`. Leave both V6.6 approval flags `False` and
   select **Restart Kernel → Run All**. The benchmark checks the pinned
   V6.3 and V8.0 reports and the V8.0 training-only mining manifest,
   candidate order, and score shards. A blocked report names the missing
   or incompatible file and estimates recovery. V6.6 never regenerates
   teacher scores.
2. Review `artifacts/V6.6/latest.json` for the report path, throughput,
   peak GPU memory, cache audit, and projected time through full
   validation. The benchmark performs only short updates and discards
   those weights. Changing the negative allocation requires a new benchmark,
   while retaining the existing V8.0 mining cache. Budget estimates assume
   reusable sentence vectors and report cold-cache costs separately.
3. When approved, set `RUN_MODE = "EXPERIMENT"` and
   `V66_ALLOW_TRAINING = True`. Restart Kernel → Run All. This resumes
   interrupted work with the same cache and stops at `proxy_complete`
   after epoch 3 and evaluation of a fixed 1,024-query proxy.
4. When separately approved, set `RUN_MODE = "VALIDATE"` and
   `V66_ALLOW_FULL_VALIDATION = True`. A single 200-candidate scoring
   pass supplies all four reported depths. The report compares
   V6.6 + V8.0 against V6.3 + V8.0 with both independently selected
   weights and identical fusion settings on the same held-out rows.

5. To generate a submission, explicitly set `RUN_MODE = "FINAL"` after
   `proxy_complete`. Choose `V66_FINAL_DEPTH` from 50, 100, 150, or 200
   (default 100). Full validation is optional. FINAL uses V6.6's selected
   weights and compatible V5.1 retrieval and V6.3 test sentence caches.
   Repeating FINAL with the same settings resumes incomplete shards.

The proxy and full-validation score bundles stay under the V6.6 run
directory. The FINAL report, CSV, and CPU ensemble inputs are written to
`artifacts/V6.6/<run>/final-depth-<depth>/test-<fingerprint>/`.
The bundle contains ordered query IDs, candidate IDs, dense cosine scores,
raw cross-encoder scores, and a manifest binding them to the checkpoint.
`final.json` records whether full validation had been completed.

### V6.3 + V8.0 + V9.0 cached ensemble

Run from the SageMaker project terminal:

```bash
python -m pipelines.ensemble_three --artifacts artifacts --data-dir .
```

This CPU-only sweep checks all three cached validation runs, compares the
individual models and all pairwise combinations, and tests three-model
weights in 0.10 increments. Pairwise weights use 0.05 increments. It
reports exploratory maxima separately from results on the seeded held-out
half. Missing or incompatible validation artifacts stop the run. FINAL
cost estimates count only compatible cached score blocks and never run
inference. Outputs are under `artifacts/diagnostics/v63-v80-v90-ensemble/`.

## Cached V6.3 + V8.0 submissions

The legacy individual FINAL modes saved raw cross-encoder shards, linked
to the test hash and V5.1 order. Both updated FINAL paths additionally
write portable scores and alignment manifests at
\`artifacts/<model>/<run>/final-depth-<depth>/test-<hash>/\`. V6.3 can copy
valid legacy depth-100 prefixes and score just candidates ranked 101–200
for a depth-200 run. Reuse requires matching test hash, checkpoint path,
and ordered V5.1 shortlist. The old shards do not carry historical weight
hashes. New bundles bind the exact checkpoint SHA-256. Existing score shards
remain intact. The updated paths also share resumable dense cosine shards.

In the SageMaker terminal, check the existing caches and planned work:

\`\`\`bash
python -m pipelines.ensemble_submit plan --artifacts artifacts --data-dir .
\`\`\`

To fill missing score pairs, use these notebook setup values and select
**Restart Kernel → Run All** for each model separately:

\`\`\`python
EXPERIMENT = "V6.3"
RUN_MODE = "FINAL"
V63_FINAL_DEPTH = 200
\`\`\`

\`\`\`python
EXPERIMENT = "V8.0"
RUN_MODE = "FINAL"
V8_FINAL_DEPTH = 200
\`\`\`

Keep the same environment and other source-run settings you used for
validation. Inspect the notebook's \`score_bundle\` and \`throughput\` fields.
A budget pause can be resumed with the same settings. FINAL reads the
existing selected checkpoints.

Tune configurations and generate the submissions from the terminal. The
following commands use CPU and do not load model weights:

\`\`\`bash
python -m pipelines.ensemble_submit search --artifacts artifacts --data-dir . \
  --out artifacts/diagnostics/submission-search --count 100

python -m pipelines.ensemble_submit batch \
  --config artifacts/diagnostics/submission-search/configurations.json \
  --bundle "V6.3=\$V63_BUNDLE" --bundle "V8.0=\$V8_BUNDLE" \
  --out artifacts/ensemble-submissions
\`\`\`

Set \`V63_BUNDLE\` and \`V8_BUNDLE\` to the two notebook-reported directories.
Search uses cached full-validation scores. It deduplicates top-ten rankings
and chooses configurations whose top-ten order differs on at least 1% of\nthe seeded selection half, then reports held-out metrics. The full
validation maxima are exploratory. Joint fusion with dense cosines is
available for manual test configurations. Search uses the original rank-post
dense fusion because the legacy validation caches contain dense ranks.

For manual submissions, pass a single JSON configuration to \`--config\`.
For example:

\`\`\`json
{
  "depth": 150,
  "weights": {"V6.3": 0.6, "V8.0": 0.4},
  "dense_weight": 0.25,
  "dense_mode": "rank_post",
  "normalization": "softmax",
  "temperature": 0.5,
  "fusion": "score",
  "rank_constant": 20,
  "adaptive": false
}
\`\`\`

Depth can be any integer from 10 through the largest common cached depth
of the selected models. \`fusion\` accepts \`score\` or \`rrf\`. RRF uses
\`1 / (rank_constant + rank)\`; normalization choices govern score fusion.
\`dense_mode\` accepts \`joint\` to blend dense cosine scores in score mode
or dense ranks in RRF mode, or \`rank_post\` to fuse the combined reranker
rank with the saved V5.1 rank. The dense weight is applied once. Adaptive
fusion scales model weights per query by one plus the standardized top-two
score margin, capped at five, then renormalizes them.

To run batch generation on a Mac, transfer the search
\`configurations.json\` and each model's \`manifest.json\`, \`candidates.npy\`,
\`query_ids.json\`, \`catalog_item_ids.json\`, and all \`dense/*.npy\` and
\`relevance/*.npy\` shards. Keep the environment and pipeline code available.
Older V9.0/V6.6 bundles also need their \`final.json\`. Batch writes each
CSV in its own identifiable directory and records its configuration,
validation metrics, and SHA-256. The summary lists duplicate configurations
without creating duplicate submission files.

## CPU data exploration for exact product identification

Run from the repository root on the Mac in the existing `esci-env`. The
audit uses the four local course files and writes aggregate output to a new
directory. It reads review and catalog text locally and never prints it.

```bash
conda activate esci-env
python -m tools.product_eda run --data-dir . --out artifacts/product-eda/schema
```

For error analysis and actual validation lift, export a compact score bundle
from SageMaker. Create `~/SageMaker/eda-transfer/` and upload
`tools/product_eda.py` into it. The script can import the existing AWS
pipeline code through `PYTHONPATH` without a Git pull. From the project root:

```bash
mkdir -p "$HOME/SageMaker/eda-transfer"
PYTHONPATH="$PWD" python "$HOME/SageMaker/eda-transfer/product_eda.py" export-scores \
  --data-dir . --artifacts artifacts --out "$HOME/SageMaker/eda-transfer/validation.npz"
```

Download the two files below and place them in `artifacts/product-eda-input/`
on the Mac.

| SageMaker path | Local filename | Size |
| --- | --- | --- |
| `~/SageMaker/eda-transfer/validation.npz` | `validation.npz` | Up to about 9.6 MB before compression |
| `artifacts/diagnostics/submission-search/selected-ensemble.json` (or `configurations.json` in the same directory) | `ensemble.json` | A few KB for the selected configuration, larger for the full search |

Use the exact configuration that produced the public score if it differs
from the saved search winner. The report records the configuration actually
evaluated. The exporter checks the model reports, aligned validation candidates
resolved from the frozen V5.1 cache, and the V6.3 and V8.0 validation score
shards. Known score sources are:

- `artifacts/V6.3/69c6632b070bd37c/cross/full-epoch-2/`
- `artifacts/V8.0/ee9ea5647157b721/cross/full-epoch-1/`

The existing diagnostics loader verifies the published validation metrics.
FINAL scores and checkpoints are unnecessary. To run the full local probe:

```bash
python -m tools.product_eda run --data-dir . \
  --scores artifacts/product-eda-input/validation.npz \
  --configuration artifacts/product-eda-input/ensemble.json \
  --out artifacts/product-eda/validation
```

Outputs are `report.json`, `report.md`, `review-temporal.png`, and, with
validation scores, `signal-lift.png`. The temporal audit compares timestamp
coverage and within-query spans across splits, reports category concentration
in aggregate, and measures explicit product-year coverage and compatibility.
Dates in IDs, labels, review-derived candidate dates, and implicit listing
order are excluded from scoring.

The score probes preserve the exact ensemble top ten and fill the rest of a
shortlist of up to 30 using a fixed neural and dense rank vote. They use a
small fusion grid on the original selection half and report paired gains and
losses on the existing held-out half. Catalog frequencies are fit without
query labels. Category paths are descriptive. All probed ranking features
use fields available for test queries and unseen catalog products. A measured
gain supports a reranking experiment. Recovery of products absent from the
top 200 requires a separate candidate-generation experiment.

## V10 · CPU hybrid retrieval

Use the local `esci-env` kernel and start from the project root. Skip the
optional package-install cell. In the setup cell select `EXPERIMENT = "V10"`,
`RUN_MODE = "PREFLIGHT"`, and `BERT_DEVICE = "cpu"`. Run the setup,
experiment execution, and report cells. Preflight verifies the original
validation split, transferred epoch-3 checkpoint and published V5.1
candidate recall. The notebook reads the extracted files under
`artifacts/V5.1/` and `artifacts/V6/`.

Set `RUN_MODE = "EXPERIMENT"` and rerun those same cells to do the full
comparison. V10 uses the existing V0 BM25 formula. Title-weighted BM25
adds three times the title-only score to the score for the other metadata
fields combined. The two weighted RRF sweeps use only ranks. The migrated
test cosine files provide no aligned validation cosines.

The V10 report is under `artifacts/V10/<fingerprint>/report.json`. It
contains selection, held-out, and exploratory full-validation metrics,
paired coverage at the requested depths, and the Hybrid@100/150 versus
Dense@200 comparison. `bm25/` and `title_bm25/` contain atomic candidate
and score batches. The two `*_selected.npz` files contain ordered validation
candidate indices and `alignment.npz` maps rows and catalog positions to
IDs. Run the same setup and execution cells after interruption to reuse
completed lexical batches. Peak process RSS is a cumulative high-water
mark of the current kernel. Restart the kernel before V10 if you want
memory measurements isolated from earlier experiments.

## V11 CPU metadata-aware ranking

Use the local kernel with LightGBM 4.6.0 and its OpenMP runtime. Set
`EXPERIMENT = "V11"`, `BERT_DEVICE = "cpu"`, and `RUN_MODE = "SMOKE"`.
Run the setup, execute, and report cells, skipping the package-install cell.
Restore the missing paths shown by SMOKE under the same `artifacts/` paths
as on AWS. The mining manifest alone is sufficient for locating the original
V8.0 validation candidates. Weights are unnecessary.

Run `EDA` for aggregate input analysis, `EXPERIMENT` for five-fold selection
and held-out evaluation, and `FINAL` after inspecting the report. FINAL only
writes configurations that improved on the archived ensemble on both
partitions. It uses both completed FINAL bundles. Outputs are stored under
`artifacts/V11/`. EXPERIMENT reuses cached feature batches and completed
cross-validation configurations. The first batch records feature-time and
storage projections. The EDA and training-only memory proxy have separate
reports. Memory features are excluded from primary submissions because
standard validation gold products have no eligible training profile.

## V14 temporal reranking on local CPU

From the repository root in `esci-env`, run
`python -m tools.v14_temporal`. The script requires the V11-D report,
validation feature cache, selection/held-out predictions, and the original
frozen V5.1 catalog embeddings. It verifies the recorded dataset and score
digests and reproduces V11-D's held-out predictions. Date targets come from
the original training partition. Training-product estimates are
out-of-fold. Metadata TF-IDF uses only catalog text for vocabulary and IDF.
The nearest-neighbor estimator uses the existing catalog embeddings.

The script stores estimators' catalog predictions, held-out rankings,
and metrics under `artifacts/V14/<fingerprint>/`. Ranker selection uses
three-fold predictions inside the existing selection partition.
A selected improvement must have a positive lower bound on its paired
95% held-out bootstrap interval to produce a separate submission.
That branch requires the existing V11 test feature cache and both FINAL
score bundles. LightGBM uses the existing single-threaded settings.
Run `python -m tools.v14_metadata_proxy` for the separate 3+2 review
metadata-memory stress test.

## V15 probabilistic metadata reranking on local CPU

From the repository root in `esci-env`, run `python -m tools.v15_metadata`.
The CatBoost comparison uses CatBoost 1.2.10 when installed. The other
configurations run with the existing LightGBM environment. Both rankers use
one training thread. The script consumes V11 validation/test feature
batches and V14 temporal profiles and replays V14-B before fitting
new temporal estimators. Candidates remain the frozen V5.1 top 200.

Outputs are under `artifacts/V15/<fingerprint>/`. The report records the
selection and held-out comparisons and the submission paths. V14-D is an
exploratory submission. New variants must improve over V14-B on selection
and show a positive held-out change before submission generation. Completed
validation scores and final raw scores can be reused. For CPU refusion,
read `final-<model>.npy` and `final-alignment.npz`, convert each raw
score row to reciprocal ranks with offset 20, and combine with the
recorded weights before selecting the top ten. Preserve query and
candidate ordering from the alignment file.

Run `python -m tools.v15_metadata_ablation --run artifacts/V15/<fingerprint>`
after V15 to isolate helpful-vote compatibility with the same temporal
features, CPU ranker, candidates, and folds as V15-P.

## V16 product-level metadata memory

From the repository root in `esci-env`, run
`python -m tools.v16_metadata_memory`. The script uses V15 top-10 cached
scores on the original unseen-product holdout. A separate 3+2 review
proxy rebuilds catalog BM25 top-200 using only the two query reviews.
The original five-review neural rankings are inappropriate as the proxy
baseline. Product IDs are disjoint between selection and held-out proxy
queries, duplicate reference reviews are excluded, and half of each proxy
partition has gold memory deliberately withheld as a stress test.

Reports are under `artifacts/V16/<fingerprint>/`. The script locks the
mode and weight on selection products and checks held-out gain, withheld
controls, and original unseen validation before writing a submission.
When that gate passes, it writes final fused scores, candidate indices,
and a separate CSV using the immutable V15 test bundle and ID mapping.

## V17 selective CPU top-500 expansion

From the repository root in `esci-env`, run `python -m tools.v17_expand`.
The script verifies the frozen Dense top-500 against the original top-200,
reuses V15 predictions and compatible V11 lexical features, and keeps
LightGBM single-threaded. Its lightweight ranker scores the full pool with
Dense ranks, BM25, attributes and temporal features. Calibration uses
selection-fold predictions. The selective variants can replace the tenth
V15 result with one expanded candidate while keeping the first nine in order.
The legacy archives do not provide aligned full top-500 cosine scores.

Results, lexical batches, training-fold scores and the lightweight model
are written under `artifacts/V17/<fingerprint>/`. A separate submission is
created only when selection improves and the paired held-out confidence
interval is positive. The V15 submission remains available.

## V19 learned metadata matching

In the local `esci-env`, run `python -m tools.v19_matching` from the
repository root. The script uses the original training partition to make
review-disjoint 3+2 pairs and uses separate products for training,
calibration, selection and proxy evaluation. Candidate calibration uses
a lexical top-200 proxy and the original unseen evaluation uses frozen V17
rankings and existing V15 scores. Five-review comparisons average
balanced subsets. Reports and fitted correction models are under
`artifacts/V19/<fingerprint>/`. The submission gate requires improvement
on selection, the seen proxy and the original unseen held-out set.
To capture verbose logs, redirect stdout and stderr to
`artifacts/V19/execution.log`.

## V20 selective metadata promotion

Run `python -m tools.v20_promotion` in the local `esci-env` from the
repository root. It reuses the V19 matching model and calibration, V17's
held-out top ten, and cached V15/V17/neural scores. The review-disjoint
proxy combines catalog BM25 and word/character TF-IDF. Thresholds are
selected on proxy selection products. The first nine V17 ranks are fixed,
and only a candidate outside the current top ten can replace rank ten.
Proxy estimates and original five-review unseen results are reported
separately under `artifacts/V20/<fingerprint>/`. The experiment preserves
V17 as the submission because a review-disjoint proxy with comparable
neural scores requires additional inference.

## V21 matched neural review-disjoint diagnostics

The local and RunPod entry points are `python -m tools.v21_neural` and
`python -m tools.v21_cpu`. See the [V21 runbook](tools/V21_RUNBOOK.md)
for the dependency manifest, staged commands, privacy boundary and
runtime estimates. V21 uses held-out neural products for the proxy and
keeps a fixed neural fusion as its proxy baseline. V15 and V17's
supervised stages used the original validation labels, so the V21 proxy
does not describe that baseline as an exact V17-D reproduction.

## V22 CPU submissions and historical recovery

Run `python -m tools.v22_recovery` from the repository root in `esci-env`.
V22 uses the imported V21 proxy and existing FINAL caches. V22-B masks
unavailable outer scores consistently across training, validation, and
test. V22-C selects restricted and weighted combinations from proxy
selection folds and uses the frozen V21-C test ranking as its anchor.
Archived V16/V19/V20 policies retain their saved thresholds. Generated
CSV rankings are deduplicated against existing submissions and verified
in official query order. Reports and new submissions are under
`artifacts/V22/<fingerprint>/`.

V22-A is blocked without five-review test query embeddings or a
matching top-500 cosine cache. Archived V9.0 ensembles require V9.0
FINAL score shards aligned to the same candidates. They do not require
re-scoring V6.3 or V8.0 where complete caches already exist.

## V23 cached adaptive fusion

Run `python -m tools.v23_adaptive` from the repository root in `esci-env`.
It reuses V22 match probabilities and recovered rankings, V17-D, and
V21's cached neural scores. No neural encoding or fitting is required.
The outputs are under `artifacts/V23/<fingerprint>/`. Each distinct
submission uses `2022320108_final_V23-<configuration>.csv` with the
original CSV schema. Use the same version-and-configuration suffix for
subsequent experimental submissions. The report records exact duplicates
and score-fusion blockers separately from validation performance.

### V24 candidate disagreement and consensus

Run from the repository root in the existing `esci-env` environment.

```bash
mkdir -p artifacts/V24
python -m tools.v24_consensus > artifacts/V24/execution.log 2>&1
```

V24 uses CPU-only post-processing of the V17/V19/V20/V21/V22/V23
artifacts and the aligned V6.3/V8.0 raw score caches. The script reconstructs
the exact V23-A3 test ranking and asserts ordered equality before writing CSVs.
No cross-encoder scores are filled in beyond depth 200. The matched-proxy selection
partition sets the shared evidence margin, discounts correlated ranking votes,
and estimates the conditional temporal baseline. Reports distinguish the
matched three-review proxy, its reference-masked control, and the original
five-review product-disjoint evaluation. The historical five-review evaluation
has already informed prior experiments.

Each distinct submission is saved under `artifacts/V24/<fingerprint>/` with
its version-specific name. The configuration, checksums, duplicate decisions,
and validation metrics are recorded alongside the CSVs. Earlier submissions
are preserved. V23-A3 has a reported public Recall@10 of 0.77872, and public
scores are excluded from parameter selection.

### V25 mixed Seen/Unseen CPU ranking

From the repository root with `esci-env` active, run:

```bash
mkdir -p artifacts/V25
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.v25_rank >> artifacts/V25/execution.log 2>&1
```

The first run constructs shared features from the aligned V21 proxy and V6.3,
V8.0 and V5.1 score caches. It uses the existing V19 metadata matcher fitted
on original training products and excludes supervised feature sources that
cannot be reconstructed independently on the proxy. Original validation
cosines and cross-encoder scores beyond depth 200 remain missing. The test
baseline uses the exact archived V24-C1 CSV. Historical holdout and matched
proxy comparisons are reported separately.

The runner saves completed variants immediately and reuses the feature cache,
model score caches and completed manifest entries on restart. CatBoost is
required for B2 only. The runner accepts an installed CatBoost or one installed
into `artifacts/V25/deps`. LightGBM and CatBoost both run single-threaded.
See `artifacts/V25/report.json` and `submission-manifest.json` for metrics,
checksums and exact duplicate decisions. No submissions are uploaded.

## Reproduce the final V24-C1 submission

This CPU replay rebuilds V24-C1 from frozen candidate IDs, calibrated match
probabilities, upstream rankings, and model scores. It checks the intermediate
V23-A3 ranking and the SHA-256 of the finished CSV against the archived run.
The score bundle contains no raw reviews, product text, test labels, model
weights, or final V24-C1 predictions. Replay needs no course JSONs, training,
or GPU. It reproduces the submission from cached inference, not from scratch.

1. Activate the project’s `esci-env` as described above.
2. Download the separately distributed `v24-c1-scores.npz` into
   `artifacts/repro/`. A Drive link can be added here after upload.
3. Run `./run.sh` from the checkout. The default output is
   `2022320108_final.csv` in the repository root. An existing output is
   accepted only if it already matches the expected checksum.

Specify paths explicitly with
`./run.sh /path/to/v24-c1-scores.npz /path/to/2022320108_final.csv`.
To prepare the downloadable bundle from the existing artifacts, run
`python -m tools.reproduce_v24 pack artifacts/repro/v24-c1-scores.npz`.
The packer refuses to overwrite an existing bundle.

SHA-256 of the prepared score bundle:
`836b3c0973f53f7dd93f165da29177f641bd68a412052b00d19a4f33775735bc`.

### Rebuild the V24-C1 pipeline from pretrained weights

On a Linux CUDA host with BF16 support, install the project environment
including LightGBM, then supply the original course files and pinned local
BERT/ELECTRA snapshots. The paths default to the repository layout.

```bash
./run_from_scratch.sh --check
./run_from_scratch.sh --output artifacts/scratch-final
```

Use `--data`, `--bert`, and `--electra` to point at input directories on
another volume. Put the scratch output on persistent storage with room
for the checkpoints, raw score shards, and feature caches. If a neural
stage reports a budget pause, rerun with the same output directory and a
larger `--budget-minutes` when needed. CPU stages reuse completed shards
and saved rank scores. The output is written to
`artifacts/scratch-final/2022320108_final.csv` by default.

The rebuild fixes the final configuration selected during development:
frozen V5.1 candidates for V6.3, the saved neural fusion configuration,
V15 R_top10, the V17-D promotion threshold, and the V24-C1 margin. It
rebuilds the models and intermediate rankings used by that configuration
without repeating unrelated ablations or the historical selection sweeps.
The checksummed `./run.sh` cache replay remains the verified path to the
exact submitted CSV. The scratch entry point has not completed a full
CUDA run, and retraining may produce different scores and CSV bytes.
