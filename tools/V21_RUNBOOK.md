# V21 RunPod and local execution

Use a persistent volume mounted at `/workspace`, or change `V21_WORKSPACE`.
Complete the Git commit and push of the code before cloning. Keep course
data private and use the existing approved repository.

## Local preparation

```bash
conda activate esci-env
python -m tools.v21_neural prepare
```

Review `artifacts/V21/transfer-input.json`. Restore the two exact
`cross/best.pt` files from SageMaker and the pinned ELECTRA base snapshot
before packing. The cross-encoder SHA-256 values are pinned to the final
inference manifests. V6.3 is epoch 2 and V8.0 is epoch 1. The pack command
includes local base snapshots, not any datasets or test caches.
If downloading the two pinned base snapshots directly on RunPod, manually
transfer only the retriever, catalog vectors, and the two cross-encoder
report/weight pairs, preserving their relative paths.

```bash
python -m tools.v21_neural pack-input artifacts/V21/v21-input.zip
```

## RunPod

Choose a CUDA image whose host driver supports the CUDA 12.4 PyTorch build,
or use its working CUDA Torch build. Run the smoke benchmark before
committing compute. The full run enforces a fixed batch, GPU configuration
and input identity for resume.

```bash
export V21_WORKSPACE=/workspace
git clone https://github.com/saangye/20262R0136DATA30400.git "$V21_WORKSPACE/20262R0136DATA30400"
cd "$V21_WORKSPACE/20262R0136DATA30400"
git pull --ff-only
python3 -m venv "$V21_WORKSPACE/v21-env"
source "$V21_WORKSPACE/v21-env/bin/activate"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.26.4 scipy scikit-learn tqdm transformers==4.41.0 safetensors
python -m tools.v21_neural unpack-input "$V21_WORKSPACE/v21-input.zip"
python -m tools.v21_neural smoke --batch 32
python -m tools.v21_neural infer --batch 32
# Resume using the same command, hardware class and settings.
python -m tools.v21_neural infer --batch 32
python -m tools.v21_neural export "$V21_WORKSPACE/v21-results.zip"
```

Download `v21-results.zip` before terminating the pod. It contains
`proxy.json`, `inference.json`, `summary.json`, `execution.log`,
`checksums.json` and 63 score shards. It includes no review text, data files,
or model weights. Dense scores and IDs extend to 500. V6.3 and V8.0 scores
extend to 200. Temporary sentence vectors stay on the pod. Two models
score 800,000 pairs in total. An earlier AWS measurement of roughly 280
pairs/s would imply roughly 48 minutes for cross-encoder scoring alone
at that same throughput. Use the measured RunPod smoke rate for planning.

## Local CPU after transfer

```bash
conda activate esci-env
python -m tools.v21_neural import "$HOME/Downloads/v21-results.zip"
python -m tools.v21_cpu
```

The import verifies every member and refuses to overwrite differing files.
The CPU stage verifies local dataset and proxy digests again. The resulting
report compares matched conditions and audits signed transfer on genuine
unseen products outside the proxy cohort. It is diagnostic-only because
the proxy has a fixed neural baseline and does not establish an exact
V17-D improvement. The code does not write a submission on that evidence.
