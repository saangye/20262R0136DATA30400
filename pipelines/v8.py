"""ELECTRA cross-encoder experiment with cached multi-source training negatives."""

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .automation import AutoBudgetReached, auto_cache_array, auto_digest
from .balanced import FIELDS
from .bert import bert_device
from .bm25 import build_bm25
from .common import check_course_counts, load_data, settings, validation_split, write_json
from .hard_negatives import bm25_pool, sample_groups
from .semantic_reviews import MAX_TOKENS, SemanticForward, prepare_sentences, split_reviews
from .v3 import BertReranker
from .v6 import compare_depths, load_reranker
from .v51 import V5_SPLIT
from .v62 import DEPTHS, benchmark, fingerprint, frozen_candidates, retrieval_cache, score_cache, train_epochs
from .v63 import REFERENCE, final, frozen_encoder, load_cross, semantic_products


REVISION = "1ae76a97c7e84a4e640876a07453fccd636f0667"
OFFICIAL_WEIGHTS_SHA256 = "ff381b988006468d184eb8c1c090be15553155daa960587e8d86465969f1a0c1"
INFERENCE_DEPTHS = (*DEPTHS, 500)
FINAL_REPORTS = {100: .62850, 200: .65000}


def load_electra(path, device, *, use_sdpa=True):
    from transformers import AutoTokenizer, ElectraConfig, ElectraModel

    torch.manual_seed(settings.SEED)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    config = ElectraConfig.from_pretrained(path, local_files_only=True)
    native_sdpa = use_sdpa and getattr(ElectraModel, "_supports_sdpa", False)
    config._attn_implementation = "sdpa" if native_sdpa else "eager"
    model = ElectraModel(config)
    if (use_sdpa and not native_sdpa and not config.is_decoder
            and getattr(config, "position_embedding_type", "absolute") == "absolute"
            and hasattr(model.encoder.layer[0].attention.self, "transpose_for_scores")):
        from .electra_attention import ElectraEncoderSdpa

        for layer in model.encoder.layer:
            layer.attention.self = ElectraEncoderSdpa(config)
    safe = path / "model.safetensors"
    if safe.exists():
        from safetensors.torch import load_file
        state = load_file(safe)
    else:
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Official discriminator weights contain an electra prefix and an RTD head.
    prefix = "electra."
    if any(key.startswith(prefix) for key in state):
        state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    ignored = {"embeddings.position_ids", "embeddings.token_type_ids"}
    if config.embedding_size == config.hidden_size and not hasattr(model, "embeddings_project"):
        # The released Base weights include a projection that the equal-width encoder never instantiates.
        ignored.update({"embeddings_project.weight", "embeddings_project.bias"})
    model.load_state_dict({key: value for key, value in state.items() if key not in ignored})
    del state
    return tokenizer, BertReranker(model).to(device).eval()


def verify_tokenizer(bert, electra):
    components = ("normalizer", "pre_tokenizer", "model")
    if (not bert.is_fast or not electra.is_fast or bert.get_vocab() != electra.get_vocab()
            or any(json.loads(getattr(bert.backend_tokenizer, x).__getstate__())
                   != json.loads(getattr(electra.backend_tokenizer, x).__getstate__()) for x in components)
            or bert.all_special_ids != electra.all_special_ids
            or bert.padding_side != electra.padding_side
            or bert.build_inputs_with_special_tokens([100], [100])
            != electra.build_inputs_with_special_tokens([100], [100])
            or bert.create_token_type_ids_from_sequences([100], [100])
            != electra.create_token_type_ids_from_sequences([100], [100])):
        raise ValueError("BERT and ELECTRA must agree on WordPiece IDs, normalization, and pair layout")


def reference_rows(report):
    return {row["depth"]: row["Recall@10"] for row in report.get("full_validation", [])
            if row["method"] == "fusion"}


def benchmark_v8(folder, rows, ranks, gold, parts, data, products, base, electra, parent, reference,
                 bert_tokenizer, encoder, device, bf16, counts, prep_total, score_depth, deadline):
    """Time small training-only samples, including real semantic selection and BM25."""
    rng = np.random.default_rng(settings.SEED)
    sample = rng.choice(len(rows), min(16, len(rows)), replace=False)
    b = min(settings.V6_TRAIN_BATCH, len(sample))
    docs = data["documents"]
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        temp = Path(scratch)
        began = time.monotonic()
        sampled_parts = [parts[i] for i in sample]
        features = prepare_sentences(temp / "sentences", sampled_parts, bert_tokenizer, encoder,
                                     device, deadline)
        semantic_rate = max(1, sum(len(r) for row in sampled_parts for r in row)) / (time.monotonic() - began)
        encoder.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        teacher_tokenizer, teacher = load_reranker(base, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        load_cross(parent / "cross", reference, teacher)
        forward = SemanticForward(.25)
        for subset in (features[:1], features):
            n = len(subset)
            scores, mining = score_cache(temp / f"teacher-{n}", subset, ranks[sample[:n]], products,
                                         teacher_tokenizer, teacher, device, bf16,
                                         reference["benchmark"]["v63"]["inference_batch"],
                                         deadline, forward=forward)
        teacher_rate = mining["pairs_per_second"]
        teacher_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        del teacher
        began = time.monotonic()
        bm_tokenizer, _, bm_weights = build_bm25(docs)
        index_seconds = time.monotonic() - began
        began = time.monotonic()
        lexical = bm25_pool(temp / "bm25", [rows[i] for i in sample], docs, ranks.shape[1], deadline,
                            built_index=(bm_tokenizer, bm_weights))
        bm_seconds = (time.monotonic() - began) / len(sample) * len(rows) + index_seconds
        del bm_weights
        groups, _ = sample_groups(ranks[sample[:b]], scores[:b], lexical[:b], gold[sample[:b]],
                                  counts, len(docs), settings.SEED, 0)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        args = (device, bf16, features[:b], groups, products, features[:8], ranks[sample[:8]], deadline)
        options = dict(forward=forward, warmup=True, diagnose=True)
        rates = benchmark(electra, *args, model_loader=load_electra, **options)
        limits = (rates["training_microbatch"], rates["inference_batch"])
        bert_rates = benchmark(base, *args, model_loader=load_reranker, batch_limits=limits, **options)
        if limits != (bert_rates["training_microbatch"], bert_rates["inference_batch"]):
            rates = benchmark(electra, *args, model_loader=load_electra,
                              batch_limits=(bert_rates["training_microbatch"], bert_rates["inference_batch"]),
                              **options)
    inf = rates["inference_pairs_per_second"]
    n_val = data["stats"]["train_queries"] - len(rows)
    n_test = data["stats"]["test_queries"]
    packed_width = min(score_depth, len(docs))
    timings = {
        "semantic_if_uncached": prep_total[0] / semantic_rate,
        "bm25_if_uncached": bm_seconds,
        "teacher_if_uncached": ranks.size / teacher_rate,
        "electra_training": 2 * len(rows) * (1 + sum(counts)) / rates["training_pairs_per_second"],
        "proxy": 2 * min(n_val, 256) * packed_width / inf,
        "full_validation": n_val * packed_width / inf,
    }
    return rates, {
        "experiment_uncached_seconds": sum(timings.values()), "stages_seconds": timings,
        "experiment_if_sentence_vectors_cached_seconds":
            sum(timings.values()) - timings["semantic_if_uncached"],
        "final_pair_scoring_seconds": {str(d): n_test * min(d, len(docs)) / inf for d in INFERENCE_DEPTHS},
        "final_cold_sentence_seconds_estimate": prep_total[0] / max(1, len(rows) + n_val) * n_test / semantic_rate,
        "paired_bert_benchmark": bert_rates,
        "paired_batches_match": all(rates["diagnostics"][phase]["batch_shapes"] ==
                                   bert_rates["diagnostics"][phase]["batch_shapes"]
                                   for phase in ("training", "inference")),
        "teacher_pairs_per_second": teacher_rate, "teacher_peak_cuda_bytes": teacher_peak,
        "semantic_sentences_per_second": semantic_rate,
        "bm25_index_seconds": index_seconds,
        "disk_bytes_estimate": (6 * sum(p.stat().st_size for p in electra.glob("*") if p.is_file())
                                + prep_total[0] * prep_total[1] * 2 + 20 * ranks.size
                                + n_val * packed_width * 4 + n_test * 500 * 4),
    }


def run_v8(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "BENCHMARK", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, BENCHMARK, EXPERIMENT, or FINAL for V8.0")
    device = bert_device(device_setting)
    if mode == "SMOKE":
        return smoke(output_dir, device)
    if mode == "EXPERIMENT" and not settings.V8_ALLOW_TRAINING:
        raise ValueError("Review BENCHMARK and explicitly set V8_ALLOW_TRAINING before EXPERIMENT")
    if tuple(settings.FIELDS) != FIELDS:
        raise ValueError("V8.0 requires the established metadata field order")
    start = time.monotonic()
    deadline = start + settings.V8_BUDGET_MINUTES * 60
    base = Path(checkpoint).expanduser().resolve()
    electra = Path(settings.V8_ELECTRA_DIR).expanduser().resolve()
    counts = tuple(settings.V8_NEGATIVE_COUNTS)
    depth = settings.V8_FINAL_DEPTH
    pool = settings.V8_MINING_DEPTH
    if (len(counts) != 4 or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != 8
            or not 1 <= pool <= 500 or depth not in INFERENCE_DEPTHS or settings.V8_BUDGET_MINUTES <= 0):
        raise ValueError("Set four nonnegative source counts totaling eight, a valid mining depth, and a valid budget")
    if not electra.is_dir():
        raise ValueError("Install the pinned official ELECTRA snapshot at V8_ELECTRA_DIR")
    reference_path = Path(settings.V8_V63_REPORT).expanduser()
    reference = json.loads(reference_path.read_text())
    parent = reference_path.parent
    teacher_checkpoint = parent / "cross" / "best.pt"
    if reference["status"] != "complete" or reference["v7"]["selection"]["generator"] != "V5.1":
        raise ValueError("V8.0 requires the completed V6.3 report with frozen V5.1 candidates")
    print(f"V8.0 {mode}: checking local models, split and caches.", flush=True)
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, val, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if split != reference["split_id"] or (verify_course_sizes and
            (split != V5_SPLIT or settings.SEED != 42 or (len(train), len(val)) != (16000, 4000))):
        raise ValueError("V8.0 requires the original 16,000/4,000 split and seed 42")
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(len(val), min(256, len(val)), replace=False))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    source = json.loads((retriever.parent / "report.json").read_text())
    identity, cache = retrieval_cache(data_dir, output_dir, base, retriever, split, device)
    cfg = reference["configuration"]
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if (proxy_hash != cfg["proxy_hash"] or cfg["bf16"] != bf16 or cfg["prefix_fraction"] != .25
            or fingerprint({"retrieval": identity, "configuration": cfg}) != reference["fingerprint"]
            or settings.V6_TRAIN_BATCH != cfg["effective_query_batch"]):
        raise ValueError("Match V6.3's frozen retriever, proxy, precision, environment and training batch")
    size = len(data["documents"])
    if size < max(settings.TOP_K, sum(counts) + 1):
        raise ValueError("Catalog is too small for V8.0")
    width = min(500, size)
    pool = min(pool, width)
    depths = tuple(sorted({min(width, k) for k in DEPTHS}))
    full_depths = tuple(sorted({min(width, k) for k in (100, 200)}))
    mining_config = dict(version=1, retrieval=identity, teacher=auto_digest(teacher_checkpoint),
                         teacher_run=reference["fingerprint"], precision=bf16, depth=pool,
                         bm25=[settings.K1, settings.B, settings.EPSILON])
    mines = output_dir / "hard_negative_mining" / fingerprint(mining_config)[:16]
    model_files = {p.name: auto_digest(p) for p in electra.iterdir() if p.is_file()
                   and p.suffix in (".bin", ".safetensors", ".json", ".txt")}
    if verify_course_sizes and (model_files.get("pytorch_model.bin") != OFFICIAL_WEIGHTS_SHA256
                                or "model.safetensors" in model_files):
        raise ValueError("V8.0 expects the unmodified official pinned PyTorch ELECTRA weights")
    configuration = dict(benchmark_version=2, electra_attention="sdpa_when_supported", model="google/electra-base-discriminator", revision=REVISION, weights=model_files,
                         max_tokens=MAX_TOKENS, prefix_fraction=.25, epochs=2, seed=settings.SEED,
                         peak_learning_rate=2e-5, counts=counts, proxy_hash=proxy_hash,
                         score_batch=settings.V6_SCORE_BATCH)
    key = fingerprint({"mining": mining_config, "configuration": configuration})
    folder = output_dir / "V8.0" / key[:16]
    cross, path = folder / "cross", folder / "report.json"
    report = json.loads(path.read_text()) if path.is_file() else dict(
        experiment_id="V8.0", fingerprint=key, split_id=split, configuration=configuration,
        v7={"selection": {"generator": "V5.1"}}, epochs=[], training_seconds=0.,
        artifacts={"report": str(path), "resume": str(cross / "resume.pt"), "mining": str(mines)})
    forward = SemanticForward(.25)
    if mode == "FINAL":
        if report.get("status") != "complete":
            raise ValueError("Complete the matching V8.0 EXPERIMENT before FINAL")
        return final(folder, report, data, data_dir, cache, base, retriever, source, device, bf16,
                     width, depth, forward, deadline, start, parent_folder=parent,
                     model_loader=load_electra, inference_base=electra, incremental=True)
    if mode == "BENCHMARK" and "estimate" in report:
        return report
    if report.get("status") == "complete":
        return report
    if mode == "EXPERIMENT" and "estimate" not in report:
        raise ValueError("Run BENCHMARK before approving EXPERIMENT")
    previous = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(mode=mode, status=status, runtime_seconds=previous + time.monotonic() - start)
        write_json(path, report)
        write_json(output_dir / "V8.0" / "latest.json", {"status": status, "report": str(path)})

    try:
        publish()
        training = [data["train"][i] for i in train]
        validation = [data["train"][i] for i in val]
        labels = data["labels"][train]
        needs_training = len(report["epochs"]) < 2
        if needs_training:
            train_ranks = frozen_candidates(cache, "train", training, pool, data, retriever, source,
                                            base, device, deadline)
        bert_tokenizer, encoder = frozen_encoder(base, retriever, source, device)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(electra, local_files_only=True, use_fast=True)
        verify_tokenizer(bert_tokenizer, tokenizer)
        products = semantic_products(cache, bert_tokenizer, encoder, data, device)
        if mode == "BENCHMARK":
            train_parts, val_parts = split_reviews(training), split_reviews(validation)
            sentences = sum(len(r) for batches in (train_parts, val_parts) for row in batches for r in row)
            rates, estimate = benchmark_v8(
                folder, training, train_ranks, labels, train_parts, data, products, base, electra, parent,
                reference, bert_tokenizer, encoder, device, bf16, counts,
                (sentences, encoder.config.hidden_size), max(full_depths), deadline)
            estimate["warnings"] = []
            if estimate["experiment_uncached_seconds"] > 4 * 3600:
                estimate["warnings"].append("Cold-cache EXPERIMENT estimate exceeds four hours")
            if estimate["disk_bytes_estimate"] > shutil.disk_usage(folder).free:
                estimate["warnings"].append("Conservative disk estimate exceeds free storage")
            report.update(benchmark={"v63": rates}, estimate=estimate)
            publish("benchmark_complete")
            return report

        val_ranks = frozen_candidates(cache, "validation", validation, max(full_depths), data, retriever, source,
                                      base, device, deadline)
        val_features = prepare_sentences(folder / "sentences" / "validation", split_reviews(validation),
                                         bert_tokenizer, encoder, device, deadline,
                                         reuse_from=parent / "sentences" / "validation")
        if needs_training:
            train_features = prepare_sentences(folder / "sentences" / "train", split_reviews(training),
                                               bert_tokenizer, encoder, device, deadline,
                                               reuse_from=parent / "sentences" / "train")
        del encoder
        runtime = report["benchmark"]["v63"]
        if needs_training:
            mines.mkdir(parents=True, exist_ok=True)
            cached_dense = auto_cache_array(mines / "dense_candidates.npy", lambda: train_ranks.astype(np.int32),
                                            lambda x: np.array_equal(x, train_ranks))
            dense_hash = hashlib.sha256(cached_dense.tobytes()).hexdigest()
            teacher_cache = mines / f"teacher-scores-{dense_hash[:16]}"
            write_json(mines / "manifest.json", {
                "configuration": mining_config, "rows": len(train), "scope": "training only; catalog row indices",
                "dense_sha256_int32": dense_hash, "dense_candidates": "dense_candidates.npy",
                "teacher_scores": teacher_cache.name, "bm25_candidates": "bm25",
            })
            teacher_tokenizer, teacher = load_reranker(base, device)
            load_cross(parent / "cross", reference, teacher)
            mined, timing = score_cache(teacher_cache, train_features, cached_dense, products,
                                        teacher_tokenizer, teacher, device, bf16,
                                        reference["benchmark"]["v63"]["inference_batch"], deadline,
                                        forward=forward)
            del teacher
            lexical = bm25_pool(mines / "bm25", training, data["documents"], pool, deadline)
            report["teacher_mining_throughput"] = timing
            tokenizer, model = load_electra(electra, device)

            def groups(epoch):
                array, stats = sample_groups(cached_dense, mined, lexical, labels, counts, size, settings.SEED, epoch)
                report.setdefault("negative_sampling", {})[str(epoch + 1)] = stats
                return array

            train_epochs(labels, cached_dense, train_features, products, [val_features[i] for i in proxy],
                         val_ranks[proxy, :max(depths)], data["labels"][val][proxy], depths, tokenizer,
                         model, device, bf16, runtime, cross, key, report, deadline, publish, forward=forward,
                         stage="V8.0", build_groups=groups)
            del train_features
        else:
            tokenizer, model = load_electra(electra, device)
        load_cross(cross, report, model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scores, timing = score_cache(cross / f"full-epoch-{report['best_epoch']}", val_features,
                                     val_ranks[:, :max(full_depths)], products, tokenizer, model, device,
                                     bf16, runtime["inference_batch"], deadline, forward=forward)
        report["full_validation"] = compare_depths(val_ranks, scores, data["labels"][val], size, full_depths)
        report["full_validation_throughput"] = timing
        report["full_validation_peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        prior_65 = output_dir / "V6.5" / "latest.json"
        v65 = {}
        if prior_65.is_file():
            location = Path(json.loads(prior_65.read_text())["report"])
            if not location.is_file():
                location = output_dir / "V6.5" / location.parent.name / location.name
            if location.is_file():
                comparison = json.loads(location.read_text())
                if comparison.get("split_id") == split:
                    v65 = reference_rows(comparison)
        report["comparison"] = {
            str(row["depth"]): {"V8.0": row["Recall@10"], "V6.2": REFERENCE.get(row["depth"]),
                               "V6.3": reference_rows(reference).get(row["depth"], FINAL_REPORTS.get(row["depth"])),
                               "V6.5": v65.get(row["depth"])}
            for row in report["full_validation"] if row["method"] == "fusion"
        }
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def smoke(output_dir, device):
    from transformers import BertTokenizerFast, ElectraConfig, ElectraForPreTraining
    from .v5 import v5_optimizer
    from .v62 import training_step

    torch.manual_seed(42)
    labels = np.array([0, 8])
    dense = np.tile(np.array([0, 2, 1, 3, 4, 5, 6, 7]), (2, 1))
    scores = np.tile(np.array([1., 4., 2., 8., 7., 6., 5., 3.]), (2, 1))
    lexical = np.tile(np.arange(11), (2, 1))
    groups, stats = sample_groups(dense, scores, lexical, labels, (4, 2, 1, 1), 11, 42, 0)
    assert groups[0, 1:5].tolist() == [3, 4, 5, 6]
    assert np.all(groups[:, 0] == labels) and all(len(set(row)) == 9 for row in groups)
    assert np.array_equal(groups, sample_groups(dense, scores, lexical, labels, (4, 2, 1, 1), 11, 42, 0)[0])
    _, fallback = sample_groups(dense[:, :2], scores[:, :2], lexical[:, :1], labels, (4, 2, 1, 1), 11, 42, 0)
    assert fallback["queries_with_fallback"] == len(labels)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        words = "[PAD] [UNK] [CLS] [SEP] [MASK] sample fit useful ."
        vocab = folder / "vocab.txt"
        vocab.write_text("\n".join(words.split()) + "\n")
        bert = BertTokenizerFast(vocab_file=str(vocab))
        bert.save_pretrained(folder)
        config = ElectraConfig(vocab_size=len(words.split()), embedding_size=16, hidden_size=16,
                               num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
        pretrained = ElectraForPreTraining(config)
        config.save_pretrained(folder)
        weights = pretrained.state_dict()
        weights["electra.embeddings_project.weight"] = torch.eye(config.hidden_size)
        weights["electra.embeddings_project.bias"] = torch.zeros(config.hidden_size)
        torch.save(weights, folder / "pytorch_model.bin")
        tokenizer, model = load_electra(folder, device)
        verify_tokenizer(bert, tokenizer)
        from .balanced import tokenize_products

        pieces = np.asarray(tokenizer("sample fit useful ." * 100, add_special_tokens=False,
                                     verbose=False)["input_ids"], dtype=np.int32)
        reviews = [[pieces[:len(pieces) // 2], pieces[len(pieces) // 2:]] for _ in range(5)]
        features = (reviews, [pieces] * 5, np.arange(0, 11, 2), np.tile([.1, .9], 5).reshape(10, 1))
        product_rows = tokenize_products(tokenizer, [["sample", "useful", "", ""]] * 11)
        products = [(row, np.array([1.])) for row in product_rows]
        forward = SemanticForward(.25)
        packed = forward.collate([features], products[:1], tokenizer, device)
        assert packed["attention_mask"].sum().item() == 512
        assert (packed["input_ids"] == tokenizer.sep_token_id).sum().item() == 6
        optimizer, scheduler = v5_optimizer(model, 2e-5, 1)
        loss = training_step([features] * 2, groups, products, tokenizer, model, device, False,
                             optimizer, scheduler, 1, forward=forward)
    report = dict(experiment_id="V8.0", mode="SMOKE", status="complete", synthetic_only=True,
                  training_loss=loss, sequence_tokens=512, negative_sampling=stats)
    write_json(output_dir / "V8.0" / "smoke.json", report)
    return report
