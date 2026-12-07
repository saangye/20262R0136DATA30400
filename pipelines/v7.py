"""Train and apply a BERT late-interaction model within the V5.1 shortlist."""

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .automation import AutoBudgetReached, auto_cache_array, auto_checkpoint, auto_guard
from .balanced import equal_review_quotas
from .common import settings, write_json
from .v5 import v5_optimizer
from .v6 import choose_negatives


DEPTH = 500
QUERY_LENGTH = 128
PRODUCT_LENGTH = 96
INDEX_BLOCK = 256
SCORE_ROWS = 16
EPOCHS = 2


class LateInteraction(torch.nn.Module):
    def __init__(self, encoder, dimension):
        super().__init__()
        self.encoder = encoder
        self.projection = torch.nn.Linear(encoder.config.hidden_size, dimension, bias=False)

    def encode(self, rows, tokenizer, device, width=None):
        batch = tokenizer.pad({"input_ids": rows}, padding="max_length" if width else True,
                              max_length=width, return_tensors="pt").to(device)
        mask = batch.attention_mask.bool()
        content = mask & (batch.input_ids != tokenizer.cls_token_id) & (batch.input_ids != tokenizer.sep_token_id)
        # A special token represents entirely empty inputs without invalid MaxSim reductions.
        content[:, 0] |= ~content.any(dim=1)
        return F.normalize(self.projection(self.encoder(**batch).last_hidden_state), dim=-1), content


def maxsim(query, query_mask, products, product_mask):
    """Score [rows, query tokens, dim] against [rows, candidates, product tokens, dim]."""
    rows, count, tokens, dim = products.shape
    similarities = torch.bmm(query, products.reshape(rows, count * tokens, dim).transpose(1, 2))
    similarities = similarities.reshape(rows, query.shape[1], count, tokens)
    maxima = similarities.masked_fill(~product_mask[:, None], -2).amax(dim=-1).float()
    return (maxima * query_mask[..., None]).sum(dim=1) / query_mask.sum(dim=1, keepdim=True)


def query_ids(tokenizer, records):
    rows = []
    for start in range(0, len(records), 256):
        texts = [review["text"] for row in records[start:start + 256] for review in row["reviews"]]
        encoded = tokenizer(texts, add_special_tokens=False, truncation=True,
                            max_length=QUERY_LENGTH)["input_ids"]
        for offset in range(0, len(encoded), 5):
            reviews = encoded[offset:offset + 5]
            counts = equal_review_quotas([len(row) for row in reviews], QUERY_LENGTH - 6)
            tokens = [tokenizer.cls_token_id]
            for review, count in zip(reviews, counts):
                tokens.extend(review[:count])
                tokens.append(tokenizer.sep_token_id)
            rows.append(tokens)
    return rows


def product_ids(tokenizer, documents):
    return [ids for start in range(0, len(documents), 256)
            for ids in tokenizer(documents[start:start + 256], truncation=True,
                                 max_length=PRODUCT_LENGTH)["input_ids"]]


def groups_for(candidates, labels, size, seed):
    hard = choose_negatives(candidates, labels, seed)[:, ::2]
    rng = np.random.default_rng(seed + 1)
    groups = np.column_stack((labels, hard, np.zeros((len(labels), 4), dtype=np.int64)))
    for i, row in enumerate(groups):
        seen = set(row[:5])
        for j in range(5, 9):
            item = int(rng.integers(size))
            while item in seen:
                item = int(rng.integers(size))
            seen.add(item)
            groups[i, j] = item
    return groups


def train_step(model, tokenizer, queries, products, groups, optimizer, scheduler, device, bf16, microbatch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    for start in range(0, len(groups), microbatch):
        block = groups[start:start + microbatch]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            q, qm = model.encode(queries[start:start + len(block)], tokenizer, device)
            p, pm = model.encode([products[i] for i in block.ravel()], tokenizer, device)
            scores = maxsim(q, qm, p.reshape(*block.shape, *p.shape[1:]), pm.reshape(*block.shape, -1))
            loss = F.cross_entropy(scores / .07, torch.zeros(len(block), device=device, dtype=torch.long),
                                   reduction="sum") / len(groups)
        loss.backward()
        loss_value += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return loss_value


@torch.inference_mode()
def encode_fixed(model, tokenizer, rows, device, bf16, width):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        return model.encode(rows, tokenizer, device, width)


def index_products(folder, model, tokenizer, products, device, bf16, batch, deadline):
    """Use memory-mapped FP16 shards. A zero padding vector supplies its mask."""
    folder.mkdir(parents=True, exist_ok=True)
    shards = []
    dimension = model.projection.out_features
    for start in tqdm(range(0, len(products), INDEX_BLOCK), desc="V7 product index", unit="shard"):
        auto_guard(deadline)
        rows = products[start:start + INDEX_BLOCK]

        def build():
            parts = []
            for offset in range(0, len(rows), batch):
                auto_guard(deadline)
                vectors, mask = encode_fixed(model, tokenizer, rows[offset:offset + batch], device,
                                             bf16, PRODUCT_LENGTH)
                parts.append((vectors * mask[..., None]).to(torch.float16).cpu().numpy())
            return np.concatenate(parts)

        path = folder / f"{start:06d}.npy"
        def valid(array):
            return array.shape == (len(rows), PRODUCT_LENGTH, dimension) and array.dtype == np.float16

        try:
            shard = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError):
            shard = None
        if shard is None or not valid(shard):
            auto_cache_array(path, build, valid)
            shard = np.load(path, mmap_mode="r", allow_pickle=False)
        shards.append(shard)
    return shards


def gather(shards, indices):
    flat = indices.ravel()
    values = np.empty((len(flat), *shards[0].shape[1:]), dtype=np.float16)
    owners = flat // INDEX_BLOCK
    for owner in np.unique(owners):
        selected = owners == owner
        values[selected] = shards[owner][flat[selected] % INDEX_BLOCK]
    return values.reshape(*indices.shape, *values.shape[1:])


def shortlist_scores(q, qm, candidates, shards, device, deadline, chunk=32):
    scores = np.empty(candidates.shape, dtype=np.float32)
    for start in range(0, candidates.shape[1], chunk):
        auto_guard(deadline)
        items = candidates[:, start:start + chunk]
        p = torch.from_numpy(gather(shards, items)).to(device=device, dtype=q.dtype)
        pm = p.ne(0).any(dim=-1)
        scores[:, start:start + len(items[0])] = maxsim(q, qm, p, pm).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("V7 produced non-finite MaxSim scores")
    return scores


@torch.inference_mode()
def refine(folder, model, tokenizer, queries, candidates, shards, device, bf16, deadline):
    folder.mkdir(parents=True, exist_ok=True)
    blocks = []
    timing_path = folder / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"pairs": 0, "seconds": 0.}
    for start in tqdm(range(0, len(queries), SCORE_ROWS), desc="V7 MaxSim", unit="block"):
        auto_guard(deadline)
        rows = candidates[start:start + SCORE_ROWS]
        expected = np.sort(rows, axis=1)

        def build():
            started = time.monotonic()
            q, qm = encode_fixed(model, tokenizer, queries[start:start + len(rows)], device, bf16, QUERY_LENGTH)
            scores = shortlist_scores(q, qm, rows, shards, device, deadline)
            order = np.argsort(-scores, axis=1, kind="stable")
            timing["pairs"] += rows.size
            timing["seconds"] += time.monotonic() - started
            return np.take_along_axis(rows, order, axis=1).astype(np.int32)

        blocks.append(auto_cache_array(folder / f"{start:06d}.npy", build,
                                       lambda a: a.shape == rows.shape and a.dtype == np.int32
                                       and np.array_equal(np.sort(a, axis=1), expected)))
        write_json(timing_path, timing)
    return np.vstack(blocks)


def coverage(candidates, gold):
    return {f"Recall@{k}": float((candidates[:, :k] == gold[:, None]).any(axis=1).mean())
            for k in (50, 100, 200, 500)}


def quality(metrics):
    return metrics["Recall@100"], metrics["Recall@200"]


def fit(folder, report, publish, model, tokenizer, train, val, products, train_ranks, val_ranks,
        labels, gold, device, bf16, deadline, runtime):
    batch = settings.V6_TRAIN_BATCH
    steps = math.ceil(len(train) / batch)
    optimizer, scheduler = v5_optimizer(model, 2e-5, EPOCHS * steps)
    state = dict(epoch=0, step=0, loss=0., seconds=0., seen=0)
    path = folder / "resume.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state, report["epochs"] = saved["state"], saved["epochs"]
        del saved

    def persist():
        auto_checkpoint(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(), state=state, epochs=report["epochs"]))
        publish()

    try:
        while state["epoch"] < EPOCHS:
            epoch = state["epoch"]
            order = np.random.default_rng(settings.SEED + epoch).permutation(len(train))
            groups = groups_for(train_ranks, labels, len(products), settings.SEED + 100 + epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for step in tqdm(range(state["step"], steps), desc=f"V7 epoch {epoch + 1}"):
                auto_guard(deadline)
                selected = order[step * batch:(step + 1) * batch]
                torch.manual_seed(settings.SEED + epoch * steps + step)
                start = time.monotonic()
                loss = train_step(model, tokenizer, [train[i] for i in selected], products,
                                  groups[selected], optimizer, scheduler, device, bf16, runtime["microbatch"])
                state.update(step=step + 1, loss=state["loss"] + loss * len(selected),
                             seconds=state["seconds"] + time.monotonic() - start,
                             seen=state["seen"] + len(selected))
                if state["step"] % settings.V6_RECOVERY_STEPS == 0:
                    persist()
            optimizer.zero_grad(set_to_none=True)
            persist()
            epoch_folder = folder / f"epoch-{epoch + 1}"
            start = time.monotonic()
            shards = index_products(epoch_folder / "index", model, tokenizer, products, device, bf16,
                                    runtime["encode_batch"], deadline)
            indexed = time.monotonic()
            rankings = refine(epoch_folder / "validation", model, tokenizer, val, val_ranks, shards,
                              device, bf16, deadline)
            timing = json.loads((epoch_folder / "validation" / "timing.json").read_text())
            scoring_seconds = timing["seconds"]
            scoring_rate = timing["pairs"] / scoring_seconds if scoring_seconds else None
            checkpoint = epoch_folder / "model.pt"
            auto_checkpoint(checkpoint, {"model": model.state_dict()})
            report["epochs"].append(dict(epoch=epoch + 1, checkpoint=str(checkpoint),
                                         metrics=coverage(rankings, gold), loss=state["loss"] / state["seen"],
                                         training_seconds=state["seconds"],
                                         train_pairs_per_second=9 * state["seen"] / state["seconds"],
                                         indexing_seconds=indexed - start, scoring_seconds=scoring_seconds,
                                         scoring_pairs_per_second=scoring_rate,
                                         peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
                                         if device.type == "cuda" else None))
            state = dict(epoch=epoch + 1, step=0, loss=0., seconds=0., seen=0)
            persist()
    except AutoBudgetReached:
        persist()
        raise


def benchmark(folder, model, tokenizer, queries, products, groups, candidates, device, bf16, deadline):
    """Warm kernels and optimizer state, then measure a bounded representative sample."""
    micro = settings.V6_TRAIN_BATCH
    encode_batch = settings.V6_SCORE_BATCH
    optimizer, scheduler = v5_optimizer(model, 2e-5, 4)
    cuda = device.type == "cuda"

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def update():
        return train_step(model, tokenizer, queries, products, groups, optimizer, scheduler, device, bf16, micro)

    while True:
        try:
            warm = time.monotonic()
            update()
            synchronize()
            warm_seconds = time.monotonic() - warm
            break
        except torch.cuda.OutOfMemoryError:
            if not cuda or micro == 1:
                raise
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        micro = max(1, micro // 2)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    for _ in range(3):
        auto_guard(deadline)
        update()
    synchronize()
    training_rate = 3 * groups.size / (time.monotonic() - start)
    training_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    del optimizer, scheduler
    model.zero_grad(set_to_none=True)

    dimension = model.projection.out_features
    sample = products[:min(len(products), 512)]
    while True:
        try:
            encode_fixed(model, tokenizer, sample[:encode_batch], device, bf16, PRODUCT_LENGTH)
            synchronize()
            break
        except torch.cuda.OutOfMemoryError:
            if not cuda or encode_batch == 1:
                raise
        torch.cuda.empty_cache()
        encode_batch = max(1, encode_batch // 2)
    start = time.monotonic()
    shards = index_products(folder, model, tokenizer, sample, device, bf16, encode_batch, deadline)
    index_rate = len(sample) / (time.monotonic() - start)
    candidates = candidates[:, :min(len(sample), candidates.shape[1])] % len(sample)
    q, qm = encode_fixed(model, tokenizer, queries, device, bf16, QUERY_LENGTH)
    shortlist_scores(q, qm, candidates[:, :32], shards, device, deadline)
    start = time.monotonic()
    for _ in range(3):
        shortlist_scores(q, qm, candidates, shards, device, deadline)
    return dict(warmup_training_seconds=warm_seconds, training_pairs_per_second=training_rate,
                index_products_per_second=index_rate,
                scoring_pairs_per_second=3 * candidates.size / (time.monotonic() - start),
                training_peak_cuda_bytes=training_peak, microbatch=micro, encode_batch=encode_batch,
                index_bytes_per_epoch=len(products) * PRODUCT_LENGTH * dimension * 2)
