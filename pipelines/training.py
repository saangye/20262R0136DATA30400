"""Shared V2 and V3 optimization and checkpoint recovery loop."""

import time

from tqdm.auto import tqdm
import numpy as np
import torch

from .common import settings


def train_ranker(data, rows, tokenizer, model, device, signature, checkpoint_path=None,
             smoke=False, *, batch_loss, learning_rate, num_epochs, batch_size,
             smoke_steps, checkpoint_interval, experiment):
    """Train either ranking objective using the original V2/V3 checkpoint format."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    state = {"epoch": 0, "next_batch": 0, "loss_sum": 0.0, "updates": 0,
             "losses": [], "seconds": 0.0}
    if checkpoint_path is not None and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError(f"{experiment} checkpoint settings differ. Move it aside or use another output directory.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        del saved

    def save():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({"signature": signature, "state": state, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()}, temporary)
        temporary.replace(checkpoint_path)

    model.train()
    epochs = 1 if smoke else num_epochs
    for epoch in range(state["epoch"], epochs):
        order = np.random.default_rng(settings.SEED + epoch).permutation(rows)
        batches = (len(order) + batch_size - 1) // batch_size
        limit = min(batches, smoke_steps) if smoke else batches
        for step in tqdm(range(state["next_batch"], limit), desc=f"{experiment} epoch {epoch + 1}",
                         unit="batch"):
            started = time.perf_counter()
            # Seed dropout per batch so an interrupted batch can be replayed.
            torch.manual_seed(settings.SEED + epoch * batches + step)
            selected = order[step * batch_size:(step + 1) * batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(data, selected, tokenizer, model, device)
            if loss is not None:
                value = float(loss.detach().item())
                if not np.isfinite(value):
                    raise ValueError(f"{experiment} loss became non-finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                state["loss_sum"] += value
                state["updates"] += 1
            state["next_batch"] = step + 1
            state["seconds"] += time.perf_counter() - started
            if checkpoint_path is not None and (step + 1) % checkpoint_interval == 0:
                save()

        if not state["updates"]:
            raise ValueError(f"{experiment} did not produce a usable training batch")
        state["losses"].append(state["loss_sum"] / state["updates"])
        state.update(epoch=epoch + 1, next_batch=0, loss_sum=0.0, updates=0)
        if checkpoint_path is not None:
            save()
    model.eval()
    return state
