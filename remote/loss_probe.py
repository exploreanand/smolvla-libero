#!/usr/bin/env python3
"""Compare two checkpoints' training loss on the *same* fixed frames with the *same* noise.

    python loss_probe.py --checkpoints 002600=/path/a latest=/path/b \
        --frames 256 --seed 7 --dataset lerobot/libero --out loss_probe.json

Why the fixing matters: SmolVLA is a flow-matching policy, so its loss depends on a randomly
sampled noise vector and timestep per call. Evaluating two checkpoints on different frames, or on
the same frames with different noise, produces a difference that is mostly sampling noise. We
therefore reseed torch immediately before each checkpoint's pass and iterate the identical
subset in the identical order, so the only thing that differs is the weights.

Exits non-zero on failure and prints a full traceback; the caller is expected to treat a failed
probe as non-fatal.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch


def load_policy(path):
    """Load a SmolVLA checkpoint. Tries the generic loader, then the concrete class."""
    errors = []
    try:
        from lerobot.policies.factory import get_policy_class
        from lerobot.configs.policies import PreTrainedConfig
        cfg = PreTrainedConfig.from_pretrained(path)
        return get_policy_class(cfg.type).from_pretrained(path), cfg
    except Exception as e:  # noqa: BLE001
        errors.append(f"factory route: {type(e).__name__}: {e}")
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        policy = SmolVLAPolicy.from_pretrained(path)
        return policy, policy.config
    except Exception as e:  # noqa: BLE001
        errors.append(f"SmolVLAPolicy route: {type(e).__name__}: {e}")
    raise RuntimeError("could not load policy:\n  " + "\n  ".join(errors))


def load_preprocessor(path, policy_cfg):
    """The training loss is computed on normalised inputs, so the saved preprocessor is required."""
    errors = []
    try:
        from lerobot.processor import PolicyProcessorPipeline
        return PolicyProcessorPipeline.from_pretrained(
            pretrained_name_or_path=str(path), config_filename="policy_preprocessor.json")
    except Exception as e:  # noqa: BLE001
        errors.append(f"PolicyProcessorPipeline: {type(e).__name__}: {e}")
    try:
        from lerobot.policies.factory import make_pre_post_processors
        pre, _ = make_pre_post_processors(policy_cfg, pretrained_path=str(path))
        return pre
    except Exception as e:  # noqa: BLE001
        errors.append(f"make_pre_post_processors: {type(e).__name__}: {e}")
    raise RuntimeError("could not load preprocessor:\n  " + "\n  ".join(errors))


def build_dataset(repo_id, policy_cfg):
    """Dataset with the action-chunk delta timestamps the policy was trained with."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(repo_id)
    fps = meta.fps
    chunk = getattr(policy_cfg, "chunk_size", 50)
    n_obs = getattr(policy_cfg, "n_obs_steps", 1)
    delta = {"action": [i / fps for i in range(chunk)]}
    for key in meta.features:
        if key.startswith("observation.") and n_obs > 1:
            delta[key] = [(i - (n_obs - 1)) / fps for i in range(n_obs)]
    return LeRobotDataset(repo_id, delta_timestamps=delta)


@torch.no_grad()
def mean_loss(policy, preprocessor, dataset, indices, device, seed, batch_size):
    """Mean forward loss over `indices`, with the noise sequence pinned by `seed`."""
    policy.eval().to(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    from torch.utils.data import DataLoader, Subset
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        if preprocessor is not None:
            batch = preprocessor(batch)
        out = policy.forward(batch)
        loss = out[0] if isinstance(out, (tuple, list)) else (
            out["loss"] if isinstance(out, dict) else out)
        bs = len(next(iter(batch.values())))
        total += float(loss) * bs
        n += bs
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="label=path")
    ap.add_argument("--dataset", default="lerobot/libero")
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = [c.split("=", 1) for c in a.checkpoints]
    print(f"device={device} frames={a.frames} seed={a.seed}", flush=True)

    first_policy, first_cfg = load_policy(pairs[0][1])
    dataset = build_dataset(a.dataset, first_cfg)
    print(f"dataset {a.dataset}: {len(dataset)} frames", flush=True)

    # One fixed subset, chosen deterministically and reused for every checkpoint.
    g = torch.Generator().manual_seed(a.seed)
    indices = torch.randperm(len(dataset), generator=g)[: a.frames].tolist()

    results = {}
    for label, path in pairs:
        policy = first_policy if path == pairs[0][1] else load_policy(path)[0]
        cfg = first_cfg if path == pairs[0][1] else policy.config
        pre = load_preprocessor(path, cfg)
        loss = mean_loss(policy, pre, dataset, indices, device, a.seed, a.batch_size)
        results[label] = loss
        print(f"LOSS {label}: {loss:.6f}", flush=True)
        if policy is not first_policy:
            del policy
            torch.cuda.empty_cache()

    labels = [l for l, _ in pairs]
    if len(labels) >= 2:
        older, newer = results[labels[0]], results[labels[-1]]
        delta = newer - older
        rel = 100 * delta / older if older else 0.0
        print(f"\nDELTA {labels[-1]} - {labels[0]} = {delta:+.6f} ({rel:+.2f}%)", flush=True)
        verdict = "LOWER (learning)" if delta < 0 else "NOT LOWER - investigate"
        print(f"VERDICT: {verdict}", flush=True)
        results["_delta"] = delta
        results["_relative_pct"] = rel
        results["_verdict"] = verdict

    results["_config"] = {"frames": a.frames, "seed": a.seed, "dataset": a.dataset,
                          "batch_size": a.batch_size, "device": device,
                          "checkpoints": dict(pairs)}
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("LOSS PROBE FAILED (non-fatal)", flush=True)
        sys.exit(1)
