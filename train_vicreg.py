"""
VICReg pretraining, with an ablation mode to measure the effect of the
variance and covariance terms on representation collapse.

Both branches share the same encoder + expander (Siamese, shared weights) and
are trained by plain backprop: no stop-gradient, no momentum encoder.

For each config, every epoch logs the train/val loss and collapse diagnostics
(std, mean |correlation|, effective rank) of the representation y and the
embedding z on the val split. Logs go to results/, final weights to checkpoints/.

Usage:
    python train_vicreg.py                       # the 3 ablation configs, seed 0
    python train_vicreg.py --seeds 0 1 2         # several seeds
    python train_vicreg.py --configs vicreg_full --epochs 5
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from config import (MODEL_CONFIG, TRAIN_CONFIG, LOSS_CONFIG, ABLATIONS,
                    DEFAULT_SEED, RESULTS_DIR, CHECKPOINT_DIR)
from dataset import get_pretrain_loaders
from diagnostics import all_diagnostics
from model import Encoder, Expander
from vicreg_loss import vicreg_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(loader, encoder, expander, optimizer, loss_cfg, use_var, use_cov, device):
    encoder.train()
    expander.train()
    total_loss, n = 0.0, 0
    for (view_a, view_b), _ in loader:
        view_a, view_b = view_a.to(device), view_b.to(device)
        z_a = expander(encoder(view_a))
        z_b = expander(encoder(view_b))
        loss = vicreg_loss(z_a, z_b, use_var=use_var, use_cov=use_cov, **loss_cfg)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n += 1
    return total_loss / n


@torch.no_grad()
def evaluate(loader, encoder, expander, loss_cfg, use_var, use_cov, device):
    """Val loss (batch average) + collapse diagnostics on the whole val split (view a)."""
    encoder.eval()
    expander.eval()
    total_loss, n = 0.0, 0
    ys, zs = [], []
    for (view_a, view_b), _ in loader:
        view_a, view_b = view_a.to(device), view_b.to(device)
        y_a = encoder(view_a)
        z_a = expander(y_a)
        z_b = expander(encoder(view_b))
        total_loss += vicreg_loss(z_a, z_b, use_var=use_var, use_cov=use_cov, **loss_cfg).item()
        n += 1
        ys.append(y_a.cpu())
        zs.append(z_a.cpu())

    return {
        "loss": total_loss / n,
        "y": all_diagnostics(torch.cat(ys)),
        "z": all_diagnostics(torch.cat(zs)),
    }


def train(config_name, use_var, use_cov, seed, epochs,
          model_cfg=MODEL_CONFIG, train_cfg=TRAIN_CONFIG, loss_cfg=LOSS_CONFIG):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder  = Encoder(channels=model_cfg["encoder_channels"]).to(device)
    expander = Expander(encoder.out_dim, model_cfg["expander_hidden"], model_cfg["expander_out"]).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(expander.parameters()), lr=train_cfg["lr"])

    train_loader, val_loader = get_pretrain_loaders(batch_size=train_cfg["batch_size"],
                                                    num_workers=train_cfg["num_workers"])

    log = {"config": config_name, "use_var": use_var, "use_cov": use_cov,
           "seed": seed, "epochs": []}

    for epoch in range(epochs):
        train_loss = train_one_epoch(train_loader, encoder, expander, optimizer,
                                     loss_cfg, use_var, use_cov, device)
        val = evaluate(val_loader, encoder, expander, loss_cfg, use_var, use_cov, device)
        log["epochs"].append({"epoch": epoch, "train_loss": train_loss, "val": val})

        print(f"[{config_name} seed={seed}] epoch {epoch:3d} | "
              f"train loss={train_loss:8.3f} | val loss={val['loss']:8.3f} | "
              f"z: std={val['z']['std']:.3f} corr={val['z']['mean_corr']:.3f} "
              f"rank={val['z']['eff_rank']:6.1f} | "
              f"y: std={val['y']['std']:.3f} rank={val['y']['eff_rank']:6.1f}")

    # Final-epoch weights for every config (needed to linear-probe the ablations too)
    tag = f"{config_name}_seed{seed}"
    torch.save({"encoder": encoder.state_dict(), "expander": expander.state_dict()},
               os.path.join(CHECKPOINT_DIR, f"{tag}.pth"))
    with open(os.path.join(RESULTS_DIR, f"train_{tag}.json"), "w") as f:
        json.dump(log, f, indent=1)
    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=[name for name, _, _ in ABLATIONS])
    parser.add_argument("--seeds", nargs="+", type=int, default=[DEFAULT_SEED])
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ablations = {name: (use_var, use_cov) for name, use_var, use_cov in ABLATIONS}

    summary = []
    for seed in args.seeds:
        for name in args.configs:
            use_var, use_cov = ablations[name]
            log = train(name, use_var, use_cov, seed, args.epochs)
            summary.append((name, seed, log["epochs"][-1]["val"]))

    print("\nFinal val diagnostics (embedding z):")
    for name, seed, val in summary:
        z = val["z"]
        print(f"  {name:14s} seed={seed}: std={z['std']:.4f}  "
              f"mean|corr|={z['mean_corr']:.3f}  eff_rank={z['eff_rank']:.1f}")


if __name__ == "__main__":
    main()
