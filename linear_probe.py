"""
Linear probe: do the learned representations contain useful information?

The encoder (and expander) are frozen. We extract features for the 50k CIFAR-10
train images and the 10k test images (no augmentation), then train a single
linear layer on the train features and report test accuracy.

Probed for each pretrained config, plus a randomly initialised (untrained)
network as a baseline: a pretrained encoder is only useful if it beats it.
Both the representation y (encoder output) and the embedding z (expander
output) are probed.

Usage (after train_vicreg.py):
    python linear_probe.py                   # seed 0
    python linear_probe.py --seeds 0 1 2
"""

import argparse
import json
import os

import torch
import torch.nn as nn

from config import MODEL_CONFIG, PROBE_CONFIG, TRAIN_CONFIG, ABLATIONS, DEFAULT_SEED, RESULTS_DIR, CHECKPOINT_DIR
from dataset import get_probe_loaders
from model import Encoder, Expander
from train_vicreg import set_seed


def build_networks(seed, device, checkpoint=None):
    set_seed(seed)
    encoder  = Encoder(channels=MODEL_CONFIG["encoder_channels"])
    expander = Expander(encoder.out_dim, MODEL_CONFIG["expander_hidden"], MODEL_CONFIG["expander_out"])
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        encoder.load_state_dict(state["encoder"])
        expander.load_state_dict(state["expander"])
    return encoder.to(device).eval(), expander.to(device).eval()


@torch.no_grad()
def extract(loader, encoder, expander, device):
    ys, zs, labels = [], [], []
    for images, targets in loader:
        y = encoder(images.to(device))
        ys.append(y.cpu())
        zs.append(expander(y).cpu())
        labels.append(targets)
    return torch.cat(ys), torch.cat(zs), torch.cat(labels)


def train_linear(x_train, y_train, x_test, y_test, device, seed):
    """Standardize features (train statistics), train a linear classifier, return accuracies."""
    mean, std = x_train.mean(dim=0), x_train.std(dim=0) + 1e-6
    x_train, x_test = ((x_train - mean) / std).to(device), ((x_test - mean) / std).to(device)
    y_train, y_test = y_train.to(device), y_test.to(device)

    set_seed(seed)
    clf = nn.Linear(x_train.shape[1], 10).to(device)
    optimizer = torch.optim.Adam(clf.parameters(), lr=PROBE_CONFIG["lr"])
    loss_fn = nn.CrossEntropyLoss()
    bs = PROBE_CONFIG["batch_size"]

    for _ in range(PROBE_CONFIG["epochs"]):
        perm = torch.randperm(len(x_train), device=device)
        for i in range(0, len(x_train), bs):
            idx = perm[i:i + bs]
            loss = loss_fn(clf(x_train[idx]), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        train_acc = (clf(x_train).argmax(1) == y_train).float().mean().item()
        test_acc  = (clf(x_test).argmax(1) == y_test).float().mean().item()
    return {"train_acc": train_acc, "test_acc": test_acc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[DEFAULT_SEED])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = get_probe_loaders(batch_size=PROBE_CONFIG["batch_size"],
                                                  num_workers=TRAIN_CONFIG["num_workers"])

    for seed in args.seeds:
        candidates = {"random_init": None}
        for name, _, _ in ABLATIONS:
            path = os.path.join(CHECKPOINT_DIR, f"{name}_seed{seed}.pth")
            if os.path.exists(path):
                candidates[name] = path
            else:
                print(f"[skip] {path} not found (run train_vicreg.py first)")

        results = {"seed": seed, "probe": PROBE_CONFIG, "models": {}}
        for name, checkpoint in candidates.items():
            encoder, expander = build_networks(seed, device, checkpoint)
            y_tr, z_tr, lab_tr = extract(train_loader, encoder, expander, device)
            y_te, z_te, lab_te = extract(test_loader, encoder, expander, device)
            results["models"][name] = {
                "y": train_linear(y_tr, lab_tr, y_te, lab_te, device, seed),
                "z": train_linear(z_tr, lab_tr, z_te, lab_te, device, seed),
            }
            r = results["models"][name]
            print(f"[probe seed={seed}] {name:14s} test acc: y={100 * r['y']['test_acc']:.2f} %  "
                  f"z={100 * r['z']['test_acc']:.2f} %")

        with open(os.path.join(RESULTS_DIR, f"probe_seed{seed}.json"), "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
