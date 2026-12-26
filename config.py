# Encoder + expander architecture
MODEL_CONFIG = {
    "encoder_channels": (64, 128, 256),   # representation y: 256-d
    "expander_hidden":  512,
    "expander_out":     512,              # embedding z: 512-d (where the loss is computed)
}

# VICReg pretraining
TRAIN_CONFIG = {
    "batch_size":  256,
    "epochs":      10,
    "lr":          3e-4,
    "num_workers": 2,      # augmentations run on CPU: 0 makes Colab much slower
}

# VICReg loss coefficients (paper defaults, section 4.2)
LOSS_CONFIG = {
    "lam":   25.0,   # invariance
    "mu":    25.0,   # variance
    "nu":    1.0,    # covariance
    "gamma": 1.0,    # target std
    "eps":   1e-4,
}

# Linear probe (frozen encoder, linear classifier trained on precomputed features)
PROBE_CONFIG = {
    "batch_size": 512,
    "epochs":     50,
    "lr":         1e-3,
}

# Ablation runs: (name, use_var, use_cov)
ABLATIONS = [
    ("vicreg_full",   True,  True),
    ("no_variance",   False, True),
    ("no_covariance", True,  False),
]

DEFAULT_SEED    = 0
RESULTS_DIR     = "results"       # JSON logs + figures
CHECKPOINT_DIR  = "checkpoints"   # encoder/expander weights (not versioned)
