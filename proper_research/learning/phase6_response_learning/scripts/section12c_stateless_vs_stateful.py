"""Phase 6, Section 12c -- stateless vs. state-aware predictors on the
continuation-sequence data (Section 12b).

Trains ONLY on the two config-37 continuation sequences (both branches,
16 step-examples total -- genuinely small, kept deliberately simple per
direct instruction: "compare two simple predictors", not a new
architecture search). Evaluates on held-out sequences the training never
saw: the second bistable neighbor (within-branch AND a genuine
branch-transition event) and two ordinary, non-bifurcating sequences
(routine-motion check).

Predictors:
  A. stateless -- magnet position/orientation/insertion at t+1 only.
  B. state-aware (tip) -- same inputs, plus the CURRENT observed tip
     position at t.
  C. state-aware (tip + tangent) -- only built if B still confuses
     branches; adds a current tip-tangent direction.
  D. diagnostic-only (full shape) -- current full node-position shape
     instead of just tip; explicitly NOT available on real hardware,
     reported separately as an upper-bound check, never as a deployable
     option.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from proper_research.learning.phase5d_structured_prediction.models.structured_predictor import Normalizer

OUT_DIR = Path("proper_research/learning/runs/phase6_response_learning")
L_FIXED_MM = 47.5
SEEDS = [0, 1, 2]
HIDDEN_DIM = 12  # deliberately small given ~16 training examples


class _SmallMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def tangent_from_nodes(nodes_m):
    nodes = np.asarray(nodes_m)
    return (nodes[-1] - nodes[-2]) / (np.linalg.norm(nodes[-1] - nodes[-2]) + 1e-12)


def featurize_next(state_next, extra=None):
    base = np.concatenate([
        np.asarray(state_next["magnet_position_base_m"]) * 1000.0,
        np.asarray(state_next["magnet_dipole_direction_base"]),
        [L_FIXED_MM],
    ])
    if extra is not None:
        base = np.concatenate([base, extra])
    return base


def build_examples(seq, variant):
    """variant: 'A' (stateless), 'B' (tip), 'C' (tip+tangent), 'D' (full shape)."""
    states = seq["states"]
    X, Y = [], []
    for k in range(len(states) - 1):
        s_cur, s_next = states[k], states[k + 1]
        tip_cur_mm = np.asarray(s_cur["tip_position_base_m"]) * 1000.0
        if variant == "A":
            extra = None
        elif variant == "B":
            extra = tip_cur_mm
        elif variant == "C":
            tangent_cur = tangent_from_nodes(s_cur["node_positions_base_m"])
            extra = np.concatenate([tip_cur_mm, tangent_cur])
        elif variant == "D":
            shape_cur_mm = np.asarray(s_cur["node_positions_base_m"]).reshape(-1) * 1000.0
            extra = shape_cur_mm
        else:
            raise ValueError(variant)
        X.append(featurize_next(s_next, extra))
        Y.append(np.asarray(s_next["tip_position_base_m"]) * 1000.0)
    return np.array(X), np.array(Y)


def train_one(seed, X_train, Y_train, hidden_dim=HIDDEN_DIM, max_epochs=4000, patience=400):
    torch.manual_seed(seed)
    in_norm = Normalizer.fit(X_train)
    out_norm = Normalizer.fit(Y_train)
    net = _SmallMLP(X_train.shape[1], hidden_dim, Y_train.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-3)  # weight decay: small-data regularization
    Xt = torch.as_tensor(in_norm.transform(X_train), dtype=torch.float32)
    Yt = torch.as_tensor(out_norm.transform(Y_train), dtype=torch.float32)
    # with so few points, use train-loss itself (no separate val split) for early stop,
    # since this is explicitly a "simple predictor" comparison, not a generalization study
    # within this step -- generalization is assessed via the held-out SEQUENCES instead.
    best_loss, best_state, bad = float("inf"), None, 0
    for epoch in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss = torch.mean((net(Xt) - Yt) ** 2)
        loss.backward()
        opt.step()
        l = float(loss.item())
        if l < best_loss - 1e-9:
            best_loss, best_state, bad = l, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad > patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X_raw):
        with torch.no_grad():
            Xn = torch.as_tensor(in_norm.transform(X_raw), dtype=torch.float32)
            pred_n = net(Xn).numpy()
        return pred_n * out_norm.std + out_norm.mean
    return predict


def eval_predict(predict_fn, seq, variant):
    X, Y_true = build_examples(seq, variant)
    pred = predict_fn(X)
    err = np.linalg.norm(pred - Y_true, axis=1)
    return pred, Y_true, err


def main():
    data = json.load(open(OUT_DIR / "section12b_continuation_sequences.json"))
    seqs = data["sequences"]

    train_seqs = [seqs["config37_branch1_train"], seqs["config37_branch2_train"]]

    results = {"variants": {}}
    for variant in ["A", "B", "D"]:
        X_train = np.concatenate([build_examples(s, variant)[0] for s in train_seqs], axis=0)
        Y_train = np.concatenate([build_examples(s, variant)[1] for s in train_seqs], axis=0)

        variant_result = {"n_train": len(X_train), "seeds": []}
        for seed in SEEDS:
            predict_fn = train_one(seed, X_train, Y_train)

            seed_result = {"seed": seed}
            # training fit (sanity only)
            for name in ["config37_branch1_train", "config37_branch2_train"]:
                _, _, err = eval_predict(predict_fn, seqs[name], variant)
                seed_result[f"trainfit_{name}"] = {"mean_mm": float(err.mean()), "per_step_mm": err.tolist()}

            # held-out: ordinary (routine motion)
            for name in ["ordinary_config0", "ordinary_config10"]:
                _, _, err = eval_predict(predict_fn, seqs[name], variant)
                seed_result[f"heldout_{name}"] = {"mean_mm": float(err.mean()), "per_step_mm": err.tolist()}

            # held-out neighbor: states[0] (input) has the two branches genuinely separate
            # (47.68mm apart); states[1] onward (the TRUE outcome) are identical for both --
            # a real merge/transition happens on the very first step here (Section 12b found
            # this empirically; it is not assumed).
            #   Y[0] = states[0]->states[1]: THE TRANSITION ITSELF -- conditioned on two
            #     distinct current states (one per branch), does the model correctly predict
            #     they both converge to the SAME next point?
            #   Y[1:] = states[1]->states[2], etc.: both "branch"-labeled sequences now share
            #     an identical current state, so this is an ordinary (no longer
            #     branch-ambiguous) held-out continuation check at the new configuration.
            pred_b1, true_b1, err_b1 = eval_predict(predict_fn, seqs["neighbor_branch1_heldout"], variant)
            pred_b2, true_b2, err_b2 = eval_predict(predict_fn, seqs["neighbor_branch2_heldout"], variant)
            seed_result["heldout_neighbor_TRANSITION_event"] = {
                "branch1_err_mm": float(err_b1[0]), "branch2_err_mm": float(err_b2[0]),
                "predicted_branch1_minus_branch2_mm": float(np.linalg.norm(pred_b1[0] - pred_b2[0])),
                "true_branch1_minus_branch2_mm": float(np.linalg.norm(true_b1[0] - true_b2[0])),
            }
            seed_result["heldout_neighbor_postmerge_ordinary_continuation"] = {
                "branch1_mean_mm": float(err_b1[1:].mean()), "branch2_mean_mm": float(err_b2[1:].mean()),
            }
            variant_result["seeds"].append(seed_result)
        results["variants"][variant] = variant_result
        print(f"=== variant {variant} (n_train={len(X_train)}) ===")
        for sr in variant_result["seeds"]:
            tr = sr["heldout_neighbor_TRANSITION_event"]
            print(f"  seed {sr['seed']}: TRANSITION b1_err={tr['branch1_err_mm']:.2f}mm b2_err={tr['branch2_err_mm']:.2f}mm "
                  f"pred_sep={tr['predicted_branch1_minus_branch2_mm']:.2f}mm (true_sep={tr['true_branch1_minus_branch2_mm']:.4f}mm) "
                  f"| ordinary0={sr['heldout_ordinary_config0']['mean_mm']:.2f}mm ordinary10={sr['heldout_ordinary_config10']['mean_mm']:.2f}mm")

    with open(OUT_DIR / "section12c_stateless_vs_stateful.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved section12c_stateless_vs_stateful.json")


if __name__ == "__main__":
    main()
