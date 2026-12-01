"""Supplementary strong process and multimodal baselines (PLS, Sparse RBF-GPR, JITL, TDNN/MLP)
evaluated under the exact nested 10-heat LOHO protocol and matched support of the JPC benchmark.
"""

from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import BayesianRidge
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from benchmark import (
    DT,
    MODEL_NAMES,
    OUT,
    PROJECT,
    RESULTS,
    SPECIES,
    WARMUP,
    check_process_causality,
    errors,
    fingerprint,
    init_seeds,
    load_heats,
    matched_mask,
    process_features,
    sign_flip_p,
    task1,
    task3,
)

PLS_PROC_CONFIGS = (1, 2, 3, 4)
PLS_SPEC_CONFIGS = (2, 4, 6, 8, 12, 16)
SGPR_CONFIGS = (0.05, 0.2, 0.5, 1.0)
JITL_PROC_CONFIGS = tuple((k, p, lam) for k in (100, 250) for p in (0.5, 1.0) for lam in (0.1, 1.0))
JITL_SPEC_CONFIGS = tuple((k, p, lam) for k in (100, 250) for p in (0.5, 1.0) for lam in (1.0, 10.0))
TDNN_CONFIGS = tuple((hls, a) for hls in ((32,), (64, 32)) for a in (0.01, 0.1, 1.0))


def assemble_training_data(x_dict, heats, train, sp, lead, keep_dict=None):
    xs, ys, raw_weights = [], [], []
    for k in train:
        xk = x_dict[k][:-lead]
        yk = heats[k].gas[sp][lead:]
        if keep_dict is not None:
            m = keep_dict[k]
            xk = xk[m]
            yk = yk[m]
        if not len(yk):
            raise ValueError(f"Empty training rows for {sp} {k}")
        xs.append(xk)
        ys.append(yk)
    n_total = sum(len(y) for y in ys)
    for y in ys:
        raw_weights.append(np.full(len(y), n_total / (len(train) * len(y)), dtype=float))
    train_x = np.vstack(xs)
    train_y = np.concatenate(ys)
    weights = np.concatenate(raw_weights)
    w_norm = weights / weights.sum()
    mu_x = w_norm @ train_x
    sd_x = np.sqrt(w_norm @ ((train_x - mu_x) ** 2))
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    x_z = (train_x - mu_x) / sd_x
    mu_y = float(w_norm @ train_y)
    return x_z, train_y, weights, w_norm, mu_x, sd_x, mu_y


def fit_predict_pls(x_z, train_y, w_norm, mu_x, sd_x, mu_y, test_x, n_comp, test_mask=None):
    sw = np.sqrt(w_norm)
    model = PLSRegression(n_components=int(n_comp), scale=False)
    model.fit(x_z * sw[:, None], (train_y - mu_y) * sw)
    if test_mask is None:
        test_z = (test_x - mu_x) / sd_x
        pred = mu_y + model.predict(test_z).ravel()
        return np.maximum(0.0, pred)
    out = np.full(len(test_x), np.nan, dtype=float)
    if test_mask.any():
        test_z = (test_x[test_mask] - mu_x) / sd_x
        out[test_mask] = np.maximum(0.0, mu_y + model.predict(test_z).ravel())
    return out


def fit_predict_sgpr(x_z, train_y, weights, mu_x, sd_x, test_x, gamma_scale, test_mask=None):
    d = x_z.shape[1]
    ny = Nystroem(kernel="rbf", n_components=250, gamma=float(gamma_scale) / d, random_state=2026)
    z_train = ny.fit_transform(x_z)
    model = BayesianRidge()
    model.fit(z_train, train_y, sample_weight=weights)
    if test_mask is None:
        z_test = ny.transform((test_x - mu_x) / sd_x)
        return np.maximum(0.0, model.predict(z_test))
    out = np.full(len(test_x), np.nan, dtype=float)
    if test_mask.any():
        z_test = ny.transform((test_x[test_mask] - mu_x) / sd_x)
        out[test_mask] = np.maximum(0.0, model.predict(z_test))
    return out


def jitl_batch_predict(x_z, train_y, w_norm, mu_x, sd_x, test_x_list, configs, test_masks=None):
    """Fit NearestNeighbors once per training fold and evaluate all JITL configs across test queries."""
    max_k = max(c[0] for c in configs)
    nn = NearestNeighbors(n_neighbors=max_k, algorithm="auto").fit(x_z)
    d = x_z.shape[1]
    x_aug = np.column_stack([x_z, np.ones(len(x_z), dtype=float)])
    out_by_test = []
    for idx_t, test_x in enumerate(test_x_list):
        t_mask = np.ones(len(test_x), dtype=bool) if test_masks is None else test_masks[idx_t]
        n_total = len(test_x)
        preds = {c: np.full(n_total, np.nan, dtype=float) for c in configs}
        if not t_mask.any():
            out_by_test.append(preds)
            continue
        test_z = (test_x[t_mask] - mu_x) / sd_x
        dists_all, idx_all = nn.kneighbors(test_z)
        q_aug = np.column_stack([test_z, np.ones(len(test_z), dtype=float)])
        n_q = len(test_z)
        for k_nb, phi, lam in configs:
            pen = np.full(d + 1, lam, dtype=float)
            pen[-1] = 1e-8  # keep intercept unpenalized
            pen_mat = np.diag(pen)[None, :, :]
            pred_valid = np.empty(n_q, dtype=float)
            for s in range(0, n_q, 256):
                e = min(s + 256, n_q)
                dists = dists_all[s:e, :k_nb]
                idx = idx_all[s:e, :k_nb]
                sigma_q = np.maximum(phi * np.median(dists, axis=1), 1e-6)
                sim = np.exp(-0.5 * (dists / sigma_q[:, None]) ** 2)
                w_loc = w_norm[idx] * sim
                w_sum = np.maximum(w_loc.sum(axis=1, keepdims=True), 1e-12)
                w_loc /= w_sum
                x_loc = x_aug[idx]
                y_loc = train_y[idx]
                wx = x_loc * w_loc[:, :, None]
                a_mat = np.einsum("qkd,qke->qde", wx, x_loc) + pen_mat
                b_vec = np.einsum("qkd,qk->qd", wx, y_loc)
                beta = np.linalg.solve(a_mat, b_vec[:, :, None])[:, :, 0]
                pred_valid[s:e] = np.maximum(0.0, np.einsum("qd,qd->q", q_aug[s:e], beta))
            preds[(k_nb, phi, lam)][t_mask] = pred_valid
        out_by_test.append(preds)
    return out_by_test


def fit_predict_tdnn(x_z, train_y, weights, mu_x, sd_x, test_x, cfg, test_mask=None):
    hls, alpha = cfg
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = MLPRegressor(
            hidden_layer_sizes=hls,
            alpha=float(alpha),
            activation="relu",
            solver="adam",
            max_iter=150,
            batch_size=512,
            learning_rate_init=0.005,
            tol=1e-3,
            n_iter_no_change=5,
            early_stopping=False,
            random_state=2026,
        )
        model.fit(x_z, train_y, sample_weight=weights)
    if test_mask is None:
        return np.maximum(0.0, model.predict((test_x - mu_x) / sd_x))
    out = np.full(len(test_x), np.nan, dtype=float)
    if test_mask.any():
        out[test_mask] = np.maximum(0.0, model.predict((test_x[test_mask] - mu_x) / sd_x))
    return out


def _eval_tdnn_task(args):
    """Worker for parallel TDNN/MLP inner and outer fits."""
    (x_z, train_y, weights, mu_x, sd_x, test_x, cfg, test_mask) = args
    with threadpool_limits(limits=1):
        return fit_predict_tdnn(x_z, train_y, weights, mu_x, sd_x, test_x, cfg, test_mask)


def run_family_pls(x_dict, heats, enh_ok, train, h, sp, lead, configs, keep_dict=None):
    scores = {c: [] for c in configs}
    for v in train:
        sub = tuple(k for k in train if k != v)
        x_z, tr_y, _, w_norm, mu_x, sd_x, mu_y = assemble_training_data(x_dict, heats, sub, sp, lead, keep_dict)
        avail_v = enh_ok[v][:-lead]
        mask = avail_v.copy()
        mask[:WARMUP] = False
        yv = heats[v].gas[sp][lead:]
        for c in configs:
            pred = fit_predict_pls(x_z, tr_y, w_norm, mu_x, sd_x, mu_y, x_dict[v][:-lead], c,
                                   test_mask=avail_v if keep_dict is not None else None)
            scores[c].append(errors(yv, pred, mask)["mae"])
    means = {c: float(np.mean(scores[c])) for c in configs}
    best = min(configs, key=lambda c: means[c])
    x_z, tr_y, _, w_norm, mu_x, sd_x, mu_y = assemble_training_data(x_dict, heats, train, sp, lead, keep_dict)
    avail_h = enh_ok[h][:-lead]
    pred = fit_predict_pls(x_z, tr_y, w_norm, mu_x, sd_x, mu_y, x_dict[h][:-lead], best,
                           test_mask=avail_h if keep_dict is not None else None)
    return pred, dict(selected=best, inner_mae=[[c, means[c]] for c in configs])


def run_family_sgpr(x_dict, heats, enh_ok, train, h, sp, lead, configs, keep_dict=None):
    scores = {c: [] for c in configs}
    for v in train:
        sub = tuple(k for k in train if k != v)
        x_z, tr_y, w, _, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, sub, sp, lead, keep_dict)
        avail_v = enh_ok[v][:-lead]
        mask = avail_v.copy()
        mask[:WARMUP] = False
        yv = heats[v].gas[sp][lead:]
        for c in configs:
            pred = fit_predict_sgpr(x_z, tr_y, w, mu_x, sd_x, x_dict[v][:-lead], c,
                                    test_mask=avail_v if keep_dict is not None else None)
            scores[c].append(errors(yv, pred, mask)["mae"])
    means = {c: float(np.mean(scores[c])) for c in configs}
    best = min(configs, key=lambda c: means[c])
    x_z, tr_y, w, _, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, train, sp, lead, keep_dict)
    avail_h = enh_ok[h][:-lead]
    pred = fit_predict_sgpr(x_z, tr_y, w, mu_x, sd_x, x_dict[h][:-lead], best,
                            test_mask=avail_h if keep_dict is not None else None)
    return pred, dict(selected=best, inner_mae=[[c, means[c]] for c in configs])


def run_family_jitl(x_dict, heats, enh_ok, train, h, sp, lead, configs, keep_dict=None):
    scores = {c: [] for c in configs}
    for v in train:
        sub = tuple(k for k in train if k != v)
        x_z, tr_y, _, w_norm, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, sub, sp, lead, keep_dict)
        avail_v = enh_ok[v][:-lead]
        preds = jitl_batch_predict(
            x_z, tr_y, w_norm, mu_x, sd_x, [x_dict[v][:-lead]], configs,
            test_masks=[avail_v] if keep_dict is not None else None,
        )[0]
        mask = avail_v.copy()
        mask[:WARMUP] = False
        yv = heats[v].gas[sp][lead:]
        for c in configs:
            scores[c].append(errors(yv, preds[c], mask)["mae"])
    means = {c: float(np.mean(scores[c])) for c in configs}
    best = min(configs, key=lambda c: means[c])
    x_z, tr_y, _, w_norm, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, train, sp, lead, keep_dict)
    avail_h = enh_ok[h][:-lead]
    pred = jitl_batch_predict(
        x_z, tr_y, w_norm, mu_x, sd_x, [x_dict[h][:-lead]], [best],
        test_masks=[avail_h] if keep_dict is not None else None,
    )[0][best]
    return pred, dict(selected=list(best), inner_mae=[[list(c), means[c]] for c in configs])


def run_family_tdnn(pool, x_dict, heats, enh_ok, train, h, sp, lead, configs, keep_dict=None):
    tasks = []
    meta = []
    for v in train:
        sub = tuple(k for k in train if k != v)
        x_z, tr_y, w, _, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, sub, sp, lead, keep_dict)
        test_x = x_dict[v][:-lead]
        t_mask = enh_ok[v][:-lead] if keep_dict is not None else None
        for c in configs:
            tasks.append((x_z, tr_y, w, mu_x, sd_x, test_x, c, t_mask))
            meta.append((v, c))
    preds = list(pool.map(_eval_tdnn_task, tasks))
    scores = {c: [] for c in configs}
    for (v, c), pred in zip(meta, preds):
        mask = enh_ok[v][:-lead].copy()
        mask[:WARMUP] = False
        yv = heats[v].gas[sp][lead:]
        scores[c].append(errors(yv, pred, mask)["mae"])
    means = {c: float(np.mean(scores[c])) for c in configs}
    best = min(configs, key=lambda c: means[c])
    x_z, tr_y, w, _, mu_x, sd_x, _ = assemble_training_data(x_dict, heats, train, sp, lead, keep_dict)
    t_mask_h = enh_ok[h][:-lead] if keep_dict is not None else None
    pred = _eval_tdnn_task((x_z, tr_y, w, mu_x, sd_x, x_dict[h][:-lead], best, t_mask_h))
    return pred, dict(selected=[list(best[0]), best[1]], inner_mae=[[[list(c[0]), c[1]], means[c]] for c in configs])


def summarize_models(rows, model_names, reference_map):
    summary = []
    for sp in SPECIES:
        for cohort, keep in (("all", lambda h: True), ("regular", lambda h: h != "h05"), ("h05", lambda h: h == "h05")):
            rr = [r for r in rows if r["species"] == sp and keep(r["heat"])]
            for name in model_names:
                ref = reference_map[name]
                entry = dict(species=sp, cohort=cohort, model=name, reference=ref, n_heats=len(rr))
                for dm in ("matched", "full"):
                    vals = np.array([r["models"][name][dm]["mae"] for r in rr])
                    rmses = np.array([r["models"][name][dm]["rmse"] for r in rr])
                    covs = np.array([r["models"][name][dm]["coverage"] for r in rr])
                    entry[f"{dm}_mae"] = float(vals.mean())
                    entry[f"{dm}_rmse"] = float(rmses.mean())
                    entry[f"{dm}_coverage"] = float(covs.mean())
                    entry[f"{dm}_n"] = int(sum(r["models"][name][dm]["n"] for r in rr))
                    if ref is not None:
                        ref_vals = np.array([r["models"][ref][dm]["mae"] for r in rr])
                        delta = vals - ref_vals
                        tests = np.where(np.abs(delta) <= 1e-6, 0.0, delta)
                        entry[f"{dm}_delta_vs_{ref}"] = float(delta.mean())
                        entry[f"{dm}_wins_vs_{ref}"] = int((tests < 0).sum())
                        entry[f"{dm}_losses_vs_{ref}"] = int((tests > 0).sum())
                        entry[f"{dm}_p_vs_{ref}"] = sign_flip_p(tests) if len(rr) > 1 else None
                summary.append(entry)
    return summary


def main():
    t0 = time.time()
    init_seeds()
    os.chdir(PROJECT)
    heats = load_heats()
    manifest = json.loads((RESULTS / "task3" / "preparation_manifest.json").read_text(encoding="utf-8"))
    for a in heats.values():
        if fingerprint(a.path) != manifest["input_sha256"][a.path.name]:
            raise ValueError(f"Raw input changed: {a.path}")

    streams = {h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()}
    features = task3.feature_set(streams)
    enh_ok = {h: features[h]["enh_ok"] for h in heats}
    published = json.loads((RESULTS / "task3" / "step3_nested_benchmark.json").read_text(encoding="utf-8"))

    proc_short = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    proc_dyn = {h: process_features(a.t, a.o, dynamic=True) for h, a in heats.items()}
    check_process_causality(heats, {False: proc_short, True: proc_dyn})

    joint_short = {h: np.column_stack((proc_short[h], features[h]["enh"])) for h in heats}
    joint_dyn = {h: np.column_stack((proc_dyn[h], features[h]["enh"])) for h in heats}

    extra_names = (
        "pls_process", "pls_process_spectra",
        "sgpr_process", "sgpr_process_spectra",
        "jitl_process", "jitl_process_spectra",
        "tdnn_process", "tdnn_process_spectra",
    )
    all_names = ("hgb_process", "hgb_process_spectra", *extra_names)
    ref_map = {
        "hgb_process": None,
        "hgb_process_spectra": "hgb_process",
        "pls_process": "hgb_process",
        "pls_process_spectra": "pls_process",
        "sgpr_process": "hgb_process",
        "sgpr_process_spectra": "sgpr_process",
        "jitl_process": "hgb_process",
        "jitl_process_spectra": "jitl_process",
        "tdnn_process": "hgb_process",
        "tdnn_process_spectra": "tdnn_process",
    }

    rows, selections, arrays = [], [], {}
    workers = min(12, max(2, (os.cpu_count() or 4) // 2))
    with (
        np.load(RESULTS / "task3_moe_predictions.npz", allow_pickle=False) as archive,
        np.load(OUT / "ablation_spectral_predictions.npz", allow_pickle=False) as hgb_saved,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for sp in SPECIES:
            for h in heats:
                prefix = f"{sp}__{h}__"
                lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                y = heats[h].gas[sp][lead:]
                np.testing.assert_array_equal(y, archive[prefix + "y_target"])
                mask = matched_mask({m: archive[prefix + m] for m in MODEL_NAMES})
                np.testing.assert_array_equal(mask, hgb_saved[prefix + "matched"])
                avail_h = enh_ok[h][:-lead]
                if not avail_h[mask].all():
                    raise ValueError(f"Matched row lacks optical input: {sp} {h}")

                train = tuple(k for k in heats if k != h)
                keep_train = {k: enh_ok[k][:-lead] for k in train}

                fold_preds = {
                    "hgb_process": hgb_saved[prefix + "process"],
                    "hgb_process_spectra": hgb_saved[prefix + "process_spectra"],
                }

                # 1) PLS
                p_pls, sel = run_family_pls(proc_short, heats, enh_ok, train, h, sp, lead, PLS_PROC_CONFIGS)
                selections.append(dict(species=sp, heat=h, model="pls_process", **sel))
                ps_pls, sel = run_family_pls(joint_short, heats, enh_ok, train, h, sp, lead, PLS_SPEC_CONFIGS, keep_train)
                selections.append(dict(species=sp, heat=h, model="pls_process_spectra", **sel))
                fold_preds["pls_process"] = p_pls
                fold_preds["pls_process_spectra"] = np.where(avail_h, ps_pls, p_pls)

                # 2) Sparse RBF-GPR
                p_sgpr, sel = run_family_sgpr(proc_short, heats, enh_ok, train, h, sp, lead, SGPR_CONFIGS)
                selections.append(dict(species=sp, heat=h, model="sgpr_process", **sel))
                ps_sgpr, sel = run_family_sgpr(joint_short, heats, enh_ok, train, h, sp, lead, SGPR_CONFIGS, keep_train)
                selections.append(dict(species=sp, heat=h, model="sgpr_process_spectra", **sel))
                fold_preds["sgpr_process"] = p_sgpr
                fold_preds["sgpr_process_spectra"] = np.where(avail_h, ps_sgpr, p_sgpr)

                # 3) JITL
                p_jitl, sel = run_family_jitl(proc_short, heats, enh_ok, train, h, sp, lead, JITL_PROC_CONFIGS)
                selections.append(dict(species=sp, heat=h, model="jitl_process", **sel))
                ps_jitl, sel = run_family_jitl(joint_short, heats, enh_ok, train, h, sp, lead, JITL_SPEC_CONFIGS, keep_train)
                selections.append(dict(species=sp, heat=h, model="jitl_process_spectra", **sel))
                fold_preds["jitl_process"] = p_jitl
                fold_preds["jitl_process_spectra"] = np.where(avail_h, ps_jitl, p_jitl)

                # 4) TDNN/MLP
                p_tdnn, sel = run_family_tdnn(pool, proc_dyn, heats, enh_ok, train, h, sp, lead, TDNN_CONFIGS)
                selections.append(dict(species=sp, heat=h, model="tdnn_process", **sel))
                ps_tdnn, sel = run_family_tdnn(pool, joint_dyn, heats, enh_ok, train, h, sp, lead, TDNN_CONFIGS, keep_train)
                selections.append(dict(species=sp, heat=h, model="tdnn_process_spectra", **sel))
                fold_preds["tdnn_process"] = p_tdnn
                fold_preds["tdnn_process_spectra"] = np.where(avail_h, ps_tdnn, p_tdnn)

                fold_metrics = {}
                full_mask = np.ones(len(y), dtype=bool)
                for name, pred in fold_preds.items():
                    if pred.shape != y.shape or not np.isfinite(pred).all():
                        raise ValueError(f"Non-finite prediction for {sp} {h} {name}")
                    fold_metrics[name] = {
                        "matched": errors(y, pred, mask),
                        "full": errors(y, pred, full_mask),
                    }
                    if name in extra_names:
                        arrays[prefix + name] = pred
                arrays[prefix + "matched"] = mask

                rows.append(dict(species=sp, heat=h, lead_s=lead * DT, models=fold_metrics))
                print(
                    f"{sp} {h} (L={lead*DT:g}s): HGB={fold_metrics['hgb_process']['matched']['mae']:.3f}, "
                    f"PLS={fold_metrics['pls_process']['matched']['mae']:.3f}, "
                    f"SGPR={fold_metrics['sgpr_process']['matched']['mae']:.3f}, "
                    f"JITL={fold_metrics['jitl_process']['matched']['mae']:.3f}, "
                    f"TDNN={fold_metrics['tdnn_process']['matched']['mae']:.3f}",
                    flush=True,
                )

    summary = summarize_models(rows, all_names, ref_map)
    # Also add "+spectra vs hgb_process" comparisons for convenience
    vs_hgb = []
    for sp in SPECIES:
        for cohort, keep in (("all", lambda h: True), ("regular", lambda h: h != "h05"), ("h05", lambda h: h == "h05")):
            rr = [r for r in rows if r["species"] == sp and keep(r["heat"])]
            for name in extra_names:
                vals = np.array([r["models"][name]["matched"]["mae"] for r in rr])
                refs = np.array([r["models"]["hgb_process"]["matched"]["mae"] for r in rr])
                delta = vals - refs
                tests = np.where(np.abs(delta) <= 1e-6, 0.0, delta)
                vs_hgb.append(dict(
                    species=sp, cohort=cohort, model=name, reference="hgb_process",
                    mae=float(vals.mean()), reference_mae=float(refs.mean()),
                    delta=float(delta.mean()), wins=int((tests < 0).sum()),
                    losses=int((tests > 0).sum()),
                    p_exploratory=sign_flip_p(tests) if len(rr) > 1 else None,
                ))

    out_json = dict(
        design=(
            "Nested 10-heat LOHO on identical archived leads and matched support. "
            "PLS, Sparse RBF-GPR (Nystroem 250 + BayesianRidge), and JITL use the 4 causal process features "
            "(and +32-D optical features); TDNN/MLP uses the 10-D multi-scale causal oxygen-rate features "
            "(and +32-D optical features). Optical-augmented variants train on complete optical rows and "
            "fall back to their paired process-only model when optical inputs are unavailable."
        ),
        elapsed_s=round(time.time() - t0, 2),
        summary=summary,
        vs_hgb_matched=vs_hgb,
        folds=rows,
        selections=selections,
    )
    (OUT / "extra_baselines.json").write_text(json.dumps(out_json, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / "extra_baselines_predictions.npz", **arrays)

    per_heat = [
        dict(species=r["species"], heat=r["heat"], lead_s=r["lead_s"], model=m, domain=dm, **metrics)
        for r in rows for m, doms in r["models"].items() for dm, metrics in doms.items()
    ]
    with (OUT / "extra_baselines_per_heat.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_heat[0].keys()))
        writer.writeheader()
        writer.writerows(per_heat)

    print(f"\nCompleted extra_baselines.py in {time.time() - t0:.1f}s")
    for row in summary:
        if row["cohort"] == "all":
            print(
                f"  [{row['species']}] {row['model']:22s} | matched={row['matched_mae']:.3f} "
                f"| full={row['full_mae']:.3f}"
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
