"""Paired spectral-input and V3 reliability-routing ablations on Table 7 support."""

import argparse
import csv
import json
import os

import numpy as np

from benchmark import (
    DT, MODEL_NAMES, OUT, PROJECT, RESULTS, SPECIES, WARMUP, errors, fingerprint,
    fit_predict, fusion, init_seeds, load_heats, matched_mask, process_features,
    sign_flip_p, task1, task3, threadpool_limits,
)

WEIGHTS = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4
EXPERTS = ("spectral", "phase", "fusion")


def ready(archive, published, h, sp, heats):
    prefix = f"{sp}__{h}__"
    record = published[sp]["per_heat"][h]
    lead = round(record["lead_s"] / DT)
    y = heats[h].gas[sp][lead:]
    np.testing.assert_array_equal(y, archive[prefix + "y_target"])
    np.testing.assert_array_equal(heats[h].t[:-lead], archive[prefix + "issue"])
    np.testing.assert_array_equal(heats[h].t[lead:], archive[prefix + "target"])
    mask = matched_mask({m: archive[prefix + m] for m in MODEL_NAMES})
    if mask.sum() != record["n_common"]:
        raise ValueError(f"Matched support differs for {sp} {h}")
    return prefix, lead, y, mask


def get_metrics(models, y, matched, subsets):
    out = {}
    for name, pred in models.items():
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError(f"{name} did not cover every target")
        out[name] = {"full": errors(y, pred, np.ones(len(y), bool)),
                     "matched": errors(y, pred, matched)}
        for key, mask in subsets.items():
            if mask.any():
                out[name][key] = errors(y, pred, mask)
    return out


def spectral_study(archive, published, heats, features):
    report = json.loads((OUT / "baseline_report.json").read_text(encoding="utf-8"))
    configs = {(r["species"], r["heat"]): tuple(r["selected"]) for r in report["selections"]
               if r["model"] == "short_window_process"}
    process = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    joint = {h: np.column_stack((process[h], f["enh"])) for h, f in features.items()}
    # A second pair holds the training support fixed to rows with real spectral features.
    records, arrays = [], {}
    with np.load(OUT / "process_predictions.npz", allow_pickle=False) as saved:
        for sp in SPECIES:
            for h, a in heats.items():
                prefix, lead, y, mask = ready(archive, published, h, sp, heats)
                train = tuple(k for k in heats if k != h)
                config = configs[sp, h]
                if config[0] != "boost":
                    raise ValueError("Missing-feature policy in this ablation requires the selected booster")
                base = fit_predict(process, heats, train, h, sp, lead, config)
                np.testing.assert_allclose(base, saved[prefix + "short_window_process"], atol=1e-10, rtol=0)
                np.testing.assert_array_equal(mask, saved[prefix + "matched"])
                augmented = fit_predict(joint, heats, train, h, sp, lead, config)
                available = features[h]["enh_ok"][:-lead]
                if not available[mask].all():
                    raise ValueError(f"Archived matched rows lack optical inputs: {sp} {h}")
                augmented = np.where(available, augmented, base)
                complete = {k: features[k]["enh_ok"][:-lead] for k in train}
                strict_base = fit_complete(process, heats, train, h, sp, lead, config, complete)
                strict_joint = fit_complete(joint, heats, train, h, sp, lead, config, complete)
                strict_joint = np.where(available, strict_joint, strict_base)
                models = dict(process=base, process_spectra=augmented,
                              complete_train_process=strict_base, complete_train_spectra=strict_joint)
                arrays.update({prefix + n: v for n, v in models.items()})
                arrays[prefix + "matched"] = mask
                records.append(dict(species=sp, heat=h, lead_s=lead * DT, config=config,
                                    models=get_metrics(models, y, mask, {})))
                print(f"Spectral {sp} {h}: base={errors(y, base, mask)['mae']:.3f}, "
                      f"+spectra={errors(y, augmented, mask)['mae']:.3f}", flush=True)
    return records, arrays


def fit_complete(x, heats, train, h, sp, lead, config, keep):
    from benchmark import HistGradientBoostingRegressor

    ys = [heats[k].gas[sp][lead:][keep[k]] for k in train]
    if not all(len(y) for y in ys):
        raise ValueError("A training heat has no complete optical rows")
    n = sum(map(len, ys))
    weights = np.concatenate([np.full(len(y), n / (len(train) * len(y))) for y in ys])
    train_x = np.concatenate([x[k][:-lead][keep[k]] for k in train])
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=config[1], min_samples_leaf=40, max_iter=120, learning_rate=0.06,
        l2_regularization=1, early_stopping=False, random_state=2026,
    ).fit(train_x, np.concatenate(ys), sample_weight=weights)
    return np.maximum(0, model.predict(x[h][:-lead]))


def fixed_predictions(experts, weights):
    finite = np.isfinite(experts)
    count = finite @ weights.T
    summed = np.where(finite, experts, 0.0) @ weights.T
    phase = experts[:, [1]]
    return np.divide(summed, count, out=np.broadcast_to(phase, summed.shape).copy(), where=count > 0)


def tune_fixed(eng, train, sp, lead):
    scores = []
    for v in train:
        sub = tuple(k for k in train if k != v)
        _, info = fusion.predict_moe(eng, sub, v, sp, lead)
        experts = np.column_stack([info[key] for key in EXPERTS])
        y = eng.heats[v].gas[sp][lead:]
        mask = eng.eval_features[v]["enh_ok"][:-lead].copy()
        mask[:WARMUP] = False
        if not mask.any():
            raise ValueError(f"Empty inner support for {sp} {v}")
        errors_by_weight = np.abs(fixed_predictions(experts, WEIGHTS)[mask] - y[mask, None]).mean(axis=0)
        scores.append(errors_by_weight)
    means = np.mean(scores, axis=0)
    return WEIGHTS[int(np.argmin(means))], means


def gate_study(archive, published, heats, features):
    eng = task3.Predictor(heats, fusion.attach_process(features, heats),
                          {s: [] for s in SPECIES}, {})
    records, arrays = [], {}
    for sp in SPECIES:
        for h in heats:
            prefix, lead, y, mask = ready(archive, published, h, sp, heats)
            train = tuple(k for k in heats if k != h)
            gated, info = fusion.predict_moe(eng, train, h, sp, lead)
            np.testing.assert_allclose(gated, archive[prefix + "moe"], atol=1e-10, rtol=0)
            experts = np.column_stack([info[k] for k in EXPERTS])
            ones = np.ones(len(y))
            ungated, _, _ = fusion.combine_predictions(
                *experts.T, ones, ones, prefer_fusion=info["prefer_fusion"]
            )
            weight, scores = tune_fixed(eng, train, sp, lead)
            fixed = fixed_predictions(experts, weight[None, :])[:, 0]
            equal = fixed_predictions(experts, np.full((1, 3), 1 / 3))[:, 0]
            models = dict(v3_gate=gated, v3_no_reliability=ungated, v3_static_inner=fixed,
                          v3_static_equal=equal)
            expert = fusion.get_block_expert(eng, train, sp, lead, "pooled_fusion_ridge")
            rp, rs = fusion.reliability(eng.eval_features[h], expert.stats, expert.lo, expert.hi,
                                        expert.span, expert.clip_med, expert.clip_scale)
            low = (rp[:len(y)] < 0.8) | (rs[:len(y)] < 0.8)
            subsets = {"low_reliability_matched": mask & low,
                       "other_reliability_matched": mask & ~low}
            arrays.update({prefix + n: v for n, v in models.items()})
            arrays[prefix + "matched"] = mask
            arrays[prefix + "low_reliability"] = low
            records.append(dict(species=sp, heat=h, lead_s=lead * DT, normal_fusion=info["prefer_fusion"],
                                weight=weight.tolist(), inner_mae=scores.tolist(),
                                models=get_metrics(models, y, mask, subsets)))
            print(f"Gate {sp} {h}: V3={errors(y, gated, mask)['mae']:.3f}, "
                  f"no reliability={errors(y, ungated, mask)['mae']:.3f}, "
                  f"static={errors(y, fixed, mask)['mae']:.3f}", flush=True)
            for fn in (fusion.get_block_expert, fusion.tune_eta, fusion.choose_family, eng.expert):
                fn.cache_clear()
    return records, arrays


def summarize(rows, comparisons):
    out = []
    for sp in SPECIES:
        for cohort, include in (("all", lambda h: True), ("regular", lambda h: h != "h05"),
                                ("h05", lambda h: h == "h05")):
            rr = [r for r in rows if r["species"] == sp and include(r["heat"])]
            for left, right in comparisons:
                domains = sorted(set.union(*(set(r["models"][left]) for r in rr)))
                for domain in domains:
                    scored = [r for r in rr if domain in r["models"][left]]
                    lm, rm = [np.array([r["models"][m][domain]["mae"] for r in scored])
                              for m in (left, right)]
                    delta = lm - rm
                    tests = np.where(np.abs(delta) <= 1e-6, 0.0, delta)
                    out.append(dict(species=sp, cohort=cohort, domain=domain, model=left,
                                    reference=right, mae=float(lm.mean()), reference_mae=float(rm.mean()),
                                    delta=float(delta.mean()), wins=int((tests < 0).sum()),
                                    losses=int((tests > 0).sum()), n_heats=len(scored),
                                    n_rows=sum(r["models"][left][domain]["n"] for r in scored),
                                    p_exploratory=sign_flip_p(tests) if domain == "matched" and len(scored) > 1 else None))
    return out


def run(kind):
    init_seeds()
    os.chdir(PROJECT)
    heats = load_heats()
    manifest = json.loads((RESULTS / "task3" / "preparation_manifest.json").read_text(encoding="utf-8"))
    for a in heats.values():
        if fingerprint(a.path) != manifest["input_sha256"][a.path.name]:
            raise ValueError(f"Changed raw input: {a.path}")
    features = task3.feature_set({h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()})
    published = json.loads((RESULTS / "task3" / "step3_nested_benchmark.json").read_text(encoding="utf-8"))
    with np.load(RESULTS / "task3_moe_predictions.npz", allow_pickle=False) as archive:
        if kind == "spectral":
            rows, arrays = spectral_study(archive, published, heats, features)
            comparisons = (("process_spectra", "process"), ("complete_train_spectra", "complete_train_process"))
            design = ("One prior training-fold-selected HGB setting shared by both arms. All-row training "
                      "with native missing optical features; parallel complete-optical-row sensitivity. "
                      "When optical features are unavailable, the augmented prediction falls back to process-only.")
        else:
            rows, arrays = gate_study(archive, published, heats, features)
            comparisons = tuple(("v3_gate", ref) for ref in
                                ("v3_no_reliability", "v3_static_inner", "v3_static_equal"))
            design = ("Frozen archived V3 experts and routing settings. Reliability-neutral routing sets "
                      "both reliabilities to one. Static mixing uses available-expert renormalization and "
                      "phase fallback; weights are equal or chosen by inner LOHO on a quarter-step simplex. "
                      "Low reliability means either original V3 reliability is strictly below 0.8.")
    summary = summarize(rows, comparisons)
    path = OUT / f"ablation_{kind}"
    path.with_suffix(".json").write_text(json.dumps(
        dict(design=design, summary=summary, folds=rows, weights_grid=WEIGHTS.tolist() if kind == "gate" else None),
        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / f"ablation_{kind}_predictions.npz", **arrays)
    per_heat = [dict(species=r["species"], heat=r["heat"], lead_s=r["lead_s"], model=name,
                     domain=domain, **metrics)
                for r in rows for name, domains in r["models"].items() for domain, metrics in domains.items()]
    with (OUT / f"ablation_{kind}_per_heat.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per_heat[0])
        writer.writeheader()
        writer.writerows(per_heat)
    print(f"Saved {kind} ablation: {len(rows)} folds.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("spectral", "gate"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().kind)
