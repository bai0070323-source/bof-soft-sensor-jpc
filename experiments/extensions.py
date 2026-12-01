"""JPC extensions (Gap 3-5):
1. Fixed uniform forecast-lead sensitivity (L = 30.0 s, 35.0 s).
2. Leave-h05-out 9-heat retraining LOHO sensitivity.
3. Unified Smith delayed-feedback replay, H=0 s online fault monitoring,
   and empirical residual quantiles comparing V3 MoE against HGB baselines.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import (
    CONFIGS,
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
    fit_predict as _raw_fit_predict,
    fusion,
    init_seeds,
    load_heats,
    matched_mask,
    process_features,
    sign_flip_p,
    task1,
    task2,
    task3,
)

CUTOFF = {"h05": 752, "h07": 1435}
PERIODS = (0, 30, 60, 120)
ROLL_ROWS = 20
PERSISTENT_ROWS = 10


def slice_before_lead(arr, lead):
    return arr if lead == 0 else arr[:-lead]


def fit_predict_any_lead(x, heats, train, h, sp, lead, config):
    if lead > 0:
        return _raw_fit_predict(x, heats, train, h, sp, lead, config)
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    y = [heats[k].gas[sp] for k in train]
    n = sum(map(len, y))
    train_x = np.concatenate([x[k] for k in train])
    train_y = np.concatenate(y)
    weights = np.concatenate([np.full(len(v), n / (len(train) * len(v))) for v in y])
    test_x = x[h]
    family, value = config
    if family == "ridge":
        scaler = StandardScaler().fit(train_x, sample_weight=weights)
        model = Ridge(alpha=value * n).fit(scaler.transform(train_x), train_y, sample_weight=weights)
        pred = model.predict(scaler.transform(test_x))
    else:
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=value,
            min_samples_leaf=40,
            max_iter=120,
            learning_rate=0.06,
            l2_regularization=1,
            early_stopping=False,
            random_state=2026,
        ).fit(train_x, train_y, sample_weight=weights)
        pred = model.predict(test_x)
    return np.maximum(0.0, pred)


def select_and_predict_any_lead(x, eng, train, h, sp, lead):
    scores = []
    for config in CONFIGS:
        inner = []
        for v in train:
            sub = tuple(k for k in train if k != v)
            pred = fit_predict_any_lead(x, eng.heats, sub, v, sp, lead, config)
            mask = slice_before_lead(eng.eval_features[v]["enh_ok"], lead).copy()
            mask[:WARMUP] = False
            inner.append(errors(eng.heats[v].gas[sp][lead:], pred, mask)["mae"])
        scores.append(float(np.mean(inner)))
    best = min(range(len(scores)), key=scores.__getitem__)
    cfg = CONFIGS[best]
    return fit_predict_any_lead(x, eng.heats, train, h, sp, lead, cfg), {
        "selected": list(cfg),
        "inner_mae": [[*c, s] for c, s in zip(CONFIGS, scores)],
    }


def fit_hgb_joint(joint_x, proc_pred, heats, enh_ok, train, h, sp, lead, config):
    if config[0] == "boost":
        raw = fit_predict_any_lead(joint_x, heats, train, h, sp, lead, config)
    else:
        # Fallback if ridge were ever selected: fit on complete optical rows only
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        xs, ys = [], []
        for k in train:
            keep = slice_before_lead(enh_ok[k], lead)
            xs.append(slice_before_lead(joint_x[k], lead)[keep])
            ys.append(heats[k].gas[sp][lead:][keep])
        n = sum(map(len, ys))
        weights = np.concatenate([np.full(len(v), n / (len(train) * len(v))) for v in ys])
        scaler = StandardScaler().fit(np.vstack(xs), sample_weight=weights)
        model = Ridge(alpha=config[1] * n).fit(
            scaler.transform(np.vstack(xs)), np.concatenate(ys), sample_weight=weights
        )
        raw = np.full(len(avail), np.nan, dtype=float)
        test_x = slice_before_lead(joint_x[h], lead)
        if avail.any():
            raw[avail] = np.maximum(0.0, model.predict(scaler.transform(test_x[avail])))
    avail = slice_before_lead(enh_ok[h], lead)
    return np.where(avail, raw, proc_pred)


def clear_fusion_caches(eng):
    for fn in (fusion.get_block_expert, fusion.tune_eta, fusion.choose_family, eng.expert):
        fn.cache_clear()


def run_fixed_leads(heats, eng, proc_short, joint_short, enh_ok):
    print("\n--- Gap 3: Fixed Uniform Lead Sensitivity (30.0 s, 35.0 s) ---", flush=True)
    fixed_leads_s = (30.0, 35.0)
    models_list = ("hgb_process", "hgb_process_spectra", "phase", "v3_gate")
    results = {"leads_s": list(fixed_leads_s), "summary": [], "folds": []}

    for lead_s in fixed_leads_s:
        lead = round(lead_s / DT)
        fold_rows = []
        for sp in SPECIES:
            for h in heats:
                train = tuple(k for k in heats if k != h)
                y = heats[h].gas[sp][lead:]
                p_hgb, sel = select_and_predict_any_lead(proc_short, eng, train, h, sp, lead)
                ps_hgb = fit_hgb_joint(joint_short, p_hgb, heats, enh_ok, train, h, sp, lead, tuple(sel["selected"]))
                moe, info = fusion.predict_moe(eng, train, h, sp, lead)
                preds = {
                    "hgb_process": p_hgb,
                    "hgb_process_spectra": ps_hgb,
                    "phase": info["phase"],
                    "v3_gate": moe,
                }
                mask = slice_before_lead(enh_ok[h], lead).copy()
                mask[:WARMUP] = False
                full_mask = np.ones(len(y), dtype=bool)
                metrics_dict = {}
                for name, pred in preds.items():
                    assert pred.shape == y.shape and np.isfinite(pred).all(), f"Bad pred {lead_s} {sp} {h} {name}"
                    metrics_dict[name] = {
                        "matched": errors(y, pred, mask),
                        "full": errors(y, pred, full_mask),
                    }
                fold_rows.append(dict(lead_s=lead_s, species=sp, heat=h, selected=sel["selected"], models=metrics_dict))
                clear_fusion_caches(eng)
            print(f"  Fixed L={lead_s:g}s {sp} done.", flush=True)

        results["folds"].extend(fold_rows)
        pairs = (
            ("hgb_process_spectra", "hgb_process"),
            ("v3_gate", "phase"),
            ("v3_gate", "hgb_process"),
        )
        for sp in SPECIES:
            for cohort, keep in (("all", lambda h: True), ("regular", lambda h: h != "h05"), ("h05", lambda h: h == "h05")):
                rr = [r for r in fold_rows if r["species"] == sp and keep(r["heat"])]
                for name in models_list:
                    for dm in ("matched", "full"):
                        vals = np.array([r["models"][name][dm]["mae"] for r in rr])
                        rmses = np.array([r["models"][name][dm]["rmse"] for r in rr])
                        entry = dict(
                            lead_s=lead_s, species=sp, cohort=cohort, domain=dm, model=name,
                            n_heats=len(rr), n_rows=int(sum(r["models"][name][dm]["n"] for r in rr)),
                            mae=float(vals.mean()), rmse=float(rmses.mean()),
                        )
                        results["summary"].append(entry)
                for left, right in pairs:
                    for dm in ("matched", "full"):
                        lv = np.array([r["models"][left][dm]["mae"] for r in rr])
                        rv = np.array([r["models"][right][dm]["mae"] for r in rr])
                        d = lv - rv
                        tests = np.where(np.abs(d) <= 1e-6, 0.0, d)
                        results["summary"].append(dict(
                            lead_s=lead_s, species=sp, cohort=cohort, domain=dm,
                            model=f"{left}_minus_{right}", n_heats=len(rr),
                            delta=float(d.mean()), wins=int((tests < 0).sum()),
                            losses=int((tests > 0).sum()),
                            p_exploratory=sign_flip_p(tests) if len(rr) > 1 else None,
                        ))
    return results


def run_no_h05(heats, eng, proc_short, joint_short, enh_ok, published, archive):
    print("\n--- Gap 4: Leave-h05-Out 9-Heat Retraining LOHO ---", flush=True)
    reg_heats = tuple(h for h in heats if h != "h05")
    models_list = ("hgb_process", "hgb_process_spectra", "phase", "v3_no_reliability", "v3_gate")
    fold_rows = []

    for sp in SPECIES:
        for h in reg_heats:
            prefix = f"{sp}__{h}__"
            lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
            y = heats[h].gas[sp][lead:]
            mask = matched_mask({m: archive[prefix + m] for m in MODEL_NAMES})
            train = tuple(k for k in reg_heats if k != h)

            p_hgb, sel = select_and_predict_any_lead(proc_short, eng, train, h, sp, lead)
            ps_hgb = fit_hgb_joint(joint_short, p_hgb, heats, enh_ok, train, h, sp, lead, tuple(sel["selected"]))
            moe, info = fusion.predict_moe(eng, train, h, sp, lead)
            experts = np.column_stack([info[k] for k in ("spectral", "phase", "fusion")])
            ones = np.ones(len(y))
            ungated, _, _ = fusion.combine_predictions(
                *experts.T, ones, ones, prefer_fusion=info["prefer_fusion"]
            )
            preds = {
                "hgb_process": p_hgb,
                "hgb_process_spectra": ps_hgb,
                "phase": info["phase"],
                "v3_no_reliability": ungated,
                "v3_gate": moe,
            }
            full_mask = np.ones(len(y), dtype=bool)
            metrics_dict = {}
            for name, pred in preds.items():
                assert pred.shape == y.shape and np.isfinite(pred).all()
                metrics_dict[name] = {"matched": errors(y, pred, mask), "full": errors(y, pred, full_mask)}
            fold_rows.append(dict(species=sp, heat=h, lead_s=lead * DT, selected=sel["selected"], models=metrics_dict))
            clear_fusion_caches(eng)

    summary = []
    contrasts = (
        ("hgb_process_spectra", "hgb_process"),
        ("v3_gate", "v3_no_reliability"),
        ("v3_gate", "phase"),
        ("v3_gate", "hgb_process"),
    )
    for sp in SPECIES:
        rr = [r for r in fold_rows if r["species"] == sp]
        for name in models_list:
            for dm in ("matched", "full"):
                vals = np.array([r["models"][name][dm]["mae"] for r in rr])
                rmses = np.array([r["models"][name][dm]["rmse"] for r in rr])
                summary.append(dict(
                    species=sp, domain=dm, model=name, n_heats=len(rr),
                    n_rows=int(sum(r["models"][name][dm]["n"] for r in rr)),
                    mae=float(vals.mean()), rmse=float(rmses.mean()),
                ))
        for left, right in contrasts:
            for dm in ("matched", "full"):
                lv = np.array([r["models"][left][dm]["mae"] for r in rr])
                rv = np.array([r["models"][right][dm]["mae"] for r in rr])
                d = lv - rv
                tests = np.where(np.abs(d) <= 1e-6, 0.0, d)
                summary.append(dict(
                    species=sp, domain=dm, contrast=f"{left}_minus_{right}",
                    delta=float(d.mean()), wins=int((tests < 0).sum()),
                    losses=int((tests > 0).sum()), p_exploratory=sign_flip_p(tests),
                ))
    return dict(
        design="9-heat LOHO completely excluding h05 from outer and inner training sets, scored on Reg-9 matched and full domains.",
        summary=summary,
        folds=fold_rows,
    )


def index_at_or_before(t, query):
    return np.searchsorted(t, query, side="right") - 1


def smith_feedback(issue, target, timeline, observed, opened, horizon, period):
    tick = issue if period == 0 else period * np.floor(issue / period)
    probe = index_at_or_before(timeline, tick)
    source = index_at_or_before(issue, timeline[probe] - horizon)
    ok = source >= 0
    past = opened[np.maximum(0, source)]
    keep = ok & np.isfinite(past)
    np.testing.assert_array_equal(target[source[keep]], timeline[probe[keep]])
    hold = observed[probe]
    fused = np.where(keep, np.maximum(0.0, opened + hold - past), np.nan)
    return hold, fused, keep & np.isfinite(opened)


def trimmed_mask(heat, lead):
    return np.arange(lead, len(heat.t)) < CUTOFF.get(heat.key, len(heat.t))


def run_smith_replay(heats, published, archive, hgb_saved):
    print("\n--- Gap 5A: Smith Delayed-Feedback Replay (V3 MoE vs HGB) ---", flush=True)
    v3_audit = json.loads((RESULTS / "task3_v3_feedback_gate_audit.json").read_text(encoding="utf-8"))
    model_keys = ("v3_gate", "hgb_process", "hgb_process_spectra")
    smith_summary = {}

    for sp in SPECIES:
        per_heat = {m: {str(p): {} for p in PERIODS} for m in model_keys}
        post_warmup = {m: {} for m in model_keys}
        for h, heat in heats.items():
            prefix = f"{sp}__{h}__"
            lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
            lead_s = lead * DT
            y = heat.gas[sp][lead:]
            issue = heat.t[:len(y)]
            target = heat.t[lead:]
            full_gas = heat.gas[sp]
            trim = trimmed_mask(heat, lead)
            jpc_matched = hgb_saved[prefix + "matched"]
            continuous = full_gas[:len(issue)]
            preds = {
                "v3_gate": archive[prefix + "moe"],
                "hgb_process": hgb_saved[prefix + "process"],
                "hgb_process_spectra": hgb_saved[prefix + "process_spectra"],
            }
            for m, pred in preds.items():
                scenarios = {
                    p: smith_feedback(issue, target, heat.t, full_gas, pred, lead_s, p)
                    for p in PERIODS
                }
                common_all_p = np.logical_and.reduce([x[2] for x in scenarios.values()])
                for p in PERIODS:
                    hold, fused, _ = scenarios[p]
                    scopes = {
                        "trimmed_common": common_all_p & trim,
                        "jpc_matched_common": common_all_p & jpc_matched,
                    }
                    per_heat[m][str(p)][h] = {
                        sc: {
                            "rows": int(sc_mask.sum()),
                            "hold_continuous": errors(y, continuous, sc_mask),
                            "hold_same_period": errors(y, hold, sc_mask),
                            "open_loop": errors(y, pred, sc_mask),
                            "feedback": errors(y, fused, sc_mask),
                        }
                        for sc, sc_mask in scopes.items()
                    }
                # Post-warmup main-blow P=0 window matching Table 8 / Fig S4 caption
                hold0, fused0, active0 = scenarios[0]
                pw_mask = active0 & trim & (np.arange(len(issue)) >= WARMUP)
                post_warmup[m][h] = {
                    "rows": int(pw_mask.sum()),
                    "hold_continuous": errors(y, continuous, pw_mask),
                    "open_loop": errors(y, pred, pw_mask),
                    "feedback": errors(y, fused0, pw_mask),
                }

        # Verify V3 MoE reproduces task3_v3_feedback_gate_audit.json exactly on trimmed_common
        for p in PERIODS:
            v3_ref = v3_audit["feedback"][sp][str(p)]["matched_all_periods_trimmed"]
            v3_got_mae = float(np.mean([per_heat["v3_gate"][str(p)][h]["trimmed_common"]["feedback"]["mae"] for h in heats]))
            np.testing.assert_allclose(v3_got_mae, v3_ref["feedback"]["mae"], atol=1e-9, rtol=0)

        # Aggregate
        sp_out = {}
        for m in model_keys:
            sp_out[m] = {}
            for p in PERIODS:
                sp_out[m][str(p)] = {}
                for sc in ("trimmed_common", "jpc_matched_common"):
                    agg = {"rows": int(sum(per_heat[m][str(p)][h][sc]["rows"] for h in heats))}
                    for arm in ("hold_continuous", "hold_same_period", "open_loop", "feedback"):
                        agg[arm] = {
                            "mae": float(np.mean([per_heat[m][str(p)][h][sc][arm]["mae"] for h in heats])),
                            "rmse": float(np.mean([per_heat[m][str(p)][h][sc][arm]["rmse"] for h in heats])),
                        }
                    agg["feedback_wins_vs_continuous_hold"] = int(sum(
                        per_heat[m][str(p)][h][sc]["feedback"]["mae"] < per_heat[m][str(p)][h][sc]["hold_continuous"]["mae"]
                        for h in heats
                    ))
                    agg["feedback_wins_vs_zoh_hold"] = int(sum(
                        per_heat[m][str(p)][h][sc]["feedback"]["mae"] < per_heat[m][str(p)][h][sc]["hold_same_period"]["mae"]
                        for h in heats
                    ))
                    agg["feedback_wins_vs_open_loop"] = int(sum(
                        per_heat[m][str(p)][h][sc]["feedback"]["mae"] < per_heat[m][str(p)][h][sc]["open_loop"]["mae"]
                        for h in heats
                    ))
                    sp_out[m][str(p)][sc] = agg
            pw_agg = {"rows": int(sum(post_warmup[m][h]["rows"] for h in heats))}
            for arm in ("hold_continuous", "open_loop", "feedback"):
                pw_agg[arm] = {
                    "mae": float(np.mean([post_warmup[m][h][arm]["mae"] for h in heats])),
                    "rmse": float(np.mean([post_warmup[m][h][arm]["rmse"] for h in heats])),
                }
            pw_agg["feedback_wins_vs_continuous_hold"] = int(sum(
                post_warmup[m][h]["feedback"]["mae"] < post_warmup[m][h]["hold_continuous"]["mae"] for h in heats
            ))
            sp_out[m]["post_warmup_p0"] = pw_agg
        smith_summary[sp] = sp_out
    print("  Verified exact V3 Smith audit parity against task3_v3_feedback_gate_audit.json.", flush=True)
    return smith_summary


def equal_heat_q(series_list, q):
    """Equal-heat quantile matching deliverables/.../common.py:equal_heat_q."""
    clean = [np.asarray(s, float)[np.isfinite(s)] for s in series_list]
    clean = [s for s in clean if len(s) > 0]
    if not clean:
        return float("nan")
    vals = np.concatenate(clean)
    weights = np.concatenate([np.full(len(s), 1.0 / (len(clean) * len(s))) for s in clean])
    order = np.argsort(vals)
    vals, weights = vals[order], weights[order]
    cdf = np.cumsum(weights)
    return float(vals[np.searchsorted(cdf, q, side="left").clip(0, len(vals) - 1)])


def run_length(mask):
    mask = np.asarray(mask, dtype=bool)
    best = cur = 0
    for val in mask:
        cur = cur + 1 if val else 0
        if cur > best:
            best = cur
    return best


def ranges_1d(mask):
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False]
    diff = np.diff(padded.astype(int))
    return np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)


def persistent_stats(time_s, residual, threshold, onset_s=0.0, eligible=None, persistent_rows=PERSISTENT_ROWS):
    if eligible is None:
        eligible = np.ones(len(residual), dtype=bool)
    finite = np.isfinite(residual) & (time_s >= onset_s - 1e-9) & eligible
    exceed = finite & (residual > threshold)
    alarm = np.zeros(len(residual), dtype=bool)
    for start, end in zip(*ranges_1d(exceed)):
        if end - start >= persistent_rows:
            alarm[start + persistent_rows - 1 : end] = True
    intervals = [[float(time_s[start]), float(time_s[end - 1])] for start, end in zip(*ranges_1d(alarm))]
    first = intervals[0][0] if intervals else None
    return dict(
        alarm_fraction=float(alarm.sum() / finite.sum()) if finite.any() else None,
        disagreement_fraction=float(exceed.sum() / finite.sum()) if finite.any() else None,
        first_alarm_s=first,
        detection_delay_s=None if first is None else max(0.0, first - onset_s),
    )


def rolling_signed_stat(x, rows=ROLL_ROWS):
    x = np.asarray(x, float)
    valid = np.isfinite(x)
    values = np.where(valid, x, 0.0)
    sums = np.concatenate([[0.0], np.cumsum(values)])
    counts = np.concatenate([[0], np.cumsum(valid, dtype=int)])
    j = np.arange(len(x))
    start = np.maximum(0, j - rows + 1)
    count = counts[j + 1] - counts[start]
    total = sums[j + 1] - sums[start]
    return np.divide(np.abs(total), count, out=np.full(len(x), np.nan), where=count > 0)


def simulate_fault(true, time_s, mode, onset_s=300.0):
    recorded = true.copy()
    if mode == "zero":
        recorded[:] = 0.0
        return recorded, 0.0
    active = time_s >= onset_s
    if mode == "stuck":
        first = np.flatnonzero(active)[0]
        recorded[active] = true[first]
    elif mode == "drift":
        ramp = np.clip((time_s - onset_s) / max(time_s[-1] - onset_s, DT), 0.0, 1.0)
        recorded *= 1.0 - 0.5 * ramp
    elif mode == "half_after_300s":
        recorded[active] *= 0.5
    else:
        raise ValueError(mode)
    return recorded, onset_s


def hardware_alarm(time_s, oxygen, recorded, mode, horizon_s, onset_s):
    active = (time_s >= horizon_s) & (fusion.trailing_difference(oxygen, 60) > 1e-9)
    if mode == "zero":
        indicator = recorded == 0.0
        rows = 10
    elif mode == "stuck":
        indicator = np.r_[False, np.diff(recorded) == 0.0]
        rows = 60
    else:
        raise ValueError(mode)
    return persistent_stats(time_s, indicator.astype(float), 0.5, onset_s, eligible=active, persistent_rows=rows)


def far_summary(stats_by_heat):
    vals = [v["alarm_fraction"] for v in stats_by_heat.values()]
    return dict(
        mean=float(np.mean(vals)),
        median=float(np.median(vals)),
        max=float(np.max(vals)),
        heats_with_alarm=int(sum(v > 0 for v in vals)),
        by_heat=stats_by_heat,
    )


def run_fault_monitoring(heats, eng, proc_short, joint_short, enh_ok):
    print("\n--- Gap 5B: H=0 s Online Fault Monitoring (V3 MoE vs HGB) ---", flush=True)
    ref_4c = json.loads((RESULTS / "task3_v3" / "step4c_sequential_monitor.json").read_text(encoding="utf-8"))
    others = tuple(h for h in eng.varying if h != "h01")
    out = {}

    for sp in SPECIES:
        horizon_s = eng.lead(others, sp, None)[0] * DT
        np.testing.assert_allclose(horizon_s, ref_4c[sp]["transport_horizon_s"], atol=1e-9)

        # Build H=0 predictions on healthy h02-h10 (LOHO) and isolated h01
        preds_healthy = {m: {} for m in ("v3_gate", "hgb_process", "hgb_process_spectra")}
        elig_healthy = {}
        for hv in others:
            train = tuple(h for h in others if h != hv)
            p_v3, _ = fusion.predict_moe(eng, train, hv, sp, 0)
            expert = fusion.get_block_expert(eng, train, sp, 0, "pooled_fusion_ridge")
            rp, rs = fusion.reliability(
                eng.eval_features[hv], expert.stats, expert.lo, expert.hi,
                expert.span, expert.clip_med, expert.clip_scale
            )
            elig_healthy[hv] = np.minimum(rp, rs) >= 0.2
            p_hgb, sel = select_and_predict_any_lead(proc_short, eng, train, hv, sp, 0)
            ps_hgb = fit_hgb_joint(joint_short, p_hgb, heats, enh_ok, train, hv, sp, 0, tuple(sel["selected"]))
            preds_healthy[hv_key := "v3_gate"][hv] = p_v3
            preds_healthy["hgb_process"][hv] = p_hgb
            preds_healthy["hgb_process_spectra"][hv] = ps_hgb
            clear_fusion_caches(eng)

        p_v3_01, _ = fusion.predict_moe(eng, others, "h01", sp, 0)
        exp01 = fusion.get_block_expert(eng, others, sp, 0, "pooled_fusion_ridge")
        rp01, rs01 = fusion.reliability(
            eng.eval_features["h01"], exp01.stats, exp01.lo, exp01.hi,
            exp01.span, exp01.clip_med, exp01.clip_scale
        )
        elig01 = np.minimum(rp01, rs01) >= 0.2
        p_hgb_01, sel01 = select_and_predict_any_lead(proc_short, eng, others, "h01", sp, 0)
        ps_hgb_01 = fit_hgb_joint(joint_short, p_hgb_01, heats, enh_ok, others, "h01", sp, 0, tuple(sel01["selected"]))
        preds_01 = {"v3_gate": p_v3_01, "hgb_process": p_hgb_01, "hgb_process_spectra": ps_hgb_01}
        clear_fusion_caches(eng)

        true01, time01, oxygen01 = heats["h01"].gas[sp], heats["h01"].t, heats["h01"].o

        # Hardware checks
        hw_far = {}
        for mode in ("zero", "stuck"):
            hw_far[mode] = far_summary({
                hv: hardware_alarm(heats[hv].t, heats[hv].o, heats[hv].gas[sp], mode, horizon_s, 0.0)
                for hv in others
            })

        # Sequential residual checks across models
        seq_models = {}
        for m in ("v3_gate", "hgb_process", "hgb_process_spectra"):
            gate_modes = (False, True) if m == "v3_gate" else (False,)
            m_res = {"healthy_far": {}, "faults": {}}
            shared_thresh = {}
            for gated in gate_modes:
                g_key = "gated" if gated else "ungated"
                mode_far = {}
                for eval_mode in ("shared", "loho"):
                    h_stats = {}
                    for hv in others:
                        refs = list(others) if eval_mode == "shared" else [k for k in others if k != hv]
                        ref_stats = []
                        for k in refs:
                            sig = preds_healthy[m][k] - heats[k].gas[sp]
                            if gated:
                                sig = sig.copy()
                                sig[~elig_healthy[k]] = np.nan
                            ref_stats.append(rolling_signed_stat(sig))
                        thresh = equal_heat_q(ref_stats, 0.95)
                        sig_v = preds_healthy[m][hv] - heats[hv].gas[sp]
                        if gated:
                            sig_v = sig_v.copy()
                            sig_v[~elig_healthy[hv]] = np.nan
                        stat_v = rolling_signed_stat(sig_v)
                        h_stats[hv] = persistent_stats(
                            heats[hv].t, stat_v, thresh, eligible=elig_healthy[hv] if gated else None
                        )
                        if eval_mode == "shared":
                            shared_thresh[gated] = thresh
                    mode_far[eval_mode] = far_summary(h_stats)
                m_res["healthy_far"][g_key] = mode_far

            for f_mode in ("zero", "stuck", "drift", "half_after_300s"):
                rec, onset = simulate_fault(true01, time01, f_mode)
                sig01 = preds_01[m] - rec
                f_out = {"onset_s": onset, "sequential": {}}
                for gated in gate_modes:
                    g_key = "gated" if gated else "ungated"
                    s01 = sig01.copy()
                    if gated:
                        s01[~elig01] = np.nan
                    stat01 = rolling_signed_stat(s01)
                    f_out["sequential"][g_key] = persistent_stats(
                        time01, stat01, shared_thresh[gated], onset, eligible=elig01 if gated else None
                    )
                if m == "v3_gate" and f_mode in ("zero", "stuck"):
                    f_out["hardware"] = hardware_alarm(time01, oxygen01, rec, f_mode, horizon_s, onset)
                m_res["faults"][f_mode] = f_out
            seq_models[m] = m_res

        # Verify V3 parity against step4c_sequential_monitor.json
        for g_key in ("ungated", "gated"):
            np.testing.assert_allclose(
                seq_models["v3_gate"]["healthy_far"][g_key]["loho"]["max"],
                ref_4c[sp]["sequential_false_alarm"][g_key]["loho"]["max"],
                atol=1e-9, rtol=0,
            )
            for f_mode in ("zero", "stuck", "drift", "half_after_300s"):
                got_d = seq_models["v3_gate"]["faults"][f_mode]["sequential"][g_key]["detection_delay_s"]
                want_d = ref_4c[sp]["faults"][f_mode]["sequential"][g_key]["detection_delay_s"]
                assert got_d == want_d, f"Delay mismatch {sp} {g_key} {f_mode}: {got_d} vs {want_d}"

        out[sp] = dict(
            transport_horizon_s=horizon_s,
            hardware_false_alarm=hw_far,
            sequential_models=seq_models,
        )
    print("  Verified exact V3 H=0 fault audit parity against step4c_sequential_monitor.json.", flush=True)
    return out


def compute_empirical_margins(heats, published, archive, hgb_saved):
    margins = {}
    for sp in SPECIES:
        margins[sp] = {}
        for m, loader in (
            ("v3_gate", lambda p: archive[p + "moe"]),
            ("hgb_process", lambda p: hgb_saved[p + "process"]),
            ("hgb_process_spectra", lambda p: hgb_saved[p + "process_spectra"]),
        ):
            abs_res = []
            for h in heats:
                prefix = f"{sp}__{h}__"
                lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                y = heats[h].gas[sp][lead:]
                abs_res.append(np.abs(loader(prefix) - y))
            margins[sp][m] = {
                "q95": equal_heat_q(abs_res, 0.95),
                "q99": equal_heat_q(abs_res, 0.99),
            }
    return margins


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap5-only", action="store_true", help="Only run Gap 5 (Smith replay + H=0 fault + margins)")
    args = parser.parse_args()

    t0 = time.time()
    init_seeds()
    os.chdir(PROJECT)
    heats = load_heats()
    manifest = json.loads((RESULTS / "task3" / "preparation_manifest.json").read_text(encoding="utf-8"))
    for a in heats.values():
        if fingerprint(a.path) != manifest["input_sha256"][a.path.name]:
            raise ValueError(f"Raw input changed: {a.path}")

    tracks = {
        h: task2.reconstruct(a, c=6.0, ratio=2.5, floor=12.0, method="smooth_monotone", export=False)[0]
        for h, a in heats.items()
    }
    wins, _ = task2.lag_windows(tracks, L=60.0)
    streams = {h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()}
    features = fusion.attach_process(task3.feature_set(streams), heats)
    enh_ok = {h: features[h]["enh_ok"] for h in heats}
    eng = task3.Predictor(heats, features, wins, tracks)

    proc_short = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    check_process_causality(heats, {False: proc_short})
    joint_short = {h: np.column_stack((proc_short[h], features[h]["enh"])) for h in heats}

    published = json.loads((RESULTS / "task3" / "step3_nested_benchmark.json").read_text(encoding="utf-8"))
    with (
        np.load(RESULTS / "task3_moe_predictions.npz", allow_pickle=False) as archive,
        np.load(OUT / "ablation_spectral_predictions.npz", allow_pickle=False) as hgb_saved,
    ):
        if not args.gap5_only:
            fixed_res = run_fixed_leads(heats, eng, proc_short, joint_short, enh_ok)
            (OUT / "fixed_lead_sensitivity.json").write_text(
                json.dumps(fixed_res, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

            no_h05_res = run_no_h05(heats, eng, proc_short, joint_short, enh_ok, published, archive)
            (OUT / "no_h05_sensitivity.json").write_text(
                json.dumps(no_h05_res, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

        smith_res = run_smith_replay(heats, published, archive, hgb_saved)
        fault_res = run_fault_monitoring(heats, eng, proc_short, joint_short, enh_ok)
        margin_res = compute_empirical_margins(heats, published, archive, hgb_saved)
        combined = dict(
            elapsed_s=round(time.time() - t0, 2),
            smith_replay=smith_res,
            fault_monitoring=fault_res,
            empirical_margins=margin_res,
        )
        (OUT / "smith_and_fault_jpc.json").write_text(
            json.dumps(combined, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    print(f"\nCompleted extensions.py in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
