"""Matched-row hard-switch baselines for the published V3 stress protocol."""

from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from phase3_diagnostics import (
    ARCHIVE, DT, HEATS, REG9, RESULTS, SPECIES, apply_v3_stress,
    clear_fusion_caches, errors, fusion, load_heats, process_features,
    sign_flip_p, task1, task3,
)

TAU = 0.8
SCENARIOS = (
        ("clean", "Clean baseline (gamma=1.0)", 1.0, 1.0, 0.0, 0.0),
        ("clock_1p5x", "Process clock compressed 1.5x", 1.5, 1.0, 0.0, 0.0),
        ("clock_2p0x", "Process clock compressed 2.0x", 2.0, 1.0, 0.0, 0.0),
        ("o2_gain_1p30", "Oxygen scale drift +30%", 1.0, 1.30, 0.0, 0.0),
        ("o2_drift_0p70", "Oxygen scale drift -30%", 1.0, 0.70, 0.0, 0.0),
        ("opt_sat_30", "Optical saturation tail 30%", 1.0, 1.0, 0.30, 0.0),
        ("opt_sat_60", "Optical saturation tail 60%", 1.0, 1.0, 0.60, 0.0),
        ("opt_sat_100", "Optical saturation full 100%", 1.0, 1.0, 1.00, 0.0),
        ("opt_drop_50", "Optical sensor outage 50%", 1.0, 1.0, 0.0, 0.50),
    )

def predict_v3_with_spectral(eng, train, h, f_test, sp, lead, gamma_rate=1.0):
    """Run fitted V3 MoE on stressed test feature dictionary using exact train experts."""
    s_family, eta_s, _ = fusion.choose_family(eng, train, sp, lead, fusion.SPECTRAL_CANDIDATES)
    p_family, eta_p, _ = fusion.choose_family(eng, train, sp, lead, fusion.PHASE_CANDIDATES)
    f_family, eta_f, _ = fusion.choose_family(eng, train, sp, lead, fusion.FUSION_CANDIDATES)
    prefer_fusion = bool(
        fusion.choose_family(eng, train, sp, lead, fusion.FUSION_CANDIDATES)[2]
        < fusion.choose_family(eng, train, sp, lead, fusion.PHASE_CANDIDATES)[2] - 1e-6
    )

    def _pred_expert(family, eta):
        if family in fusion.MODES:
            be = fusion.get_block_expert(eng, train, sp, lead, family)
            m_len = len(f_test["base"]) - lead
            t, o = np.asarray(f_test["t"], float), np.asarray(f_test["o"], float)
            u = np.minimum(t, be.stats["t_cap"]) / 600.0
            time_block = np.column_stack([u, u * u] + [np.maximum(0.0, u - k) for k in fusion.KNOTS])
            if be.phase_kind == "time":
                ph = time_block
            else:
                o_med = np.interp(t, be.stats["grid"], be.stats["o_med"])
                ph = np.column_stack(
                    [
                        time_block,
                        np.column_stack(
                            [
                                o / be.stats["o_ref"],
                                (o - o_med) / be.stats["o_ref"],
                                (fusion.trailing_difference(o, 20) * gamma_rate) / be.stats["q_ref"],
                                (fusion.trailing_difference(o, 60) * gamma_rate) / be.stats["q_ref"],
                            ]
                        ),
                    ]
                )
            ph = np.clip(ph[:m_len], be.ph_lo, be.ph_hi)
            if be.kind == "phase":
                mask = np.ones(m_len, bool)
                spec = np.empty((m_len, 0))
            else:
                mask = f_test["base_ok" if be.kind == "base" else "enh_ok"][:m_len]
                spec = task3.raw_matrix(f_test, be.kind)[:m_len]
            x = np.column_stack([spec, ph])
            z = np.divide(x - be.mu, be.sd, out=np.zeros_like(x), where=be.sd > 1e-12)
            out = np.full(m_len, np.nan)
            out[mask] = np.maximum(0.0, be.intercept + z[mask] @ be.coefficients(eta))
            return out
        # Spectral-only ridge expert
        kind = task3.map_name(family)
        ex = eng.expert(train, sp, lead, kind, ())
        return ex.predict(f_test, lead, eta)[0]

    s_pred = _pred_expert(s_family, eta_s)
    p_pred = _pred_expert(p_family, eta_p)
    f_pred = _pred_expert(f_family, eta_f)

    # Reliability under stressed test inputs
    be_ref = fusion.get_block_expert(eng, train, sp, lead, "pooled_fusion_ridge")
    t, o = np.asarray(f_test["t"], float), np.asarray(f_test["o"], float)
    u = np.minimum(t, be_ref.stats["t_cap"]) / 600.0
    time_block = np.column_stack([u, u * u] + [np.maximum(0.0, u - k) for k in fusion.KNOTS])
    o_med = np.interp(t, be_ref.stats["grid"], be_ref.stats["o_med"])
    ph_all = np.column_stack(
        [
            time_block,
            np.column_stack(
                [
                    o / be_ref.stats["o_ref"],
                    (o - o_med) / be_ref.stats["o_ref"],
                    (fusion.trailing_difference(o, 20) * gamma_rate) / be_ref.stats["q_ref"],
                    (fusion.trailing_difference(o, 60) * gamma_rate) / be_ref.stats["q_ref"],
                ]
            ),
        ]
    )
    exceed = np.maximum(0.0, np.maximum((ph_all - be_ref.hi) / be_ref.span, (be_ref.lo - ph_all) / be_ref.span))
    d_phase = np.nanmax(exceed, axis=1)
    d_spec = np.maximum(0.0, (fusion.clip_run(f_test["clip"]) - be_ref.clip_med) / be_ref.clip_scale)
    r_p = 1.0 / (1.0 + fusion.GATE_K * d_phase)
    r_s = 1.0 / (1.0 + fusion.GATE_K * d_spec)

    n = len(s_pred)
    gated, weights, _ = fusion.combine_predictions(
        s_pred[:n], p_pred[:n], f_pred[:n], r_p[:n], r_s[:n], prefer_fusion
    )
    ones = np.ones(n)
    ungated, _, _ = fusion.combine_predictions(
        s_pred[:n], p_pred[:n], f_pred[:n], ones, ones, prefer_fusion
    )
    return gated, ungated, s_pred[:n], r_p[:n], r_s[:n]


MODELS = (
    "hgb_process", "hgb_process_spectra", "v3_gate", "v3_no_reliability",
    "hard_switch_hgb_s", "hard_switch_hgb_joint", "hard_switch_joint_s",
)
CONTRASTS = tuple((m, b) for m in MODELS[4:] for b in ("v3_gate", "hgb_process"))


def summarize(folds, cohort):
    per_heat = {h: folds[h]["mae"] for h in cohort}
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        deltas = [per_heat[h][candidate] - per_heat[h][baseline] for h in cohort]
        wins = sum(d < -1e-12 for d in deltas)
        losses = sum(d > 1e-12 for d in deltas)
        contrasts[f"{candidate}_vs_{baseline}"] = dict(
            delta_mean=float(np.mean(deltas)), wins=wins, losses=losses,
            ties=len(cohort)-wins-losses,
            p_exploratory=float(sign_flip_p(deltas)) if len(cohort) > 1 else None,
        )
    return dict(heats=list(cohort), rows=sum(folds[h]["rows"] for h in cohort),
                mae={m: float(np.mean([per_heat[h][m] for h in cohort])) for m in MODELS},
                contrasts=contrasts)


def main():
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    report = load(RESULTS / "baseline_report.json")
    published = load(ARCHIVE / "task3" / "step3_nested_benchmark.json")
    reference = load(RESULTS / "phase3_diagnostics.json")["stress_tests"]
    cfgs = {(r["species"], r["heat"]): tuple(r["selected"])
            for r in report["selections"] if r["model"] == "short_window_process"}
    heats = load_heats()
    features = task3.feature_set({h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()})
    proc = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    joint = {h: np.column_stack((proc[h], features[h]["enh"])) for h in heats}
    eng = task3.Predictor(heats, fusion.attach_process(features, heats), {s: [] for s in SPECIES}, {})
    out = dict(threshold=TAU, warmup_rows=59, reference_max_abs_error=0.0, species={})
    ref_models = {
        "hgb_process": ("hgb_spec_vs_proc", "per_heat_ctrl"),
        "hgb_process_spectra": ("hgb_spec_vs_proc", "per_heat_treat"),
        "v3_gate": ("v3_gate_vs_neutral", "per_heat_treat"),
        "v3_no_reliability": ("v3_gate_vs_neutral", "per_heat_ctrl"),
    }
    with np.load(RESULTS / "ablation_spectral_predictions.npz", allow_pickle=False) as cache:
        for sp in SPECIES:
            by_case = {case: {} for case, *_ in SCENARIOS}
            for h in HEATS:
                lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                train = tuple(k for k in HEATS if k != h)
                y = heats[h].gas[sp][lead:]
                matched = cache[f"{sp}__{h}__matched"]
                train_y = [heats[k].gas[sp][lead:] for k in train]
                n_tot = sum(map(len, train_y))
                weights = np.concatenate([np.full(len(v), n_tot / (len(train) * len(v))) for v in train_y])
                kwargs = dict(max_leaf_nodes=cfgs[sp, h][1], min_samples_leaf=40,
                              max_iter=120, learning_rate=0.06, l2_regularization=1,
                              early_stopping=False, random_state=2026)
                hp, hj = [HistGradientBoostingRegressor(**kwargs).fit(
                    np.concatenate([x[k][:-lead] for k in train]), np.concatenate(train_y),
                    sample_weight=weights) for x in (proc, joint)]
                for case, _, gamma, o2_scale, sat_frac, drop_frac in SCENARIOS:
                    if h not in REG9 and case != "clean":
                        continue
                    t, o = heats[h].t / gamma, heats[h].o * o2_scale
                    x = process_features(t, o, dynamic=False)[:-lead]
                    f = apply_v3_stress(features[h], t, o, gamma=gamma,
                                        sat_frac=sat_frac, drop_frac=drop_frac)
                    g, u, s, rp, rs = predict_v3_with_spectral(eng, train, h, f, sp, lead, gamma_rate=gamma)
                    available = f["enh_ok"][:-lead]
                    p = np.maximum(0.0, hp.predict(x))
                    j = np.where(available, np.maximum(0.0, hj.predict(
                        np.column_stack((x, f["enh"][:-lead])))), p)
                    opt_ok = (rs >= TAU) & available
                    pick_joint = (rp < TAU) & opt_ok
                    pick_s = pick_joint & np.isfinite(s)
                    preds = (p, j, g, u, np.where(pick_s, s, p), np.where(pick_joint, j, p),
                             np.where(pick_s, s, np.where(opt_ok, j, p)))
                    mae = {m: errors(y, pred, matched)["mae"] for m, pred in zip(MODELS, preds)}
                    if h in REG9:
                        for m, (contrast, arm) in ref_models.items():
                            old = reference[sp][case][contrast][arm][h]
                            delta = abs(old - mae[m])
                            if delta >= 1e-9:
                                raise AssertionError(f"{sp} {h} {case} {m}: {mae[m]} vs archived {old}")
                            out["reference_max_abs_error"] = max(out["reference_max_abs_error"], delta)
                    m = matched.astype(bool)
                    s_rows = int(np.count_nonzero(m & pick_s))
                    j_rows = int(np.count_nonzero(m & pick_joint))
                    proc_rows = int(np.count_nonzero(m & ~pick_s & ~opt_ok))

                    def transitions(route):
                        route = route[m]
                        return int(np.count_nonzero(route[1:] != route[:-1]))

                    by_case[case][h] = dict(
                        rows=int(m.sum()), mae=mae,
                        spectral_rows=s_rows, joint_switch_rows=j_rows,
                        hs_s_switched_rows=s_rows, hs_j_switched_rows=j_rows,
                        hs_jps_proc_fallback_rows=proc_rows, hs_jps_spectral_rows=s_rows,
                        hs_jps_nondefault_rows=s_rows + proc_rows,
                        hs_s_transitions=transitions(pick_s),
                        hs_j_transitions=transitions(pick_joint),
                        hs_jps_transitions=transitions(np.where(pick_s, 2, np.where(opt_ok, 1, 0))),
                    )
                clear_fusion_caches(eng)
                print(f"Verified {sp} {h}", flush=True)
            out["species"][sp] = {
                case: dict(description=desc, per_heat=by_case[case], reg9=summarize(by_case[case], REG9))
                for case, desc, *_ in SCENARIOS
            }
            for name, cohort in (("all10", HEATS), ("h05", ("h05",))):
                out["species"][sp]["clean"][name] = summarize(by_case["clean"], cohort)
    (RESULTS / "hard_switch_ablation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Maximum absolute reference discrepancy: {out['reference_max_abs_error']:.2g}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
