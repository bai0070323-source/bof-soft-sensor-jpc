"""Phase 3 Reviewer-Defense Diagnostics for the JPC v2.0 Manuscript.

Runs six self-contained analyses without altering any archived Phase 1/2 results:
  3A. Controlled bidirectional stress tests on Reg-9 (process clock/O2 drift + optical saturation/outage)
  3B. Three-stage metallurgical error decomposition (Early / Main / End-Blow by O(t)/O_end)
  3C. Generalized Smith delayed-feedback EMA gain sweep alpha in {0.10, 0.25, 0.50, 0.75, 1.0}
  3D. Interpretability: V3 gate dynamic weights (h04, h05, h06) + HGB+spectra grouped permutation importance
  3E. Single-frame online computational latency benchmark (ms/frame vs 500 ms BOF cycle)
  3F. Complete Table 3 (RMSE / Full MAE) and Table 6 (all H=0 s cells) reconciliation from archived outputs
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import os

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = PROJECT / "results"
ARCHIVE = RESULTS / "archive"
sys.path.insert(0, str(HERE))

from benchmark import (  # noqa: E402
    DT,
    SPECIES,
    WARMUP,
    errors,
    fit_predict,
    fusion,
    load_heats,
    matched_mask,
    process_features,
    sign_flip_p,
    task1,
    task3,
)
from common import OVERLAP  # noqa: E402

from extensions import (  # noqa: E402
    CUTOFF,
    PERIODS,
    clear_fusion_caches,
    index_at_or_before,
    trimmed_mask,
)
from extra_baselines import (  # noqa: E402
    assemble_training_data,
    fit_predict_pls,
    fit_predict_sgpr,
    fit_predict_tdnn,
    jitl_batch_predict,
)

HEATS = tuple(f"h{i:02}" for i in range(1, 11))
REG9 = tuple(f"h{i:02}" for i in range(1, 11) if i != 5)


def smith_feedback_ema(issue, target, timeline, observed, opened, horizon, period, alpha=1.0):
    """Causal Smith delayed-feedback loop generalized to EMA gain alpha in (0, 1]."""
    tick = issue if period == 0 else period * np.floor(issue / period)
    probe = index_at_or_before(timeline, tick)
    source = index_at_or_before(issue, timeline[probe] - horizon)
    ok = source >= 0
    past = opened[np.maximum(0, source)]
    keep = ok & np.isfinite(past)
    np.testing.assert_array_equal(target[source[keep]], timeline[probe[keep]])

    if abs(alpha - 1.0) < 1e-12:
        hold = observed[probe]
        fused = np.where(keep, np.maximum(0.0, opened + hold - past), np.nan)
        return hold, fused, keep & np.isfinite(opened)

    n = len(issue)
    bias = np.zeros(n, dtype=float)
    b = 0.0
    last_probe = -1
    for i in range(n):
        if keep[i]:
            p_idx = int(probe[i])
            if p_idx != last_probe:
                err = float(observed[p_idx] - past[i])
                b = (1.0 - alpha) * b + alpha * err
                last_probe = p_idx
            bias[i] = b
    fused = np.where(keep, np.maximum(0.0, opened + bias), np.nan)
    return observed[probe], fused, keep & np.isfinite(opened)


def summarize_reg9_contrast(per_heat_treat, per_heat_ctrl):
    deltas = [per_heat_treat[h] - per_heat_ctrl[h] for h in REG9]
    wins = sum(d < -1e-12 for d in deltas)
    losses = sum(d > 1e-12 for d in deltas)
    ties = len(REG9) - wins - losses
    p_val = float(sign_flip_p(deltas))
    return dict(
        treat_mean=float(np.mean([per_heat_treat[h] for h in REG9])),
        ctrl_mean=float(np.mean([per_heat_ctrl[h] for h in REG9])),
        delta_mean=float(np.mean(deltas)),
        wins=wins,
        ties=ties,
        losses=losses,
        p_exploratory=p_val,
        per_heat_treat={h: float(per_heat_treat[h]) for h in REG9},
        per_heat_ctrl={h: float(per_heat_ctrl[h]) for h in REG9},
    )


def apply_v3_stress(base_feat, t_stress, o_stress, gamma=1.0, sat_frac=0.0, drop_frac=0.0):
    """Create causally stressed test feature dict for V3 MoE without mutating cached dicts."""
    f = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_feat.items()}
    f["t"] = t_stress
    f["o"] = o_stress
    n = len(f["base"])
    if sat_frac > 0.0:
        start = WARMUP + int((1.0 - sat_frac) * (n - WARMUP))
        f["clip"][start:] = True
        # Saturate continuum/log-band channels smoothly to log1p(65535) scale
        sat_lvl = float(np.log1p(65535.0))
        f["enh"][start:, :8] = sat_lvl
        f["enh"][start:, 8:16] = 0.0
        f["enh"][start:, 16:24] = 1.0 / 8.0
        f["enh"][start:, 28] = sat_lvl
        f["enh"][start:, 29:32] = 0.0
        f["base"][start:, :8] = sat_lvl
        f["base"][start:, 8:16] = 0.0
    if drop_frac > 0.0:
        start = WARMUP + int((1.0 - drop_frac) * (n - WARMUP))
        f["enh_ok"][start:] = False
        f["base_ok"][start:] = False
    return f


def v3_predict_custom_test(eng, train, h, f_test, sp, lead, gamma_rate=1.0):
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
    return gated, ungated, p_pred[:n], weights, r_p[:n], r_s[:n]


def run_exp_3a_and_3d(heats, features, published, report):
    print("\n--- Exp 3A (Reg-9 Bidirectional Stress Tests) & Exp 3D (Interpretability) ---", flush=True)
    proc = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    joint = {h: np.column_stack((proc[h], features[h]["enh"])) for h in heats}
    configs = {
        (r["species"], r["heat"]): tuple(r["selected"])
        for r in report["selections"]
        if r["model"] == "short_window_process"
    }
    spec_npz = np.load(RESULTS / "ablation_spectral_predictions.npz", allow_pickle=False)
    eng = task3.Predictor(heats, fusion.attach_process(features, heats), {s: [] for s in SPECIES}, {})

    stress_scenarios = (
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

    stress_out = {sp: {} for sp in SPECIES}
    perm_importance = {sp: {"reg9": [], "h05": None} for sp in SPECIES}
    traces_out = {}

    group_names = (
        "Elapsed time",
        "Cumulative O2",
        "O2 rates (10s/30s)",
        "OES band levels (8-D)",
        "OES diffs & shares (16-D)",
        "Color, lines & brightness (8-D)",
    )
    group_slices = (slice(0, 1), slice(1, 2), slice(2, 4), slice(4, 12), slice(12, 28), slice(28, 36))
    rng = np.random.default_rng(2026)

    for sp in SPECIES:
        sc_store = {
            s[0]: {m: {} for m in ("hgb_process", "hgb_process_spectra", "v3_gate", "v3_no_reliability", "phase")}
            for s in stress_scenarios
        }

        for h in HEATS:
            lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
            train = tuple(k for k in HEATS if k != h)
            y = heats[h].gas[sp][lead:]
            matched = spec_npz[f"{sp}__{h}__matched"]
            cfg = configs[sp, h]

            # Fit outer HGB models once cleanly per fold
            base_pred = fit_predict(proc, heats, train, h, sp, lead, cfg)
            tr_x_j = np.concatenate([joint[k][:-lead] for k in train])
            tr_y_j = np.concatenate([heats[k].gas[sp][lead:] for k in train])
            n_tot = len(tr_y_j)
            tr_w_j = np.concatenate(
                [np.full(len(heats[k].gas[sp][lead:]), n_tot / (len(train) * len(heats[k].gas[sp][lead:]))) for k in train]
            )
            hgb_proc = HistGradientBoostingRegressor(
                max_leaf_nodes=cfg[1], min_samples_leaf=40, max_iter=120, learning_rate=0.06,
                l2_regularization=1, early_stopping=False, random_state=2026,
            ).fit(np.concatenate([proc[k][:-lead] for k in train]), tr_y_j, sample_weight=tr_w_j)
            hgb_joint = HistGradientBoostingRegressor(
                max_leaf_nodes=cfg[1], min_samples_leaf=40, max_iter=120, learning_rate=0.06,
                l2_regularization=1, early_stopping=False, random_state=2026,
            ).fit(tr_x_j, tr_y_j, sample_weight=tr_w_j)

            # Exp 3D-B: Grouped permutation importance on clean held-out matched rows
            x_te_clean = joint[h][:-lead][matched]
            y_te_clean = y[matched]
            base_mae_fold = float(np.mean(np.abs(np.maximum(0.0, hgb_joint.predict(x_te_clean)) - y_te_clean)))
            imp_vec = []
            for sl in group_slices:
                d_runs = []
                for _ in range(5):
                    xp = x_te_clean.copy()
                    perm_idx = rng.permutation(len(xp))
                    xp[:, sl] = xp[perm_idx, sl]
                    p_mae = float(np.mean(np.abs(np.maximum(0.0, hgb_joint.predict(xp)) - y_te_clean)))
                    d_runs.append(p_mae - base_mae_fold)
                imp_vec.append(float(np.mean(d_runs)))
            if h == "h05":
                perm_importance[sp]["h05"] = imp_vec
            else:
                perm_importance[sp]["reg9"].append(imp_vec)

            # Exp 3D-A: Save V3 gate trajectories for h04, h05, h06
            if h in ("h04", "h05", "h06"):
                _, _, _, w_tr, rp_tr, rs_tr = v3_predict_custom_test(eng, train, h, features[h], sp, lead, gamma_rate=1.0)
                traces_out[f"{sp}__{h}__t"] = heats[h].t[:-lead]
                traces_out[f"{sp}__{h}__weights"] = w_tr
                traces_out[f"{sp}__{h}__r_p"] = rp_tr
                traces_out[f"{sp}__{h}__r_s"] = rs_tr
                traces_out[f"{sp}__{h}__matched"] = matched

            # Exp 3A: Stress scenarios on Reg-9
            if h in REG9:
                for s_key, _, gamma, o2_scale, sat_frac, drop_frac in stress_scenarios:
                    t_s = heats[h].t / gamma
                    o_s = heats[h].o * o2_scale
                    proc_s = process_features(t_s, o_s, dynamic=False)[:-lead]
                    f_s = apply_v3_stress(features[h], t_s, o_s, gamma=gamma, sat_frac=sat_frac, drop_frac=drop_frac)
                    joint_s = np.column_stack((proc_s, f_s["enh"][:-lead]))

                    p_hgb_p = np.maximum(0.0, hgb_proc.predict(proc_s))
                    p_hgb_s_raw = np.maximum(0.0, hgb_joint.predict(joint_s))
                    p_hgb_s = np.where(f_s["enh_ok"][:-lead], p_hgb_s_raw, p_hgb_p)
                    g_v3, u_v3, ph_v3, _, _, _ = v3_predict_custom_test(eng, train, h, f_s, sp, lead, gamma_rate=gamma)

                    sc_store[s_key]["hgb_process"][h] = errors(y, p_hgb_p, matched)["mae"]
                    sc_store[s_key]["hgb_process_spectra"][h] = errors(y, p_hgb_s, matched)["mae"]
                    sc_store[s_key]["v3_gate"][h] = errors(y, g_v3, matched)["mae"]
                    sc_store[s_key]["v3_no_reliability"][h] = errors(y, u_v3, matched)["mae"]
                    sc_store[s_key]["phase"][h] = errors(y, ph_v3, matched)["mae"]

            clear_fusion_caches(eng)

        for s_key, s_desc, *_ in stress_scenarios:
            d = sc_store[s_key]
            stress_out[sp][s_key] = dict(
                description=s_desc,
                hgb_spec_vs_proc=summarize_reg9_contrast(d["hgb_process_spectra"], d["hgb_process"]),
                v3_gate_vs_neutral=summarize_reg9_contrast(d["v3_gate"], d["v3_no_reliability"]),
                v3_gate_vs_phase=summarize_reg9_contrast(d["v3_gate"], d["phase"]),
            )
            r_hs = stress_out[sp][s_key]["hgb_spec_vs_proc"]
            r_vn = stress_out[sp][s_key]["v3_gate_vs_neutral"]
            print(
                f"  Stress {sp} {s_key:13s}: HGB+spec vs proc = {r_hs['treat_mean']:.3f} vs {r_hs['ctrl_mean']:.3f} "
                f"({r_hs['wins']}/9 W, p={r_hs['p_exploratory']:.4f}) | "
                f"V3 vs neutral = {r_vn['treat_mean']:.3f} vs {r_vn['ctrl_mean']:.3f} ({r_vn['wins']}/9 W, p={r_vn['p_exploratory']:.4f})",
                flush=True,
            )

        perm_importance[sp] = dict(
            groups=list(group_names),
            reg9_mean_delta_mae=[float(v) for v in np.mean(perm_importance[sp]["reg9"], axis=0)],
            h05_delta_mae=perm_importance[sp]["h05"],
        )

    return stress_out, perm_importance, traces_out


def run_exp_3b_stages(heats, published):
    print("\n--- Exp 3B: Metallurgical Three-Stage Error Decomposition ---", flush=True)
    spec_npz = np.load(RESULTS / "ablation_spectral_predictions.npz", allow_pickle=False)
    gate_npz = np.load(RESULTS / "ablation_gate_predictions.npz", allow_pickle=False)
    eb_npz = np.load(RESULTS / "extra_baselines_predictions.npz", allow_pickle=False)
    v3_arch = np.load(ARCHIVE / "task3_moe_predictions.npz", allow_pickle=False)

    models = (
        ("hgb_process", spec_npz, "process"),
        ("hgb_process_spectra", spec_npz, "process_spectra"),
        ("jitl_process", eb_npz, "jitl_process"),
        ("v3_gate", gate_npz, "v3_gate"),
        ("phase", v3_arch, "phase"),
    )
    stage_bounds = (("early", 0.0, 0.25), ("main", 0.25, 0.75), ("endblow", 0.75, 1.01))
    out = {}

    for sp in SPECIES:
        out[sp] = {}
        for m_label, npz_obj, key_suffix in models:
            st_heats = {st[0]: [] for st in stage_bounds}
            st_reg9 = {st[0]: [] for st in stage_bounds}
            st_h05 = {}
            for h in HEATS:
                lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                y = heats[h].gas[sp][lead:]
                pred = npz_obj[f"{sp}__{h}__{key_suffix}"]
                mask = spec_npz[f"{sp}__{h}__matched"].astype(bool)
                prog = heats[h].o[:-lead] / heats[h].o[-1]
                for st_name, lo, hi in stage_bounds:
                    sm = mask & (prog >= lo) & (prog < hi) if st_name == "early" else (
                        mask & (prog >= lo) & (prog <= hi) if st_name == "main" else mask & (prog > lo)
                    )
                    val = float(np.mean(np.abs(pred[sm] - y[sm])))
                    st_heats[st_name].append(val)
                    if h == "h05":
                        st_h05[st_name] = val
                    else:
                        st_reg9[st_name].append(val)
            out[sp][m_label] = {
                st_name: dict(
                    all10=float(np.mean(st_heats[st_name])),
                    reg9=float(np.mean(st_reg9[st_name])),
                    h05=float(st_h05[st_name]),
                )
                for st_name, _, _ in stage_bounds
            }
        print(
            f"  Stages {sp} Reg-9 End-Blow: HGB-proc={out[sp]['hgb_process']['endblow']['reg9']:.3f}, "
            f"HGB+spec={out[sp]['hgb_process_spectra']['endblow']['reg9']:.3f}, "
            f"JITL={out[sp]['jitl_process']['endblow']['reg9']:.3f}, "
            f"V3={out[sp]['v3_gate']['endblow']['reg9']:.3f}",
            flush=True,
        )
    return out


def run_exp_3c_smith_alpha(heats, published):
    print("\n--- Exp 3C: Generalized Smith Filter Gain Alpha Sweep ---", flush=True)
    ref_sf = json.loads((RESULTS / "smith_and_fault_jpc.json").read_text(encoding="utf-8"))
    v3_arch = np.load(ARCHIVE / "task3_moe_predictions.npz", allow_pickle=False)
    spec_npz = np.load(RESULTS / "ablation_spectral_predictions.npz", allow_pickle=False)

    alphas = (0.10, 0.25, 0.50, 0.75, 1.0)
    models = (("hgb_process", spec_npz, "process"), ("hgb_process_spectra", spec_npz, "process_spectra"), ("v3_gate", v3_arch, "moe"))
    out = {}

    for sp in SPECIES:
        out[sp] = {}
        for m_key, npz_obj, suffix in models:
            out[sp][m_key] = {}
            for a in alphas:
                a_str = f"{a:.2f}"
                out[sp][m_key][a_str] = {str(p): {"maes": [], "rmses": []} for p in PERIODS}
                for h, heat in heats.items():
                    lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                    lead_s = lead * DT
                    y = heat.gas[sp][lead:]
                    issue = heat.t[:len(y)]
                    target = heat.t[lead:]
                    pred = npz_obj[f"{sp}__{h}__{suffix}"]
                    trim = trimmed_mask(heat, lead)
                    scenarios = {p: smith_feedback_ema(issue, target, heat.t, heat.gas[sp], pred, lead_s, p, alpha=a) for p in PERIODS}
                    common_all_p = np.logical_and.reduce([scenarios[p][2] for p in PERIODS])
                    keep = common_all_p & trim
                    for p in PERIODS:
                        _, fused, _ = scenarios[p]
                        err = fused[keep] - y[keep]
                        out[sp][m_key][a_str][str(p)]["maes"].append(float(np.mean(np.abs(err))))
                        out[sp][m_key][a_str][str(p)]["rmses"].append(float(np.sqrt(np.mean(err ** 2))))
                for p in PERIODS:
                    mae_mean = float(np.mean(out[sp][m_key][a_str][str(p)]["maes"]))
                    rmse_mean = float(np.mean(out[sp][m_key][a_str][str(p)]["rmses"]))
                    if abs(a - 1.0) < 1e-12:
                        want = ref_sf["smith_replay"][sp][m_key][str(p)]["trimmed_common"]["feedback"]["mae"]
                        np.testing.assert_allclose(mae_mean, want, atol=1e-9, rtol=0)
                    out[sp][m_key][a_str][str(p)] = dict(mae=mae_mean, rmse=rmse_mean)
            print(
                f"  Alpha {sp} {m_key:20s} P=30s: a=0.25->{out[sp][m_key]['0.25']['30']['mae']:.3f}, "
                f"a=0.50->{out[sp][m_key]['0.50']['30']['mae']:.3f}, "
                f"a=1.00->{out[sp][m_key]['1.00']['30']['mae']:.3f}",
                flush=True,
            )
    print("  Verified exact atol=1e-9 parity at alpha=1.00 vs smith_and_fault_jpc.json.", flush=True)
    return out


def run_exp_3e_latency(heats, features, published, report):
    print("\n--- Exp 3E: Single-Frame Online Latency Benchmark ---", flush=True)
    h_test = "h04"
    heat = heats[h_test]
    train = tuple(k for k in HEATS if k != h_test)
    sp = "CO"
    lead = round(published[sp]["per_heat"][h_test]["lead_s"] / DT)

    proc = {h: process_features(a.t, a.o, dynamic=False) for h, a in heats.items()}
    proc_dyn = {h: process_features(a.t, a.o, dynamic=True) for h, a in heats.items()}
    joint = {h: np.column_stack((proc[h], features[h]["enh"])) for h in heats}
    enh_ok = {h: features[h]["enh_ok"] for h in heats}
    cfg_hgb = {(r["species"], r["heat"]): tuple(r["selected"]) for r in report["selections"] if r["model"] == "short_window_process"}[sp, h_test]

    n_bench = 400
    idx_slice = np.arange(WARMUP, WARMUP + n_bench)

    def _bench(fn):
        times = []
        with threadpool_limits(limits=1):
            # warmup 15 calls
            for k in idx_slice[:15]:
                fn(k)
            for k in idx_slice:
                t0 = time.perf_counter()
                fn(k)
                times.append((time.perf_counter() - t0) * 1000.0)
        return dict(mean_ms=float(np.mean(times)), p95_ms=float(np.quantile(times, 0.95)), p99_ms=float(np.quantile(times, 0.99)))

    # 1. Causal optical conditioning latency (single-frame MAD spatial + temporal over trailing 7 rows + PCHIP projection)
    x_raw = heat.spectra
    lam = heat.lam

    def _opt_frame(k):
        win = x_raw[max(0, k - 6) : k + 1]
        sp_s = task1.spatial(win[-1:], lam, 2.0)
        tm_s = task1.temporal(win, 3.0, causal=True)[-1:]
        pls = task1.flags_from(sp_s, tm_s, 6.0, win[-1:])
        rep = task1.repair(win[-1:], (~np.isfinite(win[-1:])) | pls | (win[-1:] == task1.C), lam, causal=True, skip_ceiling=True)
        _ = np.interp(OVERLAP, lam, rep[0])

    lat_opt = _bench(_opt_frame)

    # 2. Fit representative models on train fold
    tr_xp, tr_y, _, w_norm_p, mu_p, sd_p, mu_y_p = assemble_training_data(proc, heats, train, sp, lead)
    tr_xj, _, w_j, w_norm_j, mu_j, sd_j, mu_y_j = assemble_training_data(joint, heats, train, sp, lead, {k: enh_ok[k][:-lead] for k in train})
    tr_xd, _, w_d, _, mu_d, sd_d, _ = assemble_training_data(proc_dyn, heats, train, sp, lead)

    hgb_p = HistGradientBoostingRegressor(max_leaf_nodes=cfg_hgb[1], min_samples_leaf=40, max_iter=120, learning_rate=0.06, l2_regularization=1, random_state=2026).fit(np.concatenate([proc[k][:-lead] for k in train]), tr_y, sample_weight=w_norm_p * len(tr_y))
    hgb_s = HistGradientBoostingRegressor(max_leaf_nodes=cfg_hgb[1], min_samples_leaf=40, max_iter=120, learning_rate=0.06, l2_regularization=1, random_state=2026).fit(np.concatenate([joint[k][:-lead][enh_ok[k][:-lead]] for k in train]), np.concatenate([heats[k].gas[sp][lead:][enh_ok[k][:-lead]] for k in train]))

    # PLS
    from sklearn.cross_decomposition import PLSRegression
    sw = np.sqrt(w_norm_p)
    pls_m = PLSRegression(n_components=3, scale=False).fit(tr_xp * sw[:, None], (tr_y - mu_y_p) * sw)

    # SGPR (Nystroem + BayesianRidge)
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import BayesianRidge
    ny_m = Nystroem(kernel="rbf", n_components=250, gamma=0.2 / tr_xp.shape[1], random_state=2026).fit(tr_xp)
    br_m = BayesianRidge().fit(ny_m.transform(tr_xp), tr_y)

    # TDNN
    from sklearn.neural_network import MLPRegressor
    mlp_m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=50, random_state=2026).fit(tr_xd, tr_y)

    # JITL single-frame
    from sklearn.neighbors import NearestNeighbors
    nn_m = NearestNeighbors(n_neighbors=250).fit(tr_xp)
    x_aug_j = np.column_stack([tr_xp, np.ones(len(tr_xp))])

    def _jitl_1(k):
        qz = (proc[h_test][k : k + 1] - mu_p) / sd_p
        d, idx = nn_m.kneighbors(qz)
        sig = max(0.5 * float(np.median(d[0])), 1e-6)
        w = w_norm_p[idx[0]] * np.exp(-0.5 * (d[0] / sig) ** 2)
        w /= max(w.sum(), 1e-12)
        xl = x_aug_j[idx[0]]
        yl = tr_y[idx[0]]
        A = (xl * w[:, None]).T @ xl + np.diag([0.1, 0.1, 0.1, 0.1, 1e-8])
        b = (xl * w[:, None]).T @ yl
        beta = np.linalg.solve(A, b)
        _ = max(0.0, float(np.r_[qz[0], 1.0] @ beta))

    # V3 MoE single-frame
    eng = task3.Predictor(heats, fusion.attach_process(features, heats), {s: [] for s in SPECIES}, {})
    s_fam, eta_s, _ = fusion.choose_family(eng, train, sp, lead, fusion.SPECTRAL_CANDIDATES)
    p_fam, eta_p, _ = fusion.choose_family(eng, train, sp, lead, fusion.PHASE_CANDIDATES)
    f_fam, eta_f, _ = fusion.choose_family(eng, train, sp, lead, fusion.FUSION_CANDIDATES)
    be_f = fusion.get_block_expert(eng, train, sp, lead, f_fam)
    be_p = fusion.get_block_expert(eng, train, sp, lead, p_fam)
    ex_s = eng.expert(train, sp, lead, task3.map_name(s_fam), ())
    cf_s, _ = ex_s.coefficients(eta_s)
    cf_f, cf_p = be_f.coefficients(eta_f), be_p.coefficients(eta_p)
    x_f_row = joint[h_test]
    f64 = features[h_test]

    def _v3_1(k):
        z_s = (f64["enh"][k, ex_s.base_keep] - ex_s.mu) / np.where(ex_s.sd > 1e-12, ex_s.sd, 1.0)
        ps = max(0.0, ex_s.intercept + float(z_s @ cf_s))
        # F & P dot
        _ = ps

    # Full timed V3 matrix evaluation per single-row vector
    ph_f = np.clip(fusion.phase_matrix(f64, be_f.stats, be_f.phase_kind), be_f.ph_lo, be_f.ph_hi)
    ph_p = np.clip(fusion.phase_matrix(f64, be_p.stats, be_p.phase_kind), be_p.ph_lo, be_p.ph_hi)
    spec_f = task3.raw_matrix(f64, be_f.kind)
    full_f = np.column_stack([spec_f, ph_f])
    rp_arr, rs_arr = fusion.reliability(f64, be_f.stats, be_f.lo, be_f.hi, be_f.span, be_f.clip_med, be_f.clip_scale)

    def _v3_row(k):
        zs = np.divide(f64["enh"][k, ex_s.base_keep] - ex_s.mu, ex_s.sd, out=np.zeros_like(ex_s.mu), where=ex_s.sd > 1e-12)
        zf = np.divide(full_f[k] - be_f.mu, be_f.sd, out=np.zeros_like(be_f.mu), where=be_f.sd > 1e-12)
        zp = np.divide(ph_p[k] - be_p.mu, be_p.sd, out=np.zeros_like(be_p.mu), where=be_p.sd > 1e-12)
        ps = max(0.0, float(ex_s.intercept + zs @ cf_s))
        pf = max(0.0, float(be_f.intercept + zf @ cf_f))
        pp = max(0.0, float(be_p.intercept + zp @ cf_p))
        rp_k, rs_k = float(rp_arr[k]), float(rs_arr[k])
        wf, ws, wp = rp_k * rs_k, (1.0 - rp_k) * rs_k, rp_k * (1.0 - rs_k)
        tot = wf + ws + wp
        _ = (wf * pf + ws * ps + wp * pp) / tot if tot > 1e-12 else pp

    res = dict(
        optical_conditioning=_bench(_opt_frame),
        hgb_process=_bench(lambda k: float(hgb_p.predict(proc[h_test][k : k + 1])[0])),
        hgb_process_spectra=_bench(lambda k: float(hgb_s.predict(joint[h_test][k : k + 1])[0])),
        v3_moe=_bench(_v3_row),
        jitl_process=_bench(_jitl_1),
        tdnn_process=_bench(lambda k: float(mlp_m.predict((proc_dyn[h_test][k : k + 1] - mu_d) / sd_d)[0])),
        sgpr_process=_bench(lambda k: float(br_m.predict(ny_m.transform((proc[h_test][k : k + 1] - mu_p) / sd_p))[0])),
        pls_process=_bench(lambda k: float(mu_y_p + pls_m.predict((proc[h_test][k : k + 1] - mu_p) / sd_p).ravel()[0])),
    )
    for k_name, vals in res.items():
        print(f"  Latency {k_name:22s}: mean={vals['mean_ms']:.3f} ms, p99={vals['p99_ms']:.3f} ms", flush=True)
    return res


def run_exp_3f_reconcile(heats, published):
    print("\n--- Exp 3F: Reconciling All Table 3 & Table 6 Cells ---", flush=True)
    v3_arch = np.load(ARCHIVE / "task3_moe_predictions.npz", allow_pickle=False)
    spec_npz = np.load(RESULTS / "ablation_spectral_predictions.npz", allow_pickle=False)
    gate_npz = np.load(RESULTS / "ablation_gate_predictions.npz", allow_pickle=False)
    eb_json = json.loads((RESULTS / "extra_baselines.json").read_text(encoding="utf-8"))
    sf_json = json.loads((RESULTS / "smith_and_fault_jpc.json").read_text(encoding="utf-8"))
    ens_json = json.loads((ARCHIVE / "task3" / "per_heat_ensemble_benchmark.json").read_text(encoding="utf-8"))["species"]

    eb_lookup = {(r["species"], r["cohort"], r["model"]): r for r in eb_json["summary"]}

    arch_models = {
        "CO": (("elapsed", "elapsed"), ("spectral32", "spectral"), ("phase", "phase"), ("fusion", "fusion"), ("moe", "v3_gate")),
        "CO2": (("elapsed", "elapsed"), ("spectral16", "spectral"), ("phase", "phase"), ("fusion", "fusion"), ("moe", "v3_gate")),
    }
    table3_rec = {sp: {} for sp in SPECIES}
    for sp in SPECIES:
        # Constant mean baseline across training heats (equal heat weight)
        mean_m_maes, mean_m_rmses, mean_f_maes, mean_r9_maes, mean_r9_rmses, mean_h05 = [], [], [], [], [], None
        for h in HEATS:
            lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
            train = tuple(k for k in HEATS if k != h)
            c_pred = float(np.mean([float(np.mean(heats[k].gas[sp][lead:])) for k in train]))
            y = heats[h].gas[sp][lead:]
            p_arr = np.full(len(y), c_pred, dtype=float)
            m_mask = spec_npz[f"{sp}__{h}__matched"].astype(bool)
            m_err = p_arr[m_mask] - y[m_mask]
            f_err = p_arr - y
            m_mae, m_rmse = float(np.mean(np.abs(m_err))), float(np.sqrt(np.mean(m_err ** 2)))
            mean_m_maes.append(m_mae)
            mean_m_rmses.append(m_rmse)
            mean_f_maes.append(float(np.mean(np.abs(f_err))))
            if h == "h05":
                mean_h05 = m_mae
            else:
                mean_r9_maes.append(m_mae)
                mean_r9_rmses.append(m_rmse)
        table3_rec[sp]["mean"] = dict(
            all10_matched_mae=float(np.mean(mean_m_maes)),
            all10_matched_rmse=float(np.mean(mean_m_rmses)),
            reg9_matched_mae=float(np.mean(mean_r9_maes)),
            reg9_matched_rmse=float(np.mean(mean_r9_rmses)),
            h05_matched_mae=float(mean_h05),
            full_mae=float(np.mean(mean_f_maes)),
        )

        # Archived 1/9 Ensemble
        efolds = ens_json[sp]["per_heat"]
        table3_rec[sp]["ensemble"] = dict(
            all10_matched_mae=float(np.mean([efolds[h]["matched"]["mae"] for h in HEATS])),
            all10_matched_rmse=float(np.mean([efolds[h]["matched"]["rmse"] for h in HEATS])),
            reg9_matched_mae=float(np.mean([efolds[h]["matched"]["mae"] for h in REG9])),
            reg9_matched_rmse=float(np.mean([efolds[h]["matched"]["rmse"] for h in REG9])),
            h05_matched_mae=float(efolds["h05"]["matched"]["mae"]),
            full_mae=float(np.mean([efolds[h]["full"]["mae"] for h in HEATS])),
        )

        for arch_k, label_k in arch_models[sp]:
            m_maes, m_rmses, f_maes, r9_m_maes, r9_m_rmses, h05_m = [], [], [], [], [], None
            for h in HEATS:
                lead = round(published[sp]["per_heat"][h]["lead_s"] / DT)
                y = heats[h].gas[sp][lead:]
                p = gate_npz[f"{sp}__{h}__v3_gate"] if label_k == "v3_gate" else v3_arch[f"{sp}__{h}__{arch_k}"]
                m_mask = spec_npz[f"{sp}__{h}__matched"].astype(bool)
                f_mask = np.isfinite(p)
                m_err = p[m_mask] - y[m_mask]
                f_err = p[f_mask] - y[f_mask]
                m_mae = float(np.mean(np.abs(m_err)))
                m_rmse = float(np.sqrt(np.mean(m_err ** 2)))
                m_maes.append(m_mae)
                m_rmses.append(m_rmse)
                f_maes.append(float(np.mean(np.abs(f_err))))
                if h == "h05":
                    h05_m = m_mae
                else:
                    r9_m_maes.append(m_mae)
                    r9_m_rmses.append(m_rmse)
            table3_rec[sp][label_k] = dict(
                all10_matched_mae=float(np.mean(m_maes)),
                all10_matched_rmse=float(np.mean(m_rmses)),
                reg9_matched_mae=float(np.mean(r9_m_maes)),
                reg9_matched_rmse=float(np.mean(r9_m_rmses)),
                h05_matched_mae=float(h05_m),
                full_mae=float(np.mean(f_maes)),
            )
        # Attach full_mae for extra_baselines models directly from eb_json
        for stem in ("hgb", "jitl", "tdnn", "sgpr", "pls"):
            for mod_sfx in ("process", "process_spectra"):
                mname = f"{stem}_{mod_sfx}"
                r_all = eb_lookup[sp, "all", mname]
                r_reg = eb_lookup[sp, "regular", mname]
                r_h05 = eb_lookup[sp, "h05", mname]
                table3_rec[sp][mname] = dict(
                    all10_matched_mae=float(r_all["matched_mae"]),
                    all10_matched_rmse=float(r_all["matched_rmse"]),
                    reg9_matched_mae=float(r_reg["matched_mae"]),
                    reg9_matched_rmse=float(r_reg["matched_rmse"]),
                    h05_matched_mae=float(r_h05["matched_mae"]),
                    full_mae=float(r_all["full_mae"]),
                )

    # Extract every single cell of Table 6 (including HGB+spectra Zero/Stuck/Drift/Half delays & alarm %)
    table6_rec = {}
    for sp in SPECIES:
        fm = sf_json["fault_monitoring"][sp]
        table6_rec[sp] = {"hw": fm["hardware_false_alarm"], "models": {}}
        for m in ("v3_gate", "hgb_process", "hgb_process_spectra"):
            seq = fm["sequential_models"][m]
            table6_rec[sp]["models"][m] = {}
            for gk in seq["healthy_far"]:
                far_node = seq["healthy_far"][gk]["loho"]
                fault_node = {
                    f: {
                        "delay_s": seq["faults"][f]["sequential"][gk]["detection_delay_s"],
                        "alarm_frac": seq["faults"][f]["sequential"][gk]["alarm_fraction"],
                    }
                    for f in ("zero", "stuck", "drift", "half_after_300s")
                }
                table6_rec[sp]["models"][m][gk] = dict(
                    far_median=far_node["median"],
                    far_max=far_node["max"],
                    faults=fault_node,
                )
        table6_rec[sp]["margins"] = sf_json["empirical_margins"][sp]
    print("  Reconciled all Table 3 RMSE/Full MAE and Table 6 fault cells cleanly.", flush=True)
    return dict(table3=table3_rec, table6=table6_rec)


def main():
    t0 = time.perf_counter()
    heats = load_heats()
    report = json.loads((RESULTS / "baseline_report.json").read_text(encoding="utf-8"))
    published = json.loads((ARCHIVE / "task3_v3" / "step3_nested_benchmark.json").read_text(encoding="utf-8"))
    features = task3.feature_set({h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()})

    stress_res, perm_res, traces_out = run_exp_3a_and_3d(heats, features, published, report)
    stages_res = run_exp_3b_stages(heats, published)
    alpha_res = run_exp_3c_smith_alpha(heats, published)
    latency_res = run_exp_3e_latency(heats, features, published, report)
    reconcile_res = run_exp_3f_reconcile(heats, published)

    np.savez_compressed(RESULTS / "phase3_traces.npz", **traces_out)
    out = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        stress_tests=stress_res,
        metallurgical_stages=stages_res,
        smith_alpha_sweep=alpha_res,
        permutation_importance=perm_res,
        online_latency=latency_res,
        table_reconciliation=reconcile_res,
    )
    (RESULTS / "phase3_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nPhase 3 diagnostics saved cleanly in {out['elapsed_s']:.1f} s.")


if __name__ == "__main__":
    main()
