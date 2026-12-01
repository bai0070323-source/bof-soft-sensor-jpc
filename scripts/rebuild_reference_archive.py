"""Reproduce the attached V3 benchmark, then audit frozen-expert feedback and routing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

PERIODS = (0, 30, 60, 120)
SHARPNESS = (1, 2, 3, 5, 10)
CUTOFF = {"h05": 752, "h07": 1435}
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def metrics(truth, pred, mask):
    use = mask & np.isfinite(pred)
    assert use.any()
    err = pred[use]-truth[use]
    return {"rows": int(use.sum()), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt(np.square(err).mean()))}


def summaries(per_heat):
    return {"heats": len(per_heat), "rows": sum(x["rows"] for x in per_heat.values()),
            **{k: float(np.mean([x[k] for x in per_heat.values()])) for k in ("mae", "rmse")},
            "by_heat": per_heat}


def index_at_or_before(t, query):
    return np.searchsorted(t, query, side="right")-1


def feedback(issue, target, timeline, observed, opened, horizon, period):
    """Look up G at its acquisition timestamp, not at the archived target-row index."""
    tick = issue if period == 0 else period*np.floor(issue/period)
    probe = index_at_or_before(timeline, tick)
    source = index_at_or_before(issue, timeline[probe]-horizon)
    ok = source >= 0
    past = opened[np.maximum(0, source)]
    keep = ok & np.isfinite(past)
    assert np.all(timeline[probe] <= issue)
    # The past forecast in the residual must target the sampled reading.
    np.testing.assert_array_equal(target[source[keep]], timeline[probe[keep]])
    assert np.all(issue[source[keep]] <= timeline[probe[keep]])
    hold = observed[probe]
    fused = np.where(keep, np.maximum(0, opened + hold - past), np.nan)
    return hold, fused, keep & np.isfinite(opened), probe


def fold_feedback(heat, gas, row):
    pred, truth = row["models"]["moe"], row["y"]
    issue, target = heat.t[:len(pred)], heat.t[row["lead"]:]
    horizon = row["lead_s"]
    full = heat.gas[gas]
    np.testing.assert_array_equal(target, issue+horizon)
    np.testing.assert_array_equal(full[row["lead"]:], truth)
    full_mask = np.ones(len(issue), dtype=bool)
    trim = trimmed(heat, row["lead"])
    continuous = full[:len(issue)]
    scenarios = {p: feedback(issue, target, heat.t, full, pred, horizon, p) for p in PERIODS}
    common = np.logical_and.reduce([x[2] for x in scenarios.values()])
    reports = {}
    for p, (hold, fused, active, probe) in scenarios.items():
        change = np.ones(len(full), dtype=bool)
        change[probe] = False
        altered = full + np.where(change, 100., 0.)
        replay = feedback(issue, target, heat.t, altered, pred, horizon, p)
        np.testing.assert_array_equal(replay[1], fused)
        # Also perturb any readings after the prefix. This must not change past outputs.
        prefix = len(issue)//2
        altered = full + np.where(heat.t > issue[prefix-1], 100., 0.)
        causal = feedback(issue, target, heat.t, altered, pred, horizon, p)
        np.testing.assert_array_equal(causal[1][:prefix], fused[:prefix])
        predicted = np.isfinite(pred)
        variants = {"hold_continuous": continuous, "hold_same_period": hold,
                    "open_loop": pred, "feedback": fused}
        scopes = {"matched_period_full": active, "matched_period_trimmed": active & trim,
                  "matched_all_periods_full": common, "matched_all_periods_trimmed": common & trim}
        reports[str(p)] = specs = {
            scope: {name: metrics(truth, values, mask) for name, values in variants.items()}
            for scope, mask in scopes.items()
        }
        for name, mask in (("full", full_mask), ("trimmed", trim)):
            use = predicted & mask
            specs[f"open_loop_support_{name}"] = {
                "hold_continuous": metrics(truth, continuous, use),
                "hold_same_period": metrics(truth, hold, use),
                "open_loop": metrics(truth, pred, use),
                "feedback_with_open_loop_fallback": metrics(truth, np.where(active, fused, pred), use),
            }
            specs[f"sampling_{name}"] = {"feedback_rows": int((active & use).sum()),
                                         "open_loop_rows": int(use.sum()),
                                         "distinct_probe_rows_used_for_feedback": int(len(np.unique(probe[active & use])))}
    return reports


def trimmed(heat, lead):
    return np.arange(lead, len(heat.t)) < CUTOFF.get(heat.key, len(heat.t))


def scopes_for(heat, row):
    full = np.ones(len(row["y"]), dtype=bool)
    matched = np.logical_and.reduce([np.isfinite(p) for p in row["models"].values()])
    matched[:59] = False
    trim = trimmed(heat, row["lead"])
    return {"full": full, "matched": matched, "full_trimmed": trim, "matched_trimmed": matched & trim}


def blend(fusion, spectral, phase, dual, expert, feat, prefer_fusion, k):
    n = len(spectral)
    rp, rs = fusion.reliability(feat, expert.stats, expert.lo, expert.hi, expert.span,
                                expert.clip_med, expert.clip_scale, k=k)
    return fusion.combine_predictions(spectral, phase, dual, rp[:n], rs[:n], prefer_fusion)


def restore_fold(fusion, eng, heat, gas, archived, dt):
    h = heat.key
    lead = int(round(archived["lead_s"]/dt))
    assert lead*dt == archived["lead_s"]
    train = tuple(k for k in eng.varying if k != h)
    assert set(train) == set(eng.heats)-{h} and len(train) == 9
    args = (eng, train, h, gas, lead)
    d = archived["details"]
    spectral, phase, dual = [fusion.raw_predict(*args, d[f"{role}_family"], d[f"eta_{role}"])
                             for role in ("spectral", "phase", "fusion")]
    expert = fusion.get_block_expert(eng, train, gas, lead, "pooled_fusion_ridge")
    args_for_blend = (fusion, spectral, phase, dual, expert, eng.eval_features[h], d["prefer_fusion"])
    pred, weights, fallback = blend(*args_for_blend, fusion.GATE_K)
    np.testing.assert_allclose(weights.mean(axis=0), [d["mean_gate_weights"][g] for g in "FSP"],
                               atol=1e-9, rtol=0)
    assert abs(d["fallback_fraction"]-fallback.mean()) < 1e-12
    models = {"moe": pred, "phase": phase, "fusion": dual}
    for mode, label in (("spectral_ridge", "spectral16"), ("pooled_enhanced_ridge", "spectral32")):
        eta, _ = fusion.tune_eta(eng, train, gas, lead, mode)
        models[label] = fusion.raw_predict(*args, mode, eta)
    return {"lead": lead, "lead_s": lead*dt, "train": train, "y": heat.gas[gas][lead:],
            "models": models, "blend_args": args_for_blend}


def fold_gate(fusion, heat, row):
    scopes = scopes_for(heat, row)
    gate = {}
    for k in SHARPNESS:
        pred, _, _ = blend(*row["blend_args"], k)
        np.testing.assert_array_equal(np.isfinite(pred), np.isfinite(row["models"]["moe"]))
        if k == fusion.GATE_K:
            np.testing.assert_allclose(pred, row["models"]["moe"], atol=1e-10, rtol=0)
        gate[str(k)] = {name: metrics(row["y"], pred, mask) for name, mask in scopes.items()}
    tails = {m: {name: metrics(row["y"], row["models"][m], mask) for name, mask in scopes.items()}
             for m in ("moe", "elapsed")}
    return gate, tails


def verify_fold(heat, row, archived):
    scopes = scopes_for(heat, row)
    assert row["lead_s"] == archived["lead_s"] and heat.key not in row["train"]
    assert scopes["matched"].sum() == archived["n_common"]
    gap = 0.
    for m, p in row["models"].items():
        for scope in ("full", "matched"):
            want = archived["metrics"][m][scope]
            got = metrics(row["y"], p, scopes[scope])
            assert got["rows"] == want["n_scored"]
            for k in ("mae", "rmse"):
                gap = max(gap, abs(got[k]-want[k]))
            np.testing.assert_allclose([got["mae"], got["rmse"]], [want["mae"], want["rmse"]],
                                       atol=1e-7, rtol=0, err_msg=f"{heat.key} / {m} / {scope}")
    return gap


def summarize_feedback(by_heat):
    out = {}
    first = next(iter(by_heat.values()))
    for p, case in first.items():
        out[p] = {}
        for scope, vals in case.items():
            if scope.startswith("sampling"):
                out[p][scope] = {key: sum(v[p][scope][key] for v in by_heat.values()) for key in vals}
                continue
            scores = {m: summaries({h: v[p][scope][m] for h, v in by_heat.items()}) for m in vals}
            continuous = scores["hold_continuous"]["by_heat"]
            opened = scores["open_loop"]["by_heat"]
            for m, s in scores.items():
                s["mae_wins_vs_continuous_hold"] = sum(x["mae"] < continuous[h]["mae"]
                                                       for h, x in s["by_heat"].items())
                s["mae_wins_vs_open_loop"] = sum(x["mae"] < opened[h]["mae"]
                                                 for h, x in s["by_heat"].items())
            out[p][scope] = scores
    return out


def collect(by_heat):
    first = next(iter(by_heat.values()))
    return {k: {scope: summaries({h: v[k][scope] for h, v in by_heat.items()}) for scope in bucket}
            for k, bucket in first.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "results" / "task3_smith_gate_eval.json",
        help="Aggregate JSON output (default: results/task3_smith_gate_eval.json).",
    )
    parser.add_argument(
        "--predictions", type=Path, default=PROJECT / "results" / "archive" / "task3_moe_predictions.npz",
        help="Private raw-derived frame cache; do not redistribute (default: results/archive/task3_moe_predictions.npz).",
    )
    args = parser.parse_args()

    from common import DT, SPECIES, fingerprint, load_heats, workbook_dir
    import fusion
    import solve_task1 as task1
    import solve_task3 as task3

    v3_dir = PROJECT / "results" / "archive" / "task3"
    benchmark_path = v3_dir / "step3_nested_benchmark.json"
    manifest_path = v3_dir / "preparation_manifest.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive_entry = "results/archive/task3/step3_nested_benchmark.json"
    archive_label = "packaged frozen benchmark reference"

    folder = workbook_dir()
    expected_hashes = manifest["input_sha256"]
    expected_names = set(expected_hashes)
    found = {p.name: p for p in folder.glob("*.xlsb") if p.is_file()} if folder.is_dir() else {}
    if set(found) != expected_names:
        missing = sorted(expected_names - set(found))
        extra = sorted(set(found) - expected_names)
        raise SystemExit(
            f"Expected exactly ten official .xlsb files in {folder}; "
            f"missing={missing}, unexpected={extra}. See data/README.md and set BOF_DATA_DIR."
        )
    source_sha = {name: fingerprint(path) for name, path in sorted(found.items())}
    mismatched = sorted(name for name in expected_names if source_sha[name] != expected_hashes[name])
    if mismatched:
        raise SystemExit(
            f"Official workbook SHA-256 mismatch for: {mismatched}. Verify the original "
            "competition attachments; see data/README.md."
        )

    assert benchmark["protocol"]["gate_k"] == fusion.GATE_K
    policy = manifest["clipping_policy"]
    heats = load_heats(folder)
    streams = {}
    for h, heat in heats.items():
        print(f"Current workbook verified; rebuilding inputs for {h}", flush=True)
        streams[h] = task1.make_stream(heat, clipping_policy=policy)
    f = fusion.attach_process(task3.feature_set(streams), heats)
    eng = task3.Predictor(heats, f, {gas: [] for gas in SPECIES}, {})
    scores_v3 = {gas: {} for gas in SPECIES}
    for gas, folds in scores_v3.items():
        for h, heat in heats.items():
            print(f"Restoring {gas} {h} at archived lead", flush=True)
            folds[h] = restore_fold(fusion, eng, heat, gas, benchmark[gas]["per_heat"][h], DT)
    stub = {m: {gas: {"heats": {h: dict(horizon_s=r["lead_s"], y_pred_m3_s=r["models"]["moe"],
                                        matched_mae_m3_s=0.) for h, r in folds.items()}}
                 for gas, folds in scores_v3.items()} for m in task3.ALL}
    elapsed = task3.elapsed_time_baseline(eng, stub)
    scores = {"input_archive": archive_label,
              "archive_entry": archive_entry,
              "archive_workbook_hashes_verified": len(source_sha),
              "restoration": "The packaged reference contains aggregate scores, not frame outputs. "
                             "This script locks archived fold leads and selected V3 experts/penalties, "
                             "then reconstructs predictions from the other nine heats. It does not "
                             "rerun the original lag-selection or complete historical model-selection process. "
                             "Rerunning lag selection locally changes the CO2 h03 lead (30.0 to 30.5 s); "
                             "the audit uses the archived 30.0 s.",
              "timebase": "nominal row time (0.5 s per row); periods are not measured device time",
              "period_seconds": [*PERIODS, "infinity (open_loop)"],
              "reporting_delay_s": 0, "probe_schedule_phase_s": 0,
              "gate_definition": "V3 reliability 1/(1+k*d); fold expert, penalty and lead unchanged",
              "truncation": "target-row scoring mask only; original V3 fitting protocol unchanged",
              "cutoff_last_kept_row_1based": CUTOFF,
              "aggregation": "equal heat weight for both MAE and mean of per-heat RMSE",
              "features": {"clipping_policy": policy},
              "feedback": {}, "gate": {}, "tail": {}, "max_archive_metric_difference": {}}
    prediction_arrays = {}
    for gas, folds in scores_v3.items():
        fb, gate, tail, gaps = {}, {}, {}, []
        assert set(folds) == set(heats) == set(benchmark[gas]["per_heat"])
        for h, heat in heats.items():
            r = folds[h]
            r["models"]["elapsed"] = elapsed[gas]["heats"][h]["y_pred_m3_s"]
            gaps.append(verify_fold(heat, r, benchmark[gas]["per_heat"][h]))
            fb[h] = fold_feedback(heat, gas, r)
            gate[h], tail[h] = fold_gate(fusion, heat, r)
            fields = {"issue": heat.t[:len(r["y"])], "target": heat.t[r["lead"]:], "y_target": r["y"],
                      "gauge_raw": heat.gas[gas], "raw_time": heat.t, **r["models"]}
            prediction_arrays.update({f"{gas}__{h}__{key}": a for key, a in fields.items()})
        scores["feedback"][gas] = summarize_feedback(fb)
        scores["gate"][gas] = collect(gate)
        scores["tail"][gas] = collect(tail)
        scores["max_archive_metric_difference"][gas] = max(gaps)
        print(gas, "maximum archived MAE/RMSE reproduction gap:", max(gaps), flush=True)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.predictions, **prediction_arrays)
    args.output.write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
