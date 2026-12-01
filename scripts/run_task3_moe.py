"""Task 3 V3 main benchmark runner: inner LOHO selection of phase/expert routing and outer 10-heat LOHO."""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import errors, init_seeds, load_heats
import solve_task1 as task1
import solve_task2 as task2
import solve_task3 as task3
import fusion

MODEL_NAMES = ("elapsed", "spectral16", "spectral32", "phase", "fusion", "moe")


def metric(y, pred, mask=None):
    """Return coverage, MAE, RMSE, and bias on eligible or matched rows."""
    if mask is None:
        mask = np.isfinite(pred)
    else:
        mask = mask & np.isfinite(pred)
    mae, rmse, bias = errors(pred[mask], y[mask])
    return dict(coverage=float(mask.mean()), mae=mae, rmse=rmse, bias=bias,
                n_scored=int(mask.sum()))


def sign_flip_p(delta):
    """Exact 10-heat two-sided sign-flip test treating each heat as an independent unit."""
    delta = np.asarray(delta, float)
    signs = 2 * np.array(list(itertools.product((0, 1), repeat=len(delta)))) - 1
    draws = signs @ delta / len(delta)
    return float(np.mean(np.abs(draws) >= abs(delta.mean()) - 1e-12))


def load_inputs():
    """Rebuild stage 1-2 features from official inputs; no serialized-object cache is loaded."""
    init_seeds()
    heats = load_heats()
    tracks = {
        h: task2.reconstruct(heat, c=6.0, ratio=2.5, floor=12.0,
                             method="smooth_monotone", export=False)[0]
        for h, heat in heats.items()
    }
    wins, _ = task2.lag_windows(tracks, L=60.0)
    streams = {h: task1.make_stream(v, clipping_policy="floor") for h, v in heats.items()}
    return dict(heats=heats, streams=streams, wins=wins, tracks=tracks, policy="floor")


def main():
    started = time.time()
    cache = load_inputs()
    result, eng = fusion.evaluate_moe(cache["heats"], cache["streams"],
                                      cache["wins"], cache["tracks"])

    # Causal elapsed-time spline baseline evaluated on identical forecast leads and matched rows.
    stub = {family: {s: {"heats": {}} for s in result} for family in task3.ALL}
    for species, heats in result.items():
        for h, row in heats.items():
            for family in task3.ALL:
                stub[family][species]["heats"][h] = dict(
                    horizon_s=row["lead_s"], y_pred_m3_s=row["models"]["moe"],
                    matched_mae_m3_s=0.0,
                )
    elapsed = task3.elapsed_time_baseline(eng, stub)
    for species, heats in result.items():
        for h in heats:
            result[species][h]["models"]["elapsed"] = elapsed[species]["heats"][h]["y_pred_m3_s"]

    summary = {}
    for species, heats in result.items():
        summary[species] = {"per_heat": {}, "aggregate": {}}
        deltas = {name: [] for name in MODEL_NAMES if name != "elapsed"}
        for h, row in heats.items():
            y, models = row["y"], row["models"]
            common = np.logical_and.reduce([np.isfinite(models[name]) for name in MODEL_NAMES])
            common[:59] = False
            heat_metrics = {}
            for name in MODEL_NAMES:
                full = metric(y, models[name])
                matched = metric(y, models[name], common)
                heat_metrics[name] = dict(full=full, matched=matched)
                if name != "elapsed":
                    deltas[name].append(matched["mae"] - heat_metrics["elapsed"]["matched"]["mae"])
            summary[species]["per_heat"][h] = dict(
                lead_s=row["lead_s"], details=row["details"], metrics=heat_metrics,
                n_common=int(common.sum()),
            )

        regular = [h for h in heats if h != "h05"]
        for name in MODEL_NAMES:
            rows = summary[species]["per_heat"]
            full_mae = [rows[h]["metrics"][name]["full"]["mae"] for h in heats]
            matched_mae = [rows[h]["metrics"][name]["matched"]["mae"] for h in heats]
            agg = dict(
                full_mae=float(np.mean(full_mae)),
                full_coverage=float(np.mean([rows[h]["metrics"][name]["full"]["coverage"] for h in heats])),
                matched_mae=float(np.mean(matched_mae)),
                regular_full_mae=float(np.mean([rows[h]["metrics"][name]["full"]["mae"] for h in regular])),
                regular_matched_mae=float(np.mean([rows[h]["metrics"][name]["matched"]["mae"] for h in regular])),
                h05_full_mae=rows["h05"]["metrics"][name]["full"]["mae"],
                h05_matched_mae=rows["h05"]["metrics"][name]["matched"]["mae"],
            )
            if name != "elapsed":
                delta = np.asarray(deltas[name])
                agg.update(
                    delta_vs_elapsed_matched=float(delta.mean()),
                    wins_vs_elapsed=int(np.sum(delta < 0)),
                    sign_flip_p_vs_elapsed=sign_flip_p(delta),
                )
            summary[species]["aggregate"][name] = agg

    summary["protocol"] = dict(
        outer_validation="nested leave-one-heat-out on h01-h10",
        inner_selection="spectral family, fusion family and ridge penalty selected inside outer training heats",
        gate_k=fusion.GATE_K,
        full_metric="all issue-clock rows; phase/MoE must provide fallback predictions",
        matched_metric="intersection of elapsed, 16-D, 32-D, phase, fusion and MoE; first 59 rows excluded",
        oxygen_inputs="raw current/past cumulative oxygen only; no offline TO2 reconstruction",
        elapsed_s=time.time() - started,
    )
    summary["acceptance"] = {
        s: dict(
            full_beats_elapsed=summary[s]["aggregate"]["moe"]["full_mae"] < summary[s]["aggregate"]["elapsed"]["full_mae"],
            matched_beats_elapsed=summary[s]["aggregate"]["moe"]["matched_mae"] < summary[s]["aggregate"]["elapsed"]["matched_mae"],
            full_coverage=summary[s]["aggregate"]["moe"]["full_coverage"],
        ) for s in result
    }
    out_dir = ROOT / "results" / "task3_moe"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "step3_nested_benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8"
    )
    for species in result:
        print(f"\n{species}", flush=True)
        for name in MODEL_NAMES:
            a = summary[species]["aggregate"][name]
            print(f"  {name:10s} full={a['full_mae']:.3f} matched={a['matched_mae']:.3f} "
                  f"coverage={a['full_coverage']:.2%}", flush=True)
    print(f"\nsaved in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
