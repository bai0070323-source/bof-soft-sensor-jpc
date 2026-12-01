"""Read-only Table 7 replay and matched, oxygen-only benchmark for the JPC draft."""

import argparse
import csv
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT
RESULTS = PROJECT / "results" / "archive"
OUT = PROJECT / "results"
sys.path[:0] = [str(PROJECT / d) for d in ("scripts", "src")]

from run_task3_moe import MODEL_NAMES, fusion, init_seeds, load_heats, sign_flip_p, task1, task2, task3
from common import DT, SPECIES, fingerprint

WARMUP = 59
CONFIGS = (
    ("ridge", 0.001), ("ridge", 0.01), ("ridge", 0.1),
    ("boost", 7), ("boost", 15),
)


def process_features(t, oxygen, dynamic):
    t, oxygen = np.asarray(t), np.asarray(oxygen)
    idx = np.arange(len(t))

    def rate(near_s, far_s):
        near = np.maximum(0, idx - round(near_s / DT))
        far = np.maximum(0, idx - round(far_s / DT))
        return (oxygen[near] - oxygen[far]) / np.maximum(DT, t[near] - t[far])

    columns = [t, oxygen, rate(0, 10), rate(0, 30)]
    if dynamic:
        cutoffs = (0, 2, 5, 10, 20, 30, 60)
        columns.extend(rate(a, b) for a, b in zip(cutoffs, cutoffs[1:]))
    return np.column_stack(columns)


def check_process_causality(heats, matrices):
    for dynamic, features in matrices.items():
        for h, a in heats.items():
            for stop in (1, 22, 60, 121, len(a.t) // 2):
                np.testing.assert_array_equal(
                    features[h][:stop], process_features(a.t[:stop], a.o[:stop], dynamic)
                )


def matched_mask(models):
    mask = np.logical_and.reduce([np.isfinite(p) for p in models.values()])
    mask[:WARMUP] = False
    return mask


def errors(y, pred, mask):
    if not mask.any() or not np.isfinite(pred[mask]).all():
        raise ValueError("Missing common-support predictions")
    e = pred[mask] - y[mask]
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                coverage=float(mask.mean()), n=int(mask.sum()))


def fit_predict(x, heats, train, h, sp, lead, config):
    y = [heats[k].gas[sp][lead:] for k in train]
    n = sum(map(len, y))
    train_x = np.concatenate([x[k][:-lead] for k in train])
    train_y = np.concatenate(y)
    weights = np.concatenate([np.full(len(v), n / (len(train) * len(v))) for v in y])
    test_x = x[h][:-lead]
    family, value = config
    if family == "ridge":
        scaler = StandardScaler().fit(train_x, sample_weight=weights)
        model = Ridge(alpha=value * n).fit(
            scaler.transform(train_x), train_y, sample_weight=weights
        )
        pred = model.predict(scaler.transform(test_x))
    else:
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=value, min_samples_leaf=40, max_iter=120,
            learning_rate=0.06, l2_regularization=1, early_stopping=False,
            random_state=2026,
        ).fit(train_x, train_y, sample_weight=weights)
        pred = model.predict(test_x)
    return np.maximum(0.0, pred)


def select_and_predict(x, eng, train, h, sp, lead):
    scores = []
    for config in CONFIGS:
        inner = []
        for v in train:
            sub = tuple(k for k in train if k != v)
            pred = fit_predict(x, eng.heats, sub, v, sp, lead, config)
            mask = eng.eval_features[v]["enh_ok"][:-lead].copy()
            mask[:WARMUP] = False
            inner.append(errors(eng.heats[v].gas[sp][lead:], pred, mask)["mae"])
        scores.append(float(np.mean(inner)))
    best = min(range(len(scores)), key=scores.__getitem__)
    return fit_predict(x, eng.heats, train, h, sp, lead, CONFIGS[best]), {
        "selected": CONFIGS[best],
        "inner_mae": [[*cfg, score] for cfg, score in zip(CONFIGS, scores)],
    }


def archive_checks(archive, published, ensemble, kinetic_rows):
    """Recover every printed row; ensemble and kinetic use saved fold metrics."""
    table = []
    for sp in SPECIES:
        for name in ("elapsed", "spectral32" if sp == "CO" else "spectral16",
                     "ensemble", "phase", "moe", "kinetic"):
            rows = []
            for h, record in published[sp]["per_heat"].items():
                prefix = f"{sp}__{h}__"
                y = archive[prefix + "y_target"]
                models = {m: archive[prefix + m] for m in MODEL_NAMES}
                mask = matched_mask(models)
                if mask.sum() != record["n_common"]:
                    raise ValueError(f"Archived support changed: {sp} {h}")
                if name == "ensemble":
                    fold = ensemble[sp]["per_heat"][h]
                    if fold["matched"]["n_scored"] != mask.sum():
                        raise ValueError(f"Ensemble support changed: {sp} {h}")
                    full, matched, coverage = (
                        fold["full"]["mae"], fold["matched"]["mae"], fold["full"]["coverage"]
                    )
                elif name == "kinetic":
                    full_row = kinetic_rows[sp, h, "full"]
                    matched_row = kinetic_rows[sp, h, "matched"]
                    if int(matched_row["n"]) != mask.sum() or int(full_row["n"]) != len(y):
                        raise ValueError(f"Kinetic support changed: {sp} {h}")
                    np.testing.assert_allclose(float(matched_row["v3_mae"]),
                                               errors(y, models["moe"], mask)["mae"], atol=1e-9)
                    full, matched, coverage = float(full_row["mae"]), float(matched_row["mae"]), 1.0
                else:
                    f = errors(y, models[name], np.isfinite(models[name]))
                    m = errors(y, models[name], mask)
                    full, matched, coverage = f["mae"], m["mae"], f["coverage"]
                    np.testing.assert_allclose(
                        [full, matched], [record["metrics"][name][d]["mae"] for d in ("full", "matched")],
                        rtol=0, atol=1e-9,
                    )
                delta = matched - errors(y, models["elapsed"], mask)["mae"]
                rows.append((h, full, matched, coverage, delta))
            delta = np.array([x[4] for x in rows])
            table.append(dict(species=sp, model=name, full_mae=np.mean([x[1] for x in rows]),
                              matched_mae=np.mean([x[2] for x in rows]),
                              regular_matched_mae=np.mean([x[2] for x in rows if x[0] != "h05"]),
                              h05_matched_mae=next(x[2] for x in rows if x[0] == "h05"),
                              coverage=np.mean([x[3] for x in rows]),
                              wins_vs_elapsed=None if name == "elapsed" else int((delta < -1e-6).sum()),
                              p_vs_elapsed=None if name == "elapsed" else sign_flip_p(delta)))
    return table


def compare_table_text(table):
    lines = (RESULTS / "TABLE_t3_v3_benchmark.tex").read_text(encoding="utf-8").splitlines()
    printed = [line.replace("\\textbf{", "").replace("}", "").split(" & ")
               for line in lines if line.startswith(("CO & ", "CO$_2$ & "))]
    cols = ("full_mae", "matched_mae", "regular_matched_mae", "h05_matched_mae")
    if len(printed) != len(table):
        raise ValueError("Unexpected number of rows in Table 7")
    for fields, row in zip(printed, table):
        expected = [*(f"{row[k]:.3f}" for k in cols), f"{row['coverage']:.2%}"]
        actual = [*fields[2:6], fields[6].replace("\\", "")]
        if actual != expected:
            raise ValueError(f"Printed Table 7 mismatch for {row['species']} {row['model']}: {actual} != {expected}")
        if row["wins_vs_elapsed"] is not None:
            p = fields[8].split()[0]
            if fields[7] != f"{row['wins_vs_elapsed']}/10" or p != f"{row['p_vs_elapsed']:.{len(p.split('.')[1])}f}":
                raise ValueError(f"Printed Table 7 test mismatch for {row['species']} {row['model']}")


def refit_core(eng, result):
    stub = {family: {sp: {"heats": {}} for sp in SPECIES} for family in task3.ALL}
    for family in stub.values():
        for sp, heats in result.items():
            for h, row in heats.items():
                family[sp]["heats"][h] = dict(horizon_s=row["lead_s"],
                    y_pred_m3_s=row["models"]["moe"], matched_mae_m3_s=0.0)
    elapsed = task3.elapsed_time_baseline(eng, stub)
    for sp, heats in result.items():
        for h, row in heats.items():
            row["models"]["elapsed"] = elapsed[sp]["heats"][h]["y_pred_m3_s"]


def raw_benchmark(archive, published):
    from os import chdir

    init_seeds()
    chdir(PROJECT)
    heats = load_heats()
    manifest = json.loads((RESULTS / "task3" / "preparation_manifest.json").read_text(encoding="utf-8"))
    for a in heats.values():
        if fingerprint(a.path) != manifest["input_sha256"][a.path.name]:
            raise ValueError(f"Raw input changed: {a.path}")
    print("Raw files verified. Rebuilding calibration tracks and causal spectra.", flush=True)
    tracks = {h: task2.reconstruct(a, c=6.0, ratio=2.5, floor=12.0,
                                  method="smooth_monotone", export=False)[0] for h, a in heats.items()}
    wins, _ = task2.lag_windows(tracks, L=60.0)
    streams = {h: task1.make_stream(a, clipping_policy="floor") for h, a in heats.items()}
    features = fusion.attach_process(task3.feature_set(streams), heats)
    eng = task3.Predictor(heats, features, wins, tracks)
    result, lead_differences = {s: {} for s in SPECIES}, []
    for sp in SPECIES:
        for h in eng.varying:
            train = tuple(k for k in eng.varying if k != h)
            lead_s = published[sp]["per_heat"][h]["lead_s"]
            lead = round(lead_s / DT)
            recalibrated, status = eng.lead(train, sp, None)
            if recalibrated != lead:
                difference = dict(species=sp, heat=h, archived_s=lead_s,
                                  recalibrated_s=recalibrated * DT, status=status)
                lead_differences.append(difference)
                print(f"Calibration drift: {difference}", flush=True)
            moe, details = fusion.predict_moe(eng, train, h, sp, lead)
            models = dict(moe=moe, phase=details["phase"], fusion=details["fusion"])
            for name, family in (("spectral16", "spectral_ridge"),
                                 ("spectral32", "pooled_enhanced_ridge")):
                eta, _ = fusion.tune_eta(eng, train, sp, lead, family)
                models[name] = fusion.raw_predict(eng, train, h, sp, lead, family, eta)
            result[sp][h] = dict(lead=lead, lead_s=lead_s, y=heats[h].gas[sp][lead:], models=models)
    refit_core(eng, result)
    differences = []
    for sp, fold_results in result.items():
        for h, row in fold_results.items():
            prefix = f"{sp}__{h}__"
            lead = row["lead"]
            np.testing.assert_array_equal(row["y"], archive[prefix + "y_target"])
            np.testing.assert_array_equal(heats[h].t[:-lead], archive[prefix + "issue"])
            np.testing.assert_array_equal(heats[h].t[lead:], archive[prefix + "target"])
            for name, refit in row["models"].items():
                reference = archive[prefix + name]
                np.testing.assert_array_equal(np.isfinite(refit), np.isfinite(reference))
                finite = np.isfinite(reference)
                differences.append(dict(species=sp, heat=h, model=name,
                                        max_abs=float(np.max(np.abs(refit[finite] - reference[finite])))))
    core_report = dict(max_abs=max(d["max_abs"] for d in differences), differences=differences,
                       recalibrated_lead_differences=lead_differences)
    (OUT / "core_refit.json").write_text(json.dumps(core_report, indent=2) + "\n", encoding="utf-8")
    print(f"Core refit at archived leads: max absolute difference={core_report['max_abs']:.3g}. "
          "Fitting process baselines.", flush=True)

    matrices = {dynamic: {h: process_features(a.t, a.o, dynamic) for h, a in heats.items()}
                for dynamic in (False, True)}
    check_process_causality(heats, matrices)
    rows, selections, predictions = [], [], {}
    for sp, fold_results in result.items():
        for h, row in fold_results.items():
            prefix = f"{sp}__{h}__"
            train = tuple(k for k in heats if k != h)
            lead, y = row["lead"], row["y"]
            stored = {m: archive[prefix + m] for m in MODEL_NAMES}
            mask = matched_mask(stored)
            models = {name: stored[name] for name in ("elapsed", "phase", "moe")}
            for dynamic, x in matrices.items():
                name = "dynamic_process" if dynamic else "short_window_process"
                pred, detail = select_and_predict(x, eng, train, h, sp, lead)
                predictions[prefix + name] = models[name] = pred
                selections.append(dict(species=sp, heat=h, model=name, **detail))
            predictions[prefix + "matched"] = mask
            for name, pred in models.items():
                rows.append(dict(species=sp, heat=h, model=name, lead_s=row["lead_s"],
                                 matched=errors(y, pred, mask),
                                 full=errors(y, pred, np.isfinite(pred))))
            print(f"{sp} {h}: lead={row['lead_s']:g}s, "
                  f"dynamic matched MAE={rows[-1]['matched']['mae']:.3f}", flush=True)
    np.savez_compressed(OUT / "process_predictions.npz", **predictions)
    flat = [dict(species=r["species"], heat=r["heat"], model=r["model"], lead_s=r["lead_s"],
                 **{f"{domain}_{k}": v for domain in ("matched", "full") for k, v in r[domain].items()})
            for r in rows]
    with (OUT / "per_heat.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=flat[0])
        writer.writeheader()
        writer.writerows(flat)
    aggregates = {}
    for sp in SPECIES:
        aggregates[sp] = {}
        for cohort, keep in (("all", lambda h: True), ("regular", lambda h: h != "h05"),
                             ("h05", lambda h: h == "h05")):
            grouped = {name: [r for r in rows if r["model"] == name and r["species"] == sp and keep(r["heat"])]
                       for name in dict.fromkeys(r["model"] for r in rows)}
            grouped = {name: {r["heat"]: r for r in rr} for name, rr in grouped.items()}
            stats = {name: {dm + "_mae": float(np.mean([r[dm]["mae"] for r in rr.values()]))
                            for dm in ("matched", "full")} for name, rr in grouped.items()}
            for name in ("short_window_process", "dynamic_process"):
                d = np.array([r["matched"]["mae"] - grouped[name][h]["matched"]["mae"]
                              for h, r in grouped["moe"].items()])
                stats[name].update(moe_minus_process=float(d.mean()), moe_wins=int((d < -1e-6).sum()),
                                   p_exploratory=sign_flip_p(d) if len(d) > 1 else None)
            aggregates[sp][cohort] = stats
    return dict(core_refit=core_report,
                software={p: importlib.metadata.version(p) for p in
                          ("numpy", "scipy", "numba", "python-calamine", "scikit-learn")},
                aggregates=aggregates, selections=selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-only", action="store_true", help="check printed Table 7 without refitting")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    published = json.loads((RESULTS / "task3" / "step3_nested_benchmark.json").read_text(encoding="utf-8"))
    ensemble = json.loads((RESULTS / "task3" / "per_heat_ensemble_benchmark.json").read_text(encoding="utf-8"))
    with (RESULTS / "task3_kinetic_nested" / "per_heat.csv").open(encoding="utf-8", newline="") as f:
        kinetic = {(r["species"], r["heat"], r["domain"]): r for r in csv.DictReader(f) if r["selected"] == "True"}
    with np.load(RESULTS / "task3_moe_predictions.npz", allow_pickle=False) as archive:
        table = archive_checks(archive, published, ensemble["species"], kinetic)
        compare_table_text(table)
        (OUT / "table7_replay.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("Archived fold outputs reproduce all 12 printed Table 7 rows.", flush=True)
        if not args.archive_only:
            with threadpool_limits(limits=1):
                report = raw_benchmark(archive, published)
            (OUT / "baseline_report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            print(f"Core refit max absolute prediction difference: {report['core_refit']['max_abs']:.3g}", flush=True)


if __name__ == "__main__":
    main()
