#!/usr/bin/env python3
"""Generate the 12 required sensitivity/robustness analysis tables.

Reads the frozen baseline database and every completed sensitivity execution
(data/sensitivity/<variant_id>/seed_<NNNN>/...) and writes the 12 tables to
analysis/sensitivity/tables/.  The same code is exercised against the baseline
itself (treated as a reference variant) so that contrasts vs baseline are exact.
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from av_hv_sim.sensitivity import load_registry, execution_plan
from av_hv_sim.serialization import csv_data_row_count, read_csv_auto

OUT = ROOT / "analysis" / "sensitivity" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
ACTIONS = ["A1", "A2", "A3"]
CONDITIONS = ["CI", "OL", "FB", "BU"]


def read_csv(path):
    return read_csv_auto(path, low_memory=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validated_execution_dir(variant: dict, seed: int) -> Path:
    """Fail closed unless the registered execution metadata and payload are current."""
    directory = ROOT / "data" / "sensitivity" / variant["variant_id"] / f"seed_{seed:04d}"
    complete_path = directory / "complete.json"
    if not complete_path.is_file():
        raise RuntimeError(f"missing complete.json: {directory}")
    metadata = json.loads(complete_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "PASS":
        raise RuntimeError(f"execution is not PASS: {directory}")
    if metadata.get("variant_id") != variant["variant_id"] or int(metadata.get("execution_seed", -1)) != int(seed):
        raise RuntimeError(f"execution identity mismatch: {directory}")
    tables = metadata.get("tables", {})
    for key, filename in (
        ("scenarios", "scenarios.csv"),
        ("game_instances", "game_instances.csv.gz"),
        ("decisions", "decisions.csv.gz"),
        ("beliefs_bu", "beliefs_bu.csv.gz"),
    ):
        path = directory / filename
        entry = tables.get(key, {})
        if not path.is_file() or entry.get("filename") != filename:
            raise RuntimeError(f"missing or undeclared {key}: {directory}")
        if entry.get("file_sha256") != _sha256(path):
            raise RuntimeError(f"SHA-256 mismatch for {key}: {directory}")
    return directory


def load_execution(variant_id, seed, is_baseline=False):
    if is_baseline:
        base = ROOT / "data" / "baseline"
        games = read_csv(base / "game_instances.csv")
        dec = read_csv(base / "decisions.csv")
        bel = read_csv(base / "beliefs.csv")
        bel = bel[bel.run_id.astype(str).str.endswith("__BU")].copy()
        return games, dec, bel
    d = ROOT / "data" / "sensitivity" / variant_id / f"seed_{seed:04d}"
    games = read_csv(d / "game_instances.csv.gz")
    dec = read_csv(d / "decisions.csv.gz")
    bel = read_csv(d / "beliefs_bu.csv.gz")
    return games, dec, bel


def cont_summary(series):
    s = series.dropna().astype(float)
    if len(s) == 0:
        return dict(n=0, median=np.nan, q05=np.nan, q1=np.nan, q3=np.nan,
                    q95=np.nan, mean=np.nan)
    return dict(n=len(s), median=float(s.median()), q05=float(s.quantile(.05)),
                q1=float(s.quantile(.25)), q3=float(s.quantile(.75)),
                q95=float(s.quantile(.95)), mean=float(s.mean()))


def cond_rate(g, col):
    return float(g[col].mean()) if len(g) else np.nan


# ---------------------------------------------------------------------------
# Build an in-memory store of every execution (baseline + sensitivity)
# ---------------------------------------------------------------------------
def collect_executions():
    reg = load_registry(ROOT / "config" / "sensitivity" / "sensitivity_registry.json")
    store = {}  # (variant_id, seed) -> dict(games, dec, bel, is_baseline, meta)
    # baseline reference
    bg, bd, bb = load_execution("baseline", 0, is_baseline=True)
    store[("baseline", 0)] = dict(games=bg, dec=bd, bel=bb, is_baseline=True,
                                  vid="baseline", seed=0, scen=500)
    plan = list(execution_plan(reg))
    for v, seed in plan:
        validated_execution_dir(v, seed)
        g, dc, b = load_execution(v["variant_id"], seed)
        store[(v["variant_id"], seed)] = dict(games=g, dec=dc, bel=b, is_baseline=False,
                                              vid=v["variant_id"], seed=seed,
                                              scen=int(v["scenario_spec"]["count"]))
    if len(store) != len(plan) + 1:
        raise RuntimeError(f"validated execution catalog incomplete: {len(store)-1}/{len(plan)}")
    return reg, store


def main():
    t0 = time.perf_counter()
    reg, store = collect_executions()
    print(f"loaded {len(store)} executions", flush=True)
    base_key = ("baseline", 0)
    bgames = store[base_key]["games"]

    # ---- Table 3: outcome_summary_by_variant_condition -------------------
    rows3 = []
    for (vid, seed), ex in store.items():
        g = ex["games"]
        for cond, gc in g.groupby("information_condition", sort=False):
            rec = dict(variant_id=vid, execution_seed=seed, information_condition=cond,
                       run_count=len(gc))
            rec["completion_rate"] = cond_rate(gc, "merge_completed")
            rec["final_deferral_rate"] = cond_rate(gc, "final_deferral")
            rec["initiation_rate"] = cond_rate(gc, "merge_initiated")
            rec["margin_violation_rate"] = cond_rate(gc, "margin_violation")
            rec["critical_ttc_rate"] = cond_rate(gc, "critical_ttc")
            rec["conflict_rate"] = cond_rate(gc, "conflict")
            rec["exposure_rate"] = cond_rate(gc, "exposure_present")
            rec["closing_exposure_rate"] = cond_rate(gc, "closing_exposure")
            for a in ACTIONS:
                rec[f"final_action_{a}_rate"] = float((gc.final_av_action == a).mean())
            # temporary wait distribution
            rec["temporary_wait_zero_rate"] = float((gc.temporary_wait_count == 0).mean())
            rec["temporary_wait_ge1_rate"] = float((gc.temporary_wait_count >= 1).mean())
            # continuous summaries
            for m in ("min_margin_m", "min_ttc_s", "waiting_time_s",
                      "av_control_effort_m2_s3", "hv_control_effort_m2_s3",
                      "initiation_time_s", "completion_time_s"):
                cs = cont_summary(gc[m])
                rec[f"{m}_n"] = cs["n"]
                rec[f"{m}_median"] = cs["median"]
                rec[f"{m}_q05"] = cs["q05"]
                rec[f"{m}_q1"] = cs["q1"]
                rec[f"{m}_q3"] = cs["q3"]
                rec[f"{m}_q95"] = cs["q95"]
            rows3.append(rec)
    pd.DataFrame(rows3).to_csv(OUT / "outcome_summary_by_variant_condition.csv", index=False)

    # ---- Table 2: run_counts_by_variant_condition -----------------------
    rows2 = []
    for (vid, seed), ex in store.items():
        g, dc, b = ex["games"], ex["dec"], ex["bel"]
        for cond in CONDITIONS:
            gc = g[g.information_condition == cond]
            dd = dc[dc.information_condition == cond]
            nb_bel = int((b.information_condition == cond).sum()) if "information_condition" in b.columns else (len(b) if cond == "BU" else 0)
            rows2.append(dict(
                variant_id=vid, execution_seed=seed, information_condition=cond,
                scenarios=int(gc.scenario_id.nunique()),
                run_count=len(gc), decision_rows=len(dd), bu_belief_rows=int(len(b)) if cond == "BU" else 0,
                completed=int(gc.merge_completed.sum()), deferred=int(gc.final_deferral.sum()),
                initiated=int(gc.merge_initiated.sum()), exposure=int(gc.exposure_present.sum()),
                closing_exposure=int(gc.closing_exposure.sum())))
    pd.DataFrame(rows2).to_csv(OUT / "run_counts_by_variant_condition.csv", index=False)

    # ---- Table 4: primary_matched_contrasts_by_variant ------------------
    def paired_contrast(games, treat, ref, metric, binary=True):
        piv = games.pivot_table(index=["scenario_id", "av_profile", "true_latent_state_id"],
                                columns="information_condition", values=metric, aggfunc="first")
        if treat not in piv.columns or ref not in piv.columns:
            return None
        sub = piv[[treat, ref]].dropna()
        if len(sub) == 0:
            return None
        diff = (sub[treat] - sub[ref]).astype(float)
        if binary:
            return dict(pair_count=len(sub), mean_pp=float(diff.mean() * 100),
                        median_pp=float(diff.median() * 100))
        return dict(pair_count=len(sub), median=float(diff.median()),
                    q05=float(diff.quantile(.05)), q1=float(diff.quantile(.25)),
                    q3=float(diff.quantile(.75)), q95=float(diff.quantile(.95)))
    rows4 = []
    for (vid, seed), ex in store.items():
        g = ex["games"]
        for cid, treat, ref in (("BU_minus_FB", "BU", "FB"), ("FB_minus_OL", "FB", "OL"),
                                 ("CI_minus_BU", "CI", "BU")):
            for metric, binary in (("merge_completed", True), ("final_deferral", True),
                                    ("min_margin_m", False), ("min_ttc_s", False)):
                r = paired_contrast(g, treat, ref, metric, binary)
                if r is None:
                    continue
                rows4.append(dict(variant_id=vid, execution_seed=seed, contrast_id=cid,
                                  metric=metric, metric_type=("percentage_point" if binary else "continuous_difference"),
                                  pair_count=r["pair_count"],
                                  mean_difference=r.get("mean_pp"),
                                  median_difference=r.get("median_pp") if binary else r["median"],
                                  difference_median=r.get("median_pp") if binary else r["median"],
                                  difference_q05=r.get("q05"), difference_q1=r.get("q1"),
                                  difference_q3=r.get("q3"), difference_q95=r.get("q95"),
                                  valid_paired_n=r["pair_count"]))
    pd.DataFrame(rows4).to_csv(OUT / "primary_matched_contrasts_by_variant.csv", index=False)

    # ---- Table 5: policy_transitions_vs_baseline -----------------------
    def action_dist(g, cond):
        gc = g[g.information_condition == cond]
        return (gc.final_av_action.value_counts().reindex(ACTIONS).fillna(0) / len(gc)).to_dict()
    rows5 = []
    # baseline final action per condition per matched run key
    base_final = bgames.set_index(["scenario_id", "av_profile", "true_latent_state_id", "information_condition"]).final_av_action.to_dict()
    for (vid, seed), ex in store.items():
        if vid == "baseline":
            continue
        g = ex["games"]
        for cond in CONDITIONS:
            gc = g[g.information_condition == cond]
            # matched change fraction
            keys = [(s, a, t, cond) for s, a, t in zip(gc.scenario_id, gc.av_profile, gc.true_latent_state_id)]
            base_vals = [base_final.get(k) for k in keys]
            changed = sum(1 for bv, v in zip(base_vals, gc.final_av_action) if bv is not None and bv != v)
            n = sum(1 for bv in base_vals if bv is not None)
            rows5.append(dict(variant_id=vid, execution_seed=seed, information_condition=cond,
                              baseline_action_dist=str(action_dist(bgames, cond)),
                              variant_action_dist=str(action_dist(g, cond)),
                              matched_runs=int(n), changed_count=int(changed),
                              changed_fraction=float(changed / n) if n else np.nan))
    pd.DataFrame(rows5).to_csv(OUT / "policy_transitions_vs_baseline.csv", index=False)

    # ---- Table 6: belief_diagnostics_by_variant ------------------------
    rows6 = []
    for (vid, seed), ex in store.items():
        g, b = ex["games"], ex["bel"]
        if b is None or len(b) == 0:
            continue
        bu = g[g.information_condition == "BU"]
        bgm = bu[["run_id", "true_hv_profile", "true_delay_nominal_s",
                  "terminal_entropy_nats", "update_opportunities",
                  "terminal_true_state_probability"]].copy()
        maxe = b.groupby("run_id").decision_epoch.transform("max")
        term = b[b.decision_epoch == maxe]
        initial = b[b.decision_epoch == 0].copy()
        ts = term[term.true_state == 1].set_index("run_id")
        run = bgm.set_index("run_id")
        run["terminal_true_state_posterior"] = ts["posterior_probability"]
        init_ts = initial[initial.true_state == 1].set_index("run_id").posterior_probability
        run["initial_true_state_posterior"] = init_ts
        run["true_state_probability_gain"] = run["terminal_true_state_posterior"] - run["initial_true_state_posterior"]
        tprof = term.merge(bgm[["run_id", "true_hv_profile", "true_delay_nominal_s"]],
                           on="run_id", how="left")
        tprof["is_true_profile"] = tprof["hv_profile"] == tprof["true_hv_profile"]
        tprof["is_true_delay"] = np.isclose(tprof["delay_nominal_s"].astype(float),
                                            tprof["true_delay_nominal_s"].astype(float), atol=1e-9)
        run["terminal_true_profile_posterior"] = tprof[tprof.is_true_profile].groupby("run_id").posterior_probability.sum()
        run["terminal_true_delay_posterior"] = tprof[tprof.is_true_delay].groupby("run_id").posterior_probability.sum()
        modal = term.loc[term.groupby("run_id").posterior_probability.idxmax()].set_index("run_id")
        run["modal_true_state_accuracy"] = (modal.true_state == 1).astype(float)
        probability_column = "prior_probability" if "prior_probability" in initial.columns else "posterior_probability"
        initial["entropy_term"] = np.where(
            initial[probability_column].astype(float) > 0,
            -initial[probability_column].astype(float) * np.log(initial[probability_column].astype(float)),
            0.0,
        )
        run["prior_entropy_nats"] = initial.groupby("run_id").entropy_term.sum()
        run["entropy_reduction_nats"] = run["prior_entropy_nats"] - run["terminal_entropy_nats"]
        bud = ex["dec"][ex["dec"].information_condition == "BU"]
        eligible = bud[bud.prediction_error.notna()].copy()
        run["epoch_prediction_error_rate"] = eligible.groupby("run_id").prediction_error.mean()
        run["any_run_prediction_error"] = eligible.groupby("run_id").prediction_error.any().astype(float)
        for label, sub in (("all_BU", run), ("update_opportunity", run[run.update_opportunities > 0])):
            rows6.append(dict(variant_id=vid, execution_seed=seed, reporting_set=label, run_count=len(sub),
                              prior_entropy_nats=float(sub.prior_entropy_nats.median()),
                              terminal_true_state_posterior_median=float(sub.terminal_true_state_posterior.median()),
                              true_state_probability_gain_median=float(sub.true_state_probability_gain.median()),
                              terminal_true_profile_posterior_median=float(sub.terminal_true_profile_posterior.median()),
                              terminal_true_delay_posterior_median=float(sub.terminal_true_delay_posterior.median()),
                              terminal_entropy_median=float(sub.terminal_entropy_nats.median()),
                              entropy_reduction_median=float(sub.entropy_reduction_nats.median()),
                              modal_true_state_accuracy=float(sub.modal_true_state_accuracy.mean()),
                              epoch_prediction_error_rate=float(eligible[eligible.run_id.isin(sub.index)].prediction_error.mean()) if len(eligible) else np.nan,
                              any_run_prediction_error_rate=float(sub.any_run_prediction_error.mean()),
                              numbers_at_risk=int(sub.update_opportunities.sum())))
    pd.DataFrame(rows6).to_csv(OUT / "belief_diagnostics_by_variant.csv", index=False)

    # ---- Table 7: mitigation_harm_by_variant (BU vs matched FB) ---------
    rows7 = []
    base_fb = bgames[bgames.information_condition == "FB"].set_index(
        ["scenario_id", "av_profile", "true_latent_state_id"])
    for (vid, seed), ex in store.items():
        if vid == "baseline":
            continue
        g = ex["games"]
        bu = g[g.information_condition == "BU"].set_index(["scenario_id", "av_profile", "true_latent_state_id"])
        fb = g[g.information_condition == "FB"].set_index(["scenario_id", "av_profile", "true_latent_state_id"])
        # also baseline FB reference for the canonical BU-vs-FB comparison
        for ref_name, ref in (("matched_FB", fb), ("baseline_FB", base_fb)):
            for ev in ("margin_violation", "critical_ttc", "conflict"):
                if ev not in bu.columns:
                    continue
                bv = bu[ev]
                rv = ref[ev].reindex(bu.index)
                both = pd.concat([bv, rv], axis=1, keys=["bu", "ref"]).dropna()
                mitigation = int(((both.ref == 1) & (both.bu == 0)).sum())
                harm = int(((both.ref == 0) & (both.bu == 1)).sum())
                bu_rate = float(bv.mean()); ref_rate = float(rv.mean())
                net = (bu_rate - ref_rate) * 100
                ref_completion = float(ref["merge_completed"].reindex(bu.index).mean())
                completion_gain = (float(bu["merge_completed"].mean()) - ref_completion) * 100
                completion_loss = -completion_gain
                rows7.append(dict(variant_id=vid, execution_seed=seed, reference=ref_name, event=ev,
                                  bu_rate=float(bu_rate), ref_rate=float(ref_rate),
                                  mitigation_count=mitigation, harm_count=harm,
                                  net_change_pp=float(net),
                                  completion_gain_pp=float(completion_gain),
                                  completion_loss_pp=float(completion_loss)))
    pd.DataFrame(rows7).to_csv(OUT / "mitigation_harm_by_variant.csv", index=False)

    # ---- Table 8: stochastic_seed_stability ----------------------------
    rows8 = []
    noise_variants = [v["variant_id"] for v in reg["variants"]
                      if v["group"] in ("observation", "joint_robustness") or v["variant_id"].startswith(("observation_noise", "joint_noise"))]
    # map variant -> noise level
    lvl = {}
    for v in reg["variants"]:
        if v["variant_id"] in noise_variants:
            lvl[v["variant_id"]] = v.get("observation_noise_std_mps2", 0.0)
    for vid in noise_variants:
        seeds = [s for (vv, s) in store if vv == vid]
        if not seeds:
            continue
        # gather per-seed outcome metrics
        recs = []
        for s in seeds:
            g = store[(vid, s)]["games"]
            bu = g[g.information_condition == "BU"]
            dec = store[(vid, s)]["dec"]
            bud = dec[dec.information_condition == "BU"]
            eligible = bud[bud.prediction_error.notna()] if "prediction_error" in bud.columns else bud.iloc[0:0]
            any_err = eligible.groupby("run_id").prediction_error.any().mean() if len(eligible) else np.nan
            action_a1 = float((bu.final_av_action == "A1").mean())
            beliefs = store[(vid, s)]["bel"]
            if len(beliefs):
                maxe = beliefs.groupby("run_id").decision_epoch.transform("max")
                terminal_true = beliefs[(beliefs.decision_epoch == maxe) & (beliefs.true_state == 1)].set_index("run_id").posterior_probability
                initial_true = beliefs[(beliefs.decision_epoch == 0) & (beliefs.true_state == 1)].set_index("run_id").posterior_probability
                learning_gain = float((terminal_true - initial_true).mean())
            else:
                learning_gain = np.nan
            recs.append(dict(seed=s, completion=float(bu.merge_completed.mean()),
                             deferral=float(bu.final_deferral.mean()), prediction_error=float(any_err),
                             learning_joint_gain=learning_gain, policy_a1_rate=action_a1))
        df = pd.DataFrame(recs)
        baseline_bu = bgames[bgames.information_condition == "BU"]
        baseline_dec = store[base_key]["dec"]
        baseline_dec = baseline_dec[(baseline_dec.information_condition == "BU") & baseline_dec.prediction_error.notna()]
        baseline_bel = store[base_key]["bel"]
        baseline_maxe = baseline_bel.groupby("run_id").decision_epoch.transform("max")
        baseline_terminal = baseline_bel[(baseline_bel.decision_epoch == baseline_maxe) & (baseline_bel.true_state == 1)].set_index("run_id").posterior_probability
        baseline_initial = baseline_bel[(baseline_bel.decision_epoch == 0) & (baseline_bel.true_state == 1)].set_index("run_id").posterior_probability
        references = {
            "completion": float(baseline_bu.merge_completed.mean()),
            "deferral": float(baseline_bu.final_deferral.mean()),
            "prediction_error": float(baseline_dec.groupby("run_id").prediction_error.any().mean()),
            "learning_joint_gain": float((baseline_terminal - baseline_initial).mean()),
            "policy_a1_rate": float((baseline_bu.final_av_action == "A1").mean()),
        }
        for m, reference in references.items():
            vals = df[m].dropna()
            effects = vals - reference
            tolerance = 1e-12
            signs = np.where(effects > tolerance, 1, np.where(effects < -tolerance, -1, 0))
            median_effect = float(effects.median()) if len(effects) else np.nan
            expected_direction = (
                1 if median_effect > tolerance else
                -1 if median_effect < -tolerance else 0
            )
            n_positive = int((signs == 1).sum())
            n_zero = int((signs == 0).sum())
            n_negative = int((signs == -1).sum())
            n_consistent = int((signs == expected_direction).sum()) if len(signs) else 0
            sign_consistency = float(n_consistent / len(signs)) if len(signs) else np.nan
            rows8.append(dict(variant_id=vid, noise_level_std=lvl[vid], metric=m,
                              n_seeds=len(vals), reference_value=reference,
                              median=float(vals.median()) if len(vals) else np.nan,
                              q1=float(vals.quantile(.25)) if len(vals) else np.nan,
                              q3=float(vals.quantile(.75)) if len(vals) else np.nan,
                              min=float(vals.min()) if len(vals) else np.nan,
                              max=float(vals.max()) if len(vals) else np.nan,
                              median_effect_vs_reference=median_effect,
                              expected_direction=expected_direction,
                              zero_tolerance=tolerance,
                              n_positive=n_positive, n_zero=n_zero,
                              n_negative=n_negative, n_consistent=n_consistent,
                              n_evaluable=len(signs),
                              sign_consistency=sign_consistency,
                              range=float(vals.max() - vals.min()) if len(vals) else np.nan))
    pd.DataFrame(rows8).to_csv(OUT / "stochastic_seed_stability.csv", index=False)

    # ---- Table 9: waiting_interaction_results ---------------------------
    rows9 = []
    joint = [v for v in reg["variants"] if v["variant_id"].startswith("joint_wait")]
    snoexp_map = {}
    thr_map = {}
    for v in joint:
        ov = dict(v["config_overrides"])
        sno = ov.get("utility", {}).get("outside_exposure_safety_score", np.nan)
        th = ov.get("belief", {}).get("safe_probability_threshold", np.nan)
        snoexp_map[v["variant_id"]] = sno
        thr_map[v["variant_id"]] = th
    for vid in snoexp_map:
        for (vv, s), ex in store.items():
            if vv != vid:
                continue
            g = ex["games"]
            for cond in CONDITIONS:
                gc = g[g.information_condition == cond]
                for avp in gc.av_profile.unique():
                    sub = gc[gc.av_profile == avp]
                    rows9.append(dict(variant_id=vid, snoexp=snoexp_map[vid], threshold=thr_map[vid],
                                      information_condition=cond, av_profile=avp,
                                      completion_rate=cond_rate(sub, "merge_completed"),
                                      deferral_rate=cond_rate(sub, "final_deferral"),
                                      a1_rate=float((sub.final_av_action == "A1").mean()),
                                      a2_rate=float((sub.final_av_action == "A2").mean()),
                                      a3_rate=float((sub.final_av_action == "A3").mean()),
                                      run_count=len(sub)))
    pd.DataFrame(rows9).to_csv(OUT / "waiting_interaction_results.csv", index=False)

    print(f"core tables done at {time.perf_counter()-t0:.1f}s; remaining convergence/range tables", flush=True)

    # ---- Table 10: numerical_and_bank_convergence ----------------------
    def rate_of(vid, cond, metric):
        for (vv, s), ex in store.items():
            if vv == vid:
                g = ex["games"]
                if cond:
                    g = g[g.information_condition == cond]
                return float(g[metric].mean())
        return np.nan
    rows10 = []
    pairs = [
        ("integration step", "baseline", "num_dt_005", "merge_completed"),
        ("scenario bank 250 vs 500", "baseline", "bank_250_coverage", "merge_completed"),
        ("scenario bank 1000 vs 500", "baseline", "bank_1000_augmented", "merge_completed"),
        ("scenario range narrow vs baseline", "baseline", "scenario_narrow", "merge_completed"),
        ("scenario range challenging vs baseline", "baseline", "scenario_challenging", "merge_completed"),
    ]
    for name, a, b, m in pairs:
        ra, rb = rate_of(a, "BU", m), rate_of(b, "BU", m)
        rows10.append(dict(comparison=name, baseline_variant=a, variant=b, metric=m,
                           baseline_rate=ra, variant_rate=rb, abs_difference=rb - ra,
                           rel_difference=((rb - ra) / ra) if ra else np.nan))
    pd.DataFrame(rows10).to_csv(OUT / "numerical_and_bank_convergence.csv", index=False)

    # ---- Table 11: scenario_range_results ------------------------------
    rows11 = []
    base_g = bgames.set_index("scenario_id")
    for vid in ("scenario_narrow", "scenario_challenging"):
        for (vv, s), ex in store.items():
            if vv != vid:
                continue
            g = ex["games"].set_index("scenario_id")
            common = base_g.index.intersection(g.index)
            for sid in common:
                # multiple games per scenario_id (AV profiles x HV delay states x conditions);
                # force DataFrame indexing and aggregate per-scenario means
                b = base_g.loc[[sid]]; v = g.loc[[sid]]
                rows11.append(dict(variant_id=vid, execution_seed=s, scenario_id=str(sid),
                                   baseline_completion=float(b["merge_completed"].mean()),
                                   variant_completion=float(v["merge_completed"].mean()),
                                   baseline_deferral=float(b["final_deferral"].mean()),
                                   variant_deferral=float(v["final_deferral"].mean()),
                                   baseline_min_margin=float(b["min_margin_m"].mean()),
                                   variant_min_margin=float(v["min_margin_m"].mean())))
    pd.DataFrame(rows11).to_csv(OUT / "scenario_range_results.csv", index=False)

    # ---- Table 1: sensitivity_registry_status --------------------------
    rows1 = []
    for v in reg["variants"]:
        vid = v["variant_id"]
        seeds = v["execution_seeds"]
        completed = sum(1 for s in seeds if (ROOT / "data" / "sensitivity" / vid / f"seed_{s:04d}" / "execution_complete.flag").exists())
        # actual rows from first completed execution
        actual = np.nan
        for s in seeds:
            d = ROOT / "data" / "sensitivity" / vid / f"seed_{s:04d}"
            table_path = next((d / name for name in ("game_instances.csv.gz", "game_instances.csv.xz", "game_instances.csv") if (d / name).exists()), None)
            if table_path is not None:
                actual = csv_data_row_count(table_path)
                break
        scen = int(v["scenario_spec"]["count"])
        expected_rows = scen * 3 * 9 * 4
        rows1.append(dict(variant_id=vid, semantic_label=v.get("semantic_label", vid),
                          group=v["group"], parameters_changed=json.dumps(v.get("config_overrides", {}), sort_keys=True),
                          seed_count=len(seeds), expected_executions=len(seeds),
                          completed_executions=completed, expected_rows=expected_rows,
                          actual_rows=(int(actual) if not pd.isna(actual) else np.nan),
                          validation_status=("complete" if completed == len(seeds) else "partial"),
                          output_path=f"data/sensitivity/{vid}/"))
    pd.DataFrame(rows1).to_csv(OUT / "sensitivity_registry_status.csv", index=False)

    print(f"ALL 11 base tables written in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
