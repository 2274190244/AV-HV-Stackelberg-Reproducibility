# Baseline Results Analysis Extension (Version 1.1)

## 1. Scope

This extension adds Results analyses to the frozen 54,000-run baseline database. It does **not** change the six scientific data tables, the frozen configuration, the model equations, the policy solver, or the production-run identities. It also does not run sensitivity or robustness variants.

The purpose is to execute analyses that were already motivated by the Methodology but were not fully represented in the original four figures and six summary tables:

1. realised HV response distributions;
2. complete policy sequences and matched action-transition matrices;
3. BU belief trajectories with marginal profile/delay learning and numbers at risk;
4. the full set of efficiency and control outcomes;
5. a small set of reproducibly selected matched cases.

Run the extension from the archive root:

```powershell
& '.venv\Scripts\python.exe' scripts\analyze_baseline.py
```

The default command validates the relational database before creating outputs.

## 2. Added tables

### 2.1 `hv_response_distribution.csv`

**Grain:** information condition × AV profile × true HV profile × nominal delay × realised HV response.

The table reports count, denominator and proportion for H1 (yield), H2 (maintain) and H3 (block). All three response codes are retained even when a response has zero support. This prevents the absence of a category from being mistaken for missing data.

**Primary use:** RQ1 and the interpretation of AV action/completion differences. The table can be marginalised over delay or AV profile for a concise figure while preserving the full factorial values for tables and appendices.

### 2.2 `final_action_transitions.csv`

**Grain:** contrast × aggregation level × reference action × treatment action.

Transitions are generated for:

- OL → FB (`FB_minus_OL`);
- FB → BU (`BU_minus_FB`);
- BU → CI (`CI_minus_BU`).

The table contains overall, AV-profile, true-HV-profile, delay and full-factorial strata. Each row records whether the action changed, the transition count, the matched denominator and the transition proportion.

**Interpretation:** BU–FB is the total effect of enabling posterior revision within the model. Once an earlier decision differs, later physical states may also differ. FB–OL is the total effect of feedback and repeated re-solving under the fixed prior.

### 2.3 `bu_decision_sequence_patterns.csv`

**Grain:** aggregation level × complete BU executable action sequence.

Examples include:

- `A1`;
- `A2→A2→A1`;
- `A3→A3→A2→A1`;
- `A3→A3→A3→A3→A3→A3`.

The table records the first and last actions, final action, decision count, final-deferral status, sequence class, count and proportion. Overall, marginal-factor and full-factorial summaries are included.

**Primary use:** to distinguish final A3 from temporary waiting and to show whether a final A1/A2 decision followed repeated replanning.

### 2.4 `bu_belief_trajectories.csv`

**Grain:** aggregation level × BU belief epoch.

The table reports:

- mean, median and IQR of posterior probability assigned to the true joint profile-delay state;
- posterior mass assigned to the true HV profile after summing over delays;
- posterior mass assigned to the true delay after summing over profiles;
- belief entropy;
- true-state probability gain relative to the initial prior;
- entropy reduction relative to the initial prior;
- number of active pre-merge runs at each epoch;
- epoch-level response-prediction error and its denominator;
- separate identification of executable pre-merge snapshots and terminal-only reports.

The marginal probabilities are defined as:

```text
P(true profile) = sum of posterior probability over all delay states with the true profile
P(true delay)   = sum of posterior probability over all profile states with the true delay
```

**Primary use:** to determine whether the acceleration likelihood identifies response timing more readily than behavioural profile, and whether learning occurs early enough to change the selected policy.

### 2.5 `efficiency_control_summary.csv`

**Grain:** condition or condition × AV profile × metric.

Metrics are:

- initiation time;
- completion time;
- waiting time to initiation;
- temporary wait count;
- realised AV speed change;
- AV control effort;
- HV control effort.

Each row contains the metric-specific denominator, mean, median, 5th/25th/75th/95th percentiles and non-zero count/rate. The non-zero rate is retained because all-run control-effort medians can equal zero when waiting is common.

**Denominator rules:**

- initiation time and waiting time: initiated runs;
- completion time: completed runs;
- temporary waits, AV speed change and control effort: all runs, retaining zeros.

### 2.6 `matched_case_examples.csv`

Three cases are selected by deterministic rules:

1. **Learning without action change:** largest BU true-state probability gain among matched FB/BU runs with the same complete executable action sequence and trigger;
2. **BU avoids an FB violation:** largest BU-minus-FB minimum-margin improvement among cases with FB violation = 1 and BU violation = 0;
3. **Feedback changes open-loop policy:** largest observed FB-minus-OL minimum-margin improvement among matched pairs with different final actions.

The table records the selected run identifiers, initial speed/gap state, true latent state, final policy, trigger, realised HV response, completion/safety outcomes, terminal belief and update opportunities. These cases are explanatory illustrations, not additional estimands.

## 3. Added figures

- **Figure 5:** realised H1/H2/H3 distribution by condition and true HV profile. The full AV-profile and delay stratification remains in the CSV table.
- **Figure 6:** three 3×3 final-action transition matrices, with counts and shares of all 13,500 matched pairs.
- **Figure 7:** BU joint-state learning, marginal profile/delay learning, entropy and epoch-level prediction error. The second line below each epoch gives the active-run count.
- **Figure 8:** median initiation/completion/waiting outcomes and non-zero AV-effort support by condition and AV profile. Blank bars indicate that no eligible run exists for the conditional metric; denominators must be read from the table.
- **Figure 9:** three matched cases. Each row reports the initial gap and closing speed, complete action sequences, realised HV response, rear and required gaps, and the posterior probability assigned to the true joint state.

## 4. Reporting rules

### 4.1 Prediction error

Use both measures, but do not treat them as interchangeable:

- **epoch-level error:** number of incorrect response predictions divided by all executed prediction opportunities;
- **any-run error:** proportion of eligible runs containing at least one incorrect epoch.

Feedback conditions usually have more prediction opportunities, so any-run error can be larger even when the per-epoch error rate is unchanged or lower.

### 4.2 Conditional continuous outcomes

Binary outcomes use all complete matched pairs. A continuous measure that exists only after initiation, exposure or closing exposure is compared only when it is observed under both conditions. The matched pair count must be reported. Changes in the conditional continuous distribution must be interpreted separately from changes in initiation or completion support.

### 4.3 Policy sequences

A final action is not a complete decision history. In particular:

- final A3 may follow six repeated waits or a failed switch from A2;
- final A1 may be immediate or follow repeated A2/A3 decisions;
- final A2 can involve trigger revision before initiation.

Use the sequence table when interpreting why matched final-action differences are sparse.

### 4.4 Belief learning

A higher true-state posterior is evidence of improved identification within the specified likelihood model, not proof that the inferred profile is empirically correct. Joint-state, profile-marginal and delay-marginal results should be presented together because different profile-delay combinations can remain observationally equivalent over short intervals.

### 4.5 Case examples

Case plots illustrate mechanisms already counted in the matched tables. They must not be described as representative real-world episodes or used to replace aggregate results.

## 5. Suggested Chapter 5 placement

1. **Baseline decision landscape:** Figures 1, 2 and 5; action and HV-response tables.
2. **RQ1 complete-information heterogeneity:** stratified outcomes and HV-response distribution under CI.
3. **RQ2 physical feedback and replanning:** FB–OL matched contrasts, Figure 6 and BU/FB/OL sequence tables as relevant.
4. **RQ3 belief learning and decision value:** Figures 3 and 7, BU–FB transition rows, prediction-error measures and mitigation/harm counts.
5. **Efficiency and control consequences:** Figure 8 and `efficiency_control_summary.csv`.
6. **Mechanism illustrations:** Figure 9 after the aggregate matched findings, not before them.

## 6. Reproducibility

`analysis/analysis_manifest.json` records SHA-256 identities for the four source tables used by the extended workflow and for every generated table and figure. `metadata/submission_manifest.json` records the delivered archive contents. The frozen production manifest remains an historical record of the original baseline generation and is not rewritten as though the new analysis code had generated the baseline data.
