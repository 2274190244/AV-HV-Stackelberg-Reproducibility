# Reproducible AV-HV Lane-Changing Simulation Database

**Analysis extension 1.1:** the frozen baseline data, model configuration, and production identities are unchanged. The results workflow has been expanded to include follower-response distributions, policy sequences, transition matrices, belief trajectories, efficiency/control summaries, and deterministic matched cases.

This archive implements the four information conditions defined in Chapter 4:

- **CI:** complete information about the true HV profile-delay state;
- **OL:** prior-based open-loop planning frozen at the initial epoch;
- **FB:** prior-based state feedback with repeated pre-merge re-solving;
- **BU:** state feedback with unilateral Bayesian belief updating.

The frozen baseline contains 500 Latin-hypercube scenarios, three AV utility profiles, nine true HV profile-delay states, and four information conditions. The complete factorial design therefore contains exactly 54,000 game instances.

## Scientific Scope

The database supports controlled comparisons of decision and safety-efficiency outcomes under different information structures. It does not estimate real-world crash frequency and is not calibrated as a trajectory-prediction model. Parameters are frozen before the production run, and pilot runs are used only to verify implementation, action support, relational integrity, and deterministic reproducibility.

## Environment

The reference environment is:

- Python 3.12.13
- NumPy 2.5.1
- SciPy 1.18.0
- pandas 3.0.3
- Matplotlib 3.10.8

Create the environment on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
& '.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

The exact package inventory used for production is recorded in `requirements.txt` and `metadata/run_metadata.json`.

## Configuration Contract

`config/config.json` and `config/frozen_config.json` contain the complete result-affecting configuration. The JSON schema rejects unknown and missing fields. Model order is defined only by explicit arrays, including the AV profiles, HV profiles, information conditions, latent states, LHS dimensions, and tie-breaking rules.

The scenario bank uses:

```python
qmc.LatinHypercube(
    d=3,
    scramble=True,
    strength=1,
    optimization=None,
    rng=np.random.default_rng(2026),
)
```

The LHS dimension order is `v_a_initial_mps`, `closing_speed_initial_mps`, and `safety_margin_initial_m`. Generated row order is preserved and mapped to `SCN0001` through `SCN0500`.

## Verification and Execution

Run the complete automated test suite:

```powershell
& '.venv\Scripts\python.exe' -m pytest -q
```

Run two independent 50-scenario pilots:

```powershell
& '.venv\Scripts\python.exe' scripts\run_pilot.py --output artifacts\pilot_run_1
& '.venv\Scripts\python.exe' scripts\run_pilot.py --output artifacts\pilot_run_2
& '.venv\Scripts\python.exe' scripts\freeze_after_pilots.py
```

Run or resume the frozen baseline:

```powershell
& '.venv\Scripts\python.exe' scripts\run_baseline.py
```

Production is checkpointed by scenario under `data/staging/SCNxxxx`. A fragment is reused only when its scenario identifier, frozen-configuration hash, source-tree hash, file sizes, and six file hashes all match. Final plain CSV files are concatenated in scenario order. Compressed tables are decompressed and reassembled into a single deterministic gzip stream.

Validate an existing baseline independently:

```powershell
& '.venv\Scripts\python.exe' scripts\validate_database.py `
  --data data\baseline `
  --config config\frozen_config.json `
  --expected-scenarios 500 `
  --expected-runs 54000
```

## Database Tables

| Table | Grain | Purpose |
|---|---|---|
| `scenarios.csv` | one row per LHS scenario | raw unit coordinates and derived initial states |
| `game_instances.csv` | one row per complete run | factors, terminal decision, outcomes, and learning summaries |
| `decisions.csv` | one row per executable decision epoch | physical state, belief reference, feasible set, and selected policy |
| `beliefs.csv` | one row per run, belief epoch, and latent state | prior, likelihood, posterior, and terminal-only reporting |
| `trajectories.csv.gz` | one row per realised integration state | complete physical trajectory and exposure audit |
| `policy_pairs.csv.gz` | one row per candidate plan and latent-state best response | backward-induction, utility, safety-screen, and tie audit |
| `metadata/dictionary.csv` | one row per declared column | definitions, units, types, roles, missingness, and methodology source |

Read compressed tables directly with pandas:

```python
import pandas as pd

trajectories = pd.read_csv("data/baseline/trajectories.csv.gz")
policy_pairs = pd.read_csv("data/baseline/policy_pairs.csv.gz")
```

For large audit tables, use `chunksize=` unless all rows are required simultaneously.

## Results Workflow

Generate the complete baseline Results package:

```powershell
& '.venv\Scripts\python.exe' scripts\analyze_baseline.py
```

The command first validates the relational database unless `--skip-validation` is explicitly supplied. It then produces **twelve CSV tables** and **nine figures**, each figure in 300-dpi PNG and vector PDF.

### Core tables retained from version 1.0

- `condition_summary.csv`: condition-level outcomes with explicit denominators and lower-tail quantiles;
- `action_distribution.csv`: final AV action distribution by condition and AV profile;
- `matched_contrasts.csv`: `BU - FB`, `FB - OL`, and `CI - BU` paired contrasts;
- `bu_learning_summary.csv`: terminal BU learning by true HV profile and delay, including update-opportunity support;
- `stratified_outcome_summary.csv`: the complete condition × AV profile × HV profile × delay design;
- `matched_primary_pairs.csv`: one row per matched scenario-profile-state cell.

### Added Results analyses

- `hv_response_distribution.csv`: H1/H2/H3 realised-response counts across condition, AV profile, true HV profile, and delay; zero-support response categories are retained;
- `final_action_transitions.csv`: OL→FB, FB→BU, and BU→CI action-transition matrices at overall, marginal-factor, and full-factorial levels;
- `bu_decision_sequence_patterns.csv`: complete BU action sequences, including repeated waiting, repeated A2, and switches between policy templates;
- `bu_belief_trajectories.csv`: joint true-state probability, true-profile and true-delay marginal posterior, entropy, change from prior, active-run counts, and epoch-level prediction error;
- `efficiency_control_summary.csv`: initiation time, completion time, waiting time, temporary waits, AV speed change, and AV/HV control effort with metric-specific denominators and non-zero effort rates;
- `matched_case_examples.csv`: three cases selected by fixed rules rather than manual visual selection.

The added figures are:

5. realised HV response distribution;
6. final-action transition matrices;
7. BU belief trajectories with numbers at risk and epoch-level prediction error;
8. efficiency and control outcomes by condition and AV profile;
9. three matched mechanism cases showing initial conditions, action sequences, realised HV responses, rear/required-gap trajectories, and true-state posterior trajectories.

The matched key remains:

```text
scenario_id + av_profile + true_latent_state_id
```

The contrasts have the following precise interpretations:

1. `BU - FB` is the total within-model consequence of enabling posterior revision. Before the first policy divergence, the conditions differ only in belief updating; after divergence, the contrast also includes downstream physical-state consequences of that belief-induced decision.
2. `FB - OL` is the total within-model consequence of allowing physical-state feedback and repeated re-solving while retaining the common prior.
3. `CI - BU` measures the residual gap between complete and learned information.

Baseline reporting is descriptive and paired. The workflow does not generate p-values and does not run sensitivity or robustness variants. Binary outcomes include improvement, deterioration, and tie counts. Continuous contrasts use complete matched pairs for which the measure is observed in both conditions and report the pair count. Epoch-level prediction error is reported separately from any-run error because repeated-feedback conditions have more prediction opportunities.

The three illustrative cases are chosen reproducibly:

1. the largest BU true-state probability gain among FB/BU runs with the same complete executable action sequence and trigger;
2. the largest BU-minus-FB realised minimum-margin improvement among cases where BU avoids an FB margin violation;
3. the largest observed FB-minus-OL minimum-margin improvement among pairs with different final actions.

Full output definitions and recommended Chapter 5 use are documented in `docs/results_analysis_extension.md` and `Database_and_Results_Guide_CN.docx`.

## Missing-Value Rules

Continuous safety measures are empty when their physical denominator does not exist. In particular, `min_margin_m` and `min_gap_m` are missing when no exposure occurs, and `min_ttc_s` is missing unless exposure, positive gap, and positive closing speed hold. Corresponding event indicators are zero outside their applicable exposure set. Full rules are recorded in `metadata/dictionary.csv`.

## Reproducibility Identities

CSV output uses UTF-8, LF line endings, fixed column and row order, `.12g` floating-point formatting, empty missing values, and `0/1` booleans. Gzip output fixes compression level, timestamp, and filename metadata. The manifest reports both:

- `content_sha256`: SHA-256 of canonical uncompressed CSV bytes;
- `file_sha256`: SHA-256 of the file actually delivered.

Elapsed time, timestamps, interpreter paths, and logs are recorded but intentionally excluded from cross-run byte identity.

