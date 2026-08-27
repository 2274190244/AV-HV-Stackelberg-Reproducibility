# AV-HV Baseline Simulation and CSV Database Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, and execute the CI/OL/FB/BU simulation defined in the approved methodology, producing a reproducible 54,000-run relational CSV database, Python code, metadata, and analysis guidance.

**Architecture:** A configuration-driven Python package separates scenario generation, vehicle dynamics, policy schedules, utility evaluation, Stackelberg solving, Bayesian updating, information-condition execution, outcome calculation, and deterministic data writing. A 50-scenario pilot must pass the Appendix C verification matrix and deterministic-content checks before the frozen 500-scenario baseline run is allowed.

**Tech Stack:** Python 3.12.13, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.3, Matplotlib 3.10.8, pytest, jsonschema, Jupyter, python-docx.

## Global Constraints

- Authoritative specification: `docs/superpowers/specs/2026-08-05-av-hv-baseline-database-design.md`.
- Source manuscript: external dissertation manuscript (not included in the public repository).
- Production master seed: `2026`; baseline scenario count: `500`; exact run count: `54,000`.
- Production LHS: `qmc.LatinHypercube(d=3, scramble=True, strength=1, optimization=None, rng=np.random.default_rng(2026))`.
- No sensitivity variants, real-data calibration, p-value tests, or Results prose in this phase.
- `config.json` is the sole source of result-affecting settings; unknown or missing keys must fail validation.
- Submission-facing code, data, metadata, README, logs, and notebooks use English; the private operating guide uses Chinese.
- Large audit tables are `trajectories.csv.gz` and `policy_pairs.csv.gz`; both retain complete records.
- Stable CSV serialization uses UTF-8, LF, empty-field missing values, deterministic ordering, `.12g` floats, and deterministic gzip (`compresslevel=6`, `mtime=0`, empty filename header).
- No valid Git repository exists; use `source_tree_sha256` checkpoints and set `git_commit` to JSON null.

## Planned File Structure

```text
AV_HV_baseline_database_v1/
├── pyproject.toml
├── requirements.txt
├── README.md
├── config/
│   ├── config.json
│   ├── config.schema.json
│   └── frozen_config.json
├── src/av_hv_sim/
│   ├── __init__.py
│   ├── config.py
│   ├── identity.py
│   ├── serialization.py
│   ├── models.py
│   ├── scenario_design.py
│   ├── dynamics.py
│   ├── policies.py
│   ├── utilities.py
│   ├── solver.py
│   ├── beliefs.py
│   ├── conditions.py
│   ├── outcomes.py
│   ├── writers.py
│   └── validation.py
├── scripts/
│   ├── run_pilot.py
│   ├── run_baseline.py
│   ├── validate_database.py
│   └── analyze_baseline.py
├── tests/
│   ├── test_config_identity.py
│   ├── test_scenarios_dynamics.py
│   ├── test_policies_utilities.py
│   ├── test_solver.py
│   ├── test_beliefs.py
│   ├── test_conditions.py
│   ├── test_outcomes_writers.py
│   └── test_appendix_c_matrix.py
├── notebooks/
│   ├── 01_database_validation.ipynb
│   └── 02_results_workflow.ipynb
├── data/baseline/
├── metadata/
│   ├── dictionary.csv
│   ├── manifest.json
│   └── run_metadata.json
├── logs/
│   ├── pilot_validation_report.md
│   └── production_run.log
└── Database_and_Results_Guide_CN.docx
```

---

### Task 1: Isolated Environment, Configuration Contract, and Deterministic Identity

**Files:**
- Create: `AV_HV_baseline_database_v1/requirements.txt`
- Create: `AV_HV_baseline_database_v1/pyproject.toml`
- Create: `AV_HV_baseline_database_v1/config/config.json`
- Create: `AV_HV_baseline_database_v1/config/config.schema.json`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/config.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/identity.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/serialization.py`
- Test: `AV_HV_baseline_database_v1/tests/test_config_identity.py`

**Interfaces:**
- Produces: `load_config(path: Path) -> dict[str, Any]`.
- Produces: `canonical_json_bytes(value: Any) -> bytes`.
- Produces: `sha256_bytes(payload: bytes) -> str`.
- Produces: `source_tree_sha256(root: Path, include: Sequence[Path]) -> str`.
- Produces: `canonical_csv_bytes(frame: pd.DataFrame, columns: Sequence[str], sort_by: Sequence[str]) -> bytes`.
- Produces: `write_deterministic_gzip(payload: bytes, path: Path) -> None`.

- [ ] **Step 1: Create the isolated Python 3.12.13 environment and install exact dependencies**

Run:

```powershell
python -m venv 'AV_HV_baseline_database_v1\.venv'
& 'AV_HV_baseline_database_v1\.venv\Scripts\python.exe' -m pip install --upgrade pip
& 'AV_HV_baseline_database_v1\.venv\Scripts\python.exe' -m pip install numpy==2.5.1 scipy==1.18.0 pandas==3.0.3 matplotlib==3.10.8 pytest jsonschema jupyter nbformat python-docx
& 'AV_HV_baseline_database_v1\.venv\Scripts\python.exe' -m pip freeze | Set-Content -Encoding utf8 'AV_HV_baseline_database_v1\requirements.txt'
```

Expected: Python reports 3.12.13 and imports all declared packages.

- [ ] **Step 2: Write failing configuration and deterministic-serialization tests**

```python
def test_config_rejects_unknown_keys(tmp_path):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["undeclared"] = 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="Additional properties"):
        load_config(path)

def test_gzip_is_byte_stable(tmp_path):
    payload = b"a,b\n1,2\n"
    one, two = tmp_path / "one.csv.gz", tmp_path / "two.csv.gz"
    write_deterministic_gzip(payload, one)
    write_deterministic_gzip(payload, two)
    assert one.read_bytes() == two.read_bytes()
    assert gzip.decompress(one.read_bytes()) == payload
```

- [ ] **Step 3: Run the focused tests and confirm failure**

Run: `AV_HV_baseline_database_v1\.venv\Scripts\python.exe -m pytest AV_HV_baseline_database_v1\tests\test_config_identity.py -v`

Expected: FAIL because `ConfigError`, `load_config`, and deterministic writers do not exist.

- [ ] **Step 4: Implement schema validation and canonical serialization**

```python
class ConfigError(ValueError):
    pass

def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    schema_path = path.with_name("config.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        jsonschema.Draft202012Validator(schema).validate(value)
    except jsonschema.ValidationError as exc:
        raise ConfigError(exc.message) from exc
    _validate_weight_sums(value)
    _validate_time_grid(value)
    return value

def _validate_weight_sums(value: Mapping[str, Any]) -> None:
    profiles = [*value["av_profiles"].items(), *value["hv_profiles"].items()]
    for name, profile in profiles:
        total = math.fsum(float(weight) for weight in profile["weights"].values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ConfigError(f"Weights for {name} sum to {total}, not 1.0")
    prior_total = math.fsum(float(p) for p in value["belief"]["prior_probabilities"])
    if not math.isclose(prior_total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ConfigError(f"Prior probabilities sum to {prior_total}, not 1.0")

def _validate_time_grid(value: Mapping[str, Any]) -> None:
    dt = float(value["timing"]["integration_step_s"])
    decision_dt = float(value["timing"]["decision_interval_s"])
    wait = float(value["timing"]["wait_horizon_s"])
    if dt <= 0.0 or decision_dt <= 0.0 or wait <= 0.0:
        raise ConfigError("Time-grid values must be positive")
    if not math.isclose(decision_dt / dt, round(decision_dt / dt), abs_tol=1e-12):
        raise ConfigError("Decision interval must be an integer multiple of integration step")
    if not math.isclose(wait / decision_dt, round(wait / decision_dt), abs_tol=1e-12):
        raise ConfigError("Wait horizon must be an integer multiple of decision interval")

def canonical_json_bytes(value: Any) -> bytes:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")

def write_deterministic_gzip(payload: bytes, path: Path) -> None:
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                           compresslevel=6, mtime=0) as stream:
            stream.write(payload)
```

The JSON schema must set `additionalProperties: false` recursively and require every field listed in the approved specification.

- [ ] **Step 5: Re-run the focused tests**

Expected: all `test_config_identity.py` tests PASS, and two deterministic gzip writes have equal SHA-256.

- [ ] **Step 6: Record a source-tree checkpoint**

Run the identity helper over `src/`, `scripts/`, `tests/`, `config/`, `pyproject.toml`, and `requirements.txt`; store the value in `logs/production_run.log` as `task_1_source_tree_sha256`.

---

### Task 2: Scenario Design and Longitudinal Dynamics

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/models.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/scenario_design.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/dynamics.py`
- Test: `AV_HV_baseline_database_v1/tests/test_scenarios_dynamics.py`

**Interfaces:**
- Produces: immutable `Scenario`, `VehicleState`, and `JointState` dataclasses.
- Produces: `generate_scenarios(config: Mapping[str, Any], count: int) -> list[Scenario]`.
- Produces: `step_vehicle(state: VehicleState, requested_accel: float, dt: float, vmax: float) -> tuple[VehicleState, float]`.
- Produces: `rear_gap`, `closing_speed`, `required_gap`, `safety_margin`, `implemented_delay`, and `longitudinal_ttc` pure functions.

- [ ] **Step 1: Write failing scenario and dynamics tests**

```python
def test_lhs_is_reproducible_and_stratified(config):
    a = generate_scenarios(config, 500)
    b = generate_scenarios(config, 500)
    assert a == b
    assert [s.scenario_id for s in a] == [f"SCN{i:04d}" for i in range(1, 501)]
    for dim in range(3):
        bins = sorted(int(s.lhs_unit[dim] * 500) for s in a)
        assert bins == list(range(500))

def test_derived_initial_state(config):
    s = generate_scenarios(config, 1)[0]
    assert s.v_h0 == pytest.approx(s.v_a0 + s.closing_speed0)
    assert s.gap0 == pytest.approx(s.margin0 + 2.0 + 1.5 * s.v_h0)

@pytest.mark.parametrize(("nominal", "expected"), [(0.75, 0.8), (1.25, 1.3), (1.50, 1.5)])
def test_delay_quantisation(nominal, expected):
    assert implemented_delay(nominal, 0.1) == pytest.approx(expected)
```

- [ ] **Step 2: Run tests and confirm failure**

Expected: FAIL because scenario and dynamics functions are absent.

- [ ] **Step 3: Implement immutable states, exact LHS, and Equations (1)–(6c)**

Use the frozen dimension order, explicit `qmc.scale`, no post-generation sorting, and scalar constant-acceleration updates with speed clipping. TTC returns `None` unless exposure is active, gap is positive, and closing speed is positive.

- [ ] **Step 4: Add hand-calculated kinematics and boundary tests**

```python
def test_constant_acceleration_step():
    nxt, effective = step_vehicle(VehicleState(0.0, 10.0), 2.0, 0.1, 33.3)
    assert effective == pytest.approx(2.0)
    assert nxt.speed == pytest.approx(10.2)
    assert nxt.position == pytest.approx(1.01)

def test_speed_cap_clips_acceleration():
    nxt, effective = step_vehicle(VehicleState(0.0, 33.25), 1.0, 0.1, 33.3)
    assert effective == pytest.approx(0.5)
    assert nxt.speed == pytest.approx(33.3)
```

- [ ] **Step 5: Run tests and record checkpoint**

Expected: all scenario/dynamics tests PASS and all 500 points remain inside declared half-open bounds.

---

### Task 3: Candidate Policies and Utility Components

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/policies.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/utilities.py`
- Test: `AV_HV_baseline_database_v1/tests/test_policies_utilities.py`

**Interfaces:**
- Produces: `AvAction` and `HvAction` enums with fixed order.
- Produces: `PlanSchedule` and `ResponseSchedule` dataclasses.
- Produces: `instantiate_a1`, `instantiate_a2`, `instantiate_a3`, and `instantiate_hv_response`.
- Produces: `normalise`, `utility_components`, `av_utility`, and `hv_utility`.

- [ ] **Step 1: Write failing schedule tests**

```python
def test_a2_accelerates_only_until_trigger(config):
    schedule = instantiate_a2(trigger_time=1.0, config=config)
    assert schedule.av_accel(0.9) == pytest.approx(1.0)
    assert schedule.av_accel(1.0) == pytest.approx(0.0)
    assert schedule.merge_time == pytest.approx(1.0)

def test_hv_global_delay_is_not_restarted(config):
    response = instantiate_hv_response(HvAction.YIELD, nominal_delay=0.75, config=config)
    assert response.accel(0.7) == 0.0
    assert response.accel(0.8) == -2.0
    assert response.accel(2.8) == 0.0
```

- [ ] **Step 2: Write failing utility tests**

Assert Equations (7)–(9), outside-exposure score `1.0`, completed-merge floor `0.30`, control-effort normalisers `3.0/8.0`, and all six profile weight sums.

- [ ] **Step 3: Run tests and confirm failure**

Expected: FAIL because policy and utility modules do not exist.

- [ ] **Step 4: Implement schedules and utility functions**

All values must be read from configuration. No module-level numerical policy constants are permitted.

- [ ] **Step 5: Run tests and record checkpoint**

Expected: all policy/utility tests PASS, including fixed action order and tie tolerance.

---

### Task 4: Candidate Rollouts and Stackelberg Solver

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/solver.py`
- Test: `AV_HV_baseline_database_v1/tests/test_solver.py`

**Interfaces:**
- Consumes: dynamics, policy schedules, utilities, current state/history, latent state, and belief.
- Produces: `RolloutResult`, `FollowerEvaluation`, `CandidateEvaluation`, and `DecisionSolution` dataclasses.
- Produces: `rollout_candidate`, `best_hv_response`, `posterior_safe_probability`, `select_a2_trigger`, and `solve_epoch`.

- [ ] **Step 1: Write failing tests for follower best response, fallback, and ties**

```python
def test_follower_tie_order_prefers_yield_before_maintain_before_block(tied_fixture):
    result = best_hv_response(tied_fixture)
    assert result.response is HvAction.YIELD

def test_conflict_fallback_keeps_best_response_defined(all_conflict_fixture):
    result = best_hv_response(all_conflict_fixture)
    assert result.used_conflict_fallback is True
    assert result.response in set(HvAction)
```

- [ ] **Step 2: Write failing A2 and feasibility tests**

Test no-trigger exclusion, posterior threshold equality at `0.95`, CI reduction to a point mass, unique earliest safe trigger, and waiting remaining feasible.

- [ ] **Step 3: Run tests and confirm failure**

Expected: FAIL because solver interfaces are absent.

- [ ] **Step 4: Implement rollout, follower evaluation, A2 trigger, and AV selection**

Candidate rollouts use the exact schedule-induced HV response for each latent state. Tie handling follows configuration: follower lower effort, then yield/maintain/block; AV higher safety, lower effort, then immediate/accelerate/wait.

- [ ] **Step 5: Run tests and record checkpoint**

Expected: all solver tests PASS and every returned decision includes full candidate audit records.

---

### Task 5: Bayesian Belief Updating

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/beliefs.py`
- Test: `AV_HV_baseline_database_v1/tests/test_beliefs.py`

**Interfaces:**
- Produces: `LatentState`, `BeliefState`, and `BeliefRecord`.
- Produces: `initial_belief`, `log_likelihoods`, `update_belief`, `belief_entropy`, and `modal_hv_response`.

- [ ] **Step 1: Write failing posterior tests**

```python
def test_neutral_prior_order_and_mass(config):
    belief = initial_belief(config)
    assert len(belief.probabilities) == 9
    assert belief.probabilities["moderate__1.25"] == pytest.approx(0.60)
    assert sum(belief.probabilities.values()) == pytest.approx(1.0)

def test_update_uses_logsumexp_and_normalises(config, informative_observation):
    posterior = update_belief(initial_belief(config), informative_observation, config)
    assert all(p >= 0.0 for p in posterior.probabilities.values())
    assert sum(posterior.probabilities.values()) == pytest.approx(1.0)
```

- [ ] **Step 2: Add tests for identical predictions and zero-support rejection**

States predicting identical acceleration must receive identical likelihood multipliers; configurations assigning zero prior to any state must fail validation.

- [ ] **Step 3: Implement Equation (11g)–(11h), entropy, and modal-response ties**

Use `scipy.special.logsumexp`. Observations are effective HV accelerations over the exact non-overlapping interval indices defined by Equation (6f).

- [ ] **Step 4: Run tests and record checkpoint**

Expected: all belief tests PASS and posterior arrays contain no NaN/inf.

---

### Task 6: CI, OL, FB, and BU Execution Engines

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/conditions.py`
- Test: `AV_HV_baseline_database_v1/tests/test_conditions.py`

**Interfaces:**
- Produces: `RunKey`, `DecisionRecord`, `TrajectoryRecord`, `PolicyPairRecord`, and `RunTrace`.
- Produces: `run_ci`, `run_ol`, `run_fb`, `run_bu`, and `run_matched_cell`.

- [ ] **Step 1: Write failing condition-invariant tests**

Test CI point mass, OL one-shot freeze, FB fixed prior with state feedback, BU posterior revision, common initial state, independent realised state after divergence, and no post-initiation decisions.

- [ ] **Step 2: Write failing temporal-boundary tests**

```python
def test_terminal_update_does_not_create_seventh_action(delayed_fixture):
    trace = run_bu(delayed_fixture)
    assert max(d.epoch for d in trace.decisions) <= 5
    assert trace.terminal_belief_epoch == 6

def test_commitment_stops_replanning(immediate_fixture):
    trace = run_fb(immediate_fixture)
    assert trace.decisions[0].merge_initiated is True
    assert len(trace.decisions) == 1
```

- [ ] **Step 3: Run tests and confirm failure**

Expected: FAIL because condition engines do not exist.

- [ ] **Step 4: Implement the shared receding-horizon loop and condition-specific state transitions**

Use one shared execution kernel parameterised by an information-policy object so all physical and utility logic is identical across conditions. OL bypasses later solves; CI supplies point-mass truth; FB retains `b0`; BU updates before executable epochs 1–5 and records epoch-6 terminal posterior only.

- [ ] **Step 5: Run tests and record checkpoint**

Expected: all condition tests PASS and matched cells contain four uniquely identified traces.

---

### Task 7: Outcomes, Relational Writers, and Appendix C Verification Matrix

**Files:**
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/outcomes.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/writers.py`
- Create: `AV_HV_baseline_database_v1/src/av_hv_sim/validation.py`
- Create: `AV_HV_baseline_database_v1/scripts/validate_database.py`
- Test: `AV_HV_baseline_database_v1/tests/test_outcomes_writers.py`
- Test: `AV_HV_baseline_database_v1/tests/test_appendix_c_matrix.py`

**Interfaces:**
- Produces: `compute_run_outcomes(trace, config) -> RunOutcome`.
- Produces: streaming `DatabaseWriters` for six relational tables.
- Produces: `ValidationReport` with named checks, counts, failures, and status.

- [ ] **Step 1: Write failing outcome tests**

Test completion, final deferral, temporary waits, no-exposure NAs, closing-exposure TTC, critical TTC `< 1.5`, margin violation, conflict, prediction error, entropy, mitigation, and harm.

- [ ] **Step 2: Write failing serialization and relationship tests**

Write the same small matched dataset twice; require identical content/file hashes, stable row ordering, unique primary keys, valid foreign keys, and four conditions per matched cell.

- [ ] **Step 3: Implement outcome calculation and deterministic writers**

Writers must buffer bounded chunks, sort by declared keys within the canonical global iteration order, write temporary files, validate them, then atomically replace final paths.

- [ ] **Step 4: Implement all 30 Appendix C checks as named tests**

The validation report must include exactly the test areas documented in Table C1, plus row counts, schema checks, posterior sums, and hash checks. Each test returns `PASS` or a concrete failure record.

- [ ] **Step 5: Run all tests and record checkpoint**

Run: `AV_HV_baseline_database_v1\.venv\Scripts\python.exe -m pytest AV_HV_baseline_database_v1\tests -q`

Expected: zero failures and an explicit test count greater than or equal to 30.

---

### Task 8: Pilot Run, Degeneracy Audit, and Frozen Configuration

**Files:**
- Create: `AV_HV_baseline_database_v1/scripts/run_pilot.py`
- Create: `AV_HV_baseline_database_v1/logs/pilot_validation_report.md`
- Create: `AV_HV_baseline_database_v1/config/frozen_config.json`

**Interfaces:**
- Consumes: the complete simulator and baseline config.
- Produces: a discarded 50-scenario/5,400-run pilot database and a permanent validation report.

- [ ] **Step 1: Implement pilot orchestration**

The script derives a validated in-memory pilot configuration with `scenario_count=50` and `design_variant="pilot"`, runs all `50 × 3 × 9 × 4` cells, and writes to `artifacts/pilot_run_1/` without mutating baseline config.

- [ ] **Step 2: Run pilot once and inspect required audits**

Run: `AV_HV_baseline_database_v1\.venv\Scripts\python.exe AV_HV_baseline_database_v1\scripts\run_pilot.py --config AV_HV_baseline_database_v1\config\config.json --output AV_HV_baseline_database_v1\artifacts\pilot_run_1`

Expected: 5,400 run-level rows; all validation tests PASS; action-support table contains A1, A2, and A3 feasibility/selection counts; waiting dominance is quantified.

- [ ] **Step 3: Repeat pilot in a second directory**

Run the identical command with `pilot_run_2`. Require equal `content_sha256` for every stable table and equal `file_sha256` for deterministic data files.

- [ ] **Step 4: Resolve only verified implementation defects**

If a test fails, record the failing invariant and minimal correction in `pilot_validation_report.md`, add a regression test, and rerun both pilots from clean output directories. Do not alter weights, bounds, prior, or policy definitions to obtain a preferred result direction.

- [ ] **Step 5: Freeze production configuration**

Copy canonical validated configuration to `config/frozen_config.json`, set `config_status="frozen"`, calculate `config_sha256`, and write pilot validation status, action support, waiting-dominance statistics, code hash, and config hash to the report.

---

### Task 9: 54,000-Run Production Database and Reproducibility Audit

**Files:**
- Create: `AV_HV_baseline_database_v1/scripts/run_baseline.py`
- Populate: `AV_HV_baseline_database_v1/data/baseline/`
- Populate: `AV_HV_baseline_database_v1/metadata/dictionary.csv`
- Populate: `AV_HV_baseline_database_v1/metadata/manifest.json`
- Populate: `AV_HV_baseline_database_v1/metadata/run_metadata.json`
- Populate: `AV_HV_baseline_database_v1/logs/production_run.log`

**Interfaces:**
- Consumes: frozen config, source-tree hash, and verified simulator.
- Produces: six data tables, metadata, and final validation status.

- [ ] **Step 1: Implement resumable production orchestration without partial-file ambiguity**

The production command writes to a unique staging directory. A completed matched cell is checkpointed separately from canonical final CSVs. Final tables are regenerated deterministically from checkpoints in canonical order; failed or interrupted runs never overwrite accepted outputs.

- [ ] **Step 2: Execute the production run**

Run:

```powershell
& 'AV_HV_baseline_database_v1\.venv\Scripts\python.exe' 'AV_HV_baseline_database_v1\scripts\run_baseline.py' --config 'AV_HV_baseline_database_v1\config\frozen_config.json' --output 'AV_HV_baseline_database_v1\data\baseline'
```

Expected: `scenarios.csv` has 500 rows and `game_instances.csv` has 54,000 rows; all six relational outputs are complete.

- [ ] **Step 3: Run database validation**

Run:

```powershell
& 'AV_HV_baseline_database_v1\.venv\Scripts\python.exe' 'AV_HV_baseline_database_v1\scripts\validate_database.py' --data 'AV_HV_baseline_database_v1\data\baseline' --config 'AV_HV_baseline_database_v1\config\frozen_config.json'
```

Expected: unique keys, valid foreign keys, four conditions per matched cell, valid missingness, posterior sums, condition invariants, and declared row counts all PASS.

- [ ] **Step 4: Generate metadata and hashes**

Create `dictionary.csv` directly from schema definitions; create deterministic `manifest.json` with content/file hashes and row counts; create volatile `run_metadata.json` and log with environment and wall-clock times.

- [ ] **Step 5: Perform an independent run-level reproduction check**

Regenerate `scenarios.csv` and `game_instances.csv` in a clean verification directory and require equal `content_sha256`. Full trajectory/policy-pair regeneration is not duplicated after their writers and pilot byte checks pass, to avoid unnecessary compute duplication.

---

### Task 10: Python Analysis Interface, Notebook, Documentation, and Delivery Archive

**Files:**
- Create: `AV_HV_baseline_database_v1/scripts/analyze_baseline.py`
- Create: `AV_HV_baseline_database_v1/tests/test_analysis.py`
- Create: `AV_HV_baseline_database_v1/notebooks/01_database_validation.ipynb`
- Create: `AV_HV_baseline_database_v1/notebooks/02_results_workflow.ipynb`
- Create: `AV_HV_baseline_database_v1/README.md`
- Create: `AV_HV_baseline_database_v1/Database_and_Results_Guide_CN.docx`
- Create: `AV_HV_baseline_database_v1/AV_HV_baseline_database_v1.zip`

**Interfaces:**
- Produces English analysis code and notebooks that load the delivered tables and generate descriptive RQ1–RQ3 summary CSVs without Results prose.
- Produces a Chinese private operating guide and an English reproducibility README.

- [ ] **Step 1: Write analysis smoke tests**

On a fixed pilot fixture, require RQ1 CI grouping, FB-OL one-to-one matching, BU-FB mitigation/harm symmetry, CI-BU matching, policy transition totals, and numbers-at-risk monotonicity.

- [ ] **Step 2: Implement `analyze_baseline.py`**

Provide subcommands `validate`, `rq1`, `rq2`, `rq3`, and `all`. Each writes clearly named summary CSVs with explicit numerators, denominators, medians, IQRs, and matched differences; no p-values are calculated.

- [ ] **Step 3: Build and execute both notebooks**

Notebook 01 verifies table relationships, distributions, missingness, and hashes. Notebook 02 demonstrates the exact Python workflow for RQ1–RQ3, including loading `.csv.gz`, paired joins, policy-transition matrices, belief trajectories, and numbers at risk. Execute both from top to bottom and save outputs.

- [ ] **Step 4: Write the English README and Chinese guide**

README documents environment creation, exact commands, table schema, LHS settings, deterministic serialization, validation, and analysis entry points. The Chinese Word guide explains which tables answer each RQ and how to interpret each generated summary without supplying substantive findings.

- [ ] **Step 5: Render and visually inspect the Chinese Word guide**

Use the bundled document renderer to create page PNGs, inspect every page for clipping, broken tables, or equation/font issues, correct defects, and rerender until clean.

- [ ] **Step 6: Create and verify the delivery ZIP**

Exclude `.venv`, pilot databases, temporary staging data, caches, and rendered QA PNGs. Include frozen config, source, tests, baseline data, notebooks, metadata, logs, README, and Chinese guide. Verify archive extraction, hashes, and smoke commands in a clean temporary directory.

- [ ] **Step 7: Run final verification**

Run the full test suite, database validator, notebook execution check, manifest verification, ZIP extraction smoke test, and placeholder scan. Completion requires zero failed tests, exactly 500 scenarios, exactly 54,000 game instances, and no unexplained schema or missing-value violations.
