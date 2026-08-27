"""Experiment orchestration shared by pilot and production entry points."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from .conditions import run_scenario_profile_block
from .models import Scenario
from .outcomes import compute_run_outcomes
from .scenario_design import generate_scenarios
from .solver import latent_states_from_config
from .validation import ValidationReport, validate_database_directory
from .writers import DatabaseWriters, TableStatistics


@dataclass(frozen=True, slots=True)
class StreamSummary:
    scenario_count: int
    run_count: int
    decision_count: int
    elapsed_seconds: float
    final_action_counts: Mapping[str, int]
    decision_action_counts: Mapping[str, int]
    condition_counts: Mapping[str, int]
    terminal_status_counts: Mapping[str, int]
    table_statistics: Mapping[str, TableStatistics]
    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_count": self.scenario_count,
            "run_count": self.run_count,
            "decision_count": self.decision_count,
            "elapsed_seconds": self.elapsed_seconds,
            "runs_per_second": (
                self.run_count / self.elapsed_seconds if self.elapsed_seconds else None
            ),
            "final_action_counts": dict(self.final_action_counts),
            "decision_action_counts": dict(self.decision_action_counts),
            "condition_counts": dict(self.condition_counts),
            "terminal_status_counts": dict(self.terminal_status_counts),
            "table_statistics": {
                name: asdict(stats) for name, stats in self.table_statistics.items()
            },
        }


@dataclass(frozen=True, slots=True)
class ExperimentSummary(StreamSummary):
    validation: ValidationReport

    def as_dict(self) -> dict[str, Any]:
        result = super().as_dict()
        result["validation"] = self.validation.as_dict()
        return result


def run_experiment(
    *,
    config: Mapping[str, Any],
    output_directory: Path,
    scenario_count: int,
    expected_run_count: int,
    progress: Callable[[int, int, float], None] | None = None,
) -> ExperimentSummary:
    """Run one complete scenario bank and stream all six relational tables."""

    scenarios = generate_scenarios(config, scenario_count)
    streamed = stream_scenarios(
        config=config,
        output_directory=output_directory,
        scenarios=scenarios,
        expected_run_count=expected_run_count,
        progress=progress,
    )
    validation = validate_database_directory(
        output_directory,
        config,
        expected_scenarios=scenario_count,
        expected_runs=expected_run_count,
    )
    return ExperimentSummary(
        scenario_count=streamed.scenario_count,
        run_count=streamed.run_count,
        decision_count=streamed.decision_count,
        elapsed_seconds=streamed.elapsed_seconds,
        final_action_counts=streamed.final_action_counts,
        decision_action_counts=streamed.decision_action_counts,
        condition_counts=streamed.condition_counts,
        terminal_status_counts=streamed.terminal_status_counts,
        table_statistics=streamed.table_statistics,
        validation=validation,
    )


def stream_scenarios(
    *,
    config: Mapping[str, Any],
    output_directory: Path,
    scenarios: Sequence[Scenario],
    expected_run_count: int,
    progress: Callable[[int, int, float], None] | None = None,
) -> StreamSummary:
    """Stream an explicit scenario sequence without final database validation."""

    output_directory = Path(output_directory)
    scenario_count = len(scenarios)
    true_states = latent_states_from_config(config)
    final_actions: Counter[str] = Counter()
    decision_actions: Counter[str] = Counter()
    conditions: Counter[str] = Counter()
    terminal_statuses: Counter[str] = Counter()
    run_count = 0
    decision_count = 0
    started = perf_counter()

    with DatabaseWriters(output_directory, config) as writers:
        for scenario_index, scenario in enumerate(scenarios, start=1):
            writers.write_scenario(scenario)
            for av_profile in config["experiment"]["av_profile_order"]:
                traces = run_scenario_profile_block(
                    scenario=scenario,
                    av_profile=av_profile,
                    true_latent_states=true_states,
                    config=config,
                )
                for trace in traces:
                    writers.write_trace(trace)
                    outcome = compute_run_outcomes(trace, config)
                    final_actions[outcome.final_av_action.value] += 1
                    decision_actions.update(
                        decision.selected_action.value for decision in trace.decisions
                    )
                    conditions[trace.key.information_condition] += 1
                    terminal_statuses[trace.terminal_status] += 1
                    run_count += 1
                    decision_count += len(trace.decisions)
            if progress is not None:
                progress(scenario_index, scenario_count, perf_counter() - started)

    elapsed = perf_counter() - started
    if run_count != expected_run_count:
        raise RuntimeError(
            f"Run count {run_count} does not match expected count {expected_run_count}"
        )
    return StreamSummary(
        scenario_count=scenario_count,
        run_count=run_count,
        decision_count=decision_count,
        elapsed_seconds=elapsed,
        final_action_counts=dict(sorted(final_actions.items())),
        decision_action_counts=dict(sorted(decision_actions.items())),
        condition_counts=dict(sorted(conditions.items())),
        terminal_status_counts=dict(sorted(terminal_statuses.items())),
        table_statistics=writers.statistics,
    )
