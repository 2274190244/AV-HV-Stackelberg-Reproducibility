from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks"


def _base_notebook(title: str, introduction: str) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n{introduction}"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import sys\n"
            "\n"
            "ROOT = Path.cwd().resolve()\n"
            "if not (ROOT / 'config').is_dir():\n"
            "    ROOT = ROOT.parent\n"
            "sys.path.insert(0, str(ROOT / 'src'))\n"
            "DATA = ROOT / 'data' / 'baseline'\n"
            "CONFIG = ROOT / 'config' / 'frozen_config.json'\n"
            "ROOT"
        ),
    ]
    return notebook


def create_validation_notebook() -> nbf.NotebookNode:
    notebook = _base_notebook(
        "Baseline Database Validation",
        "This notebook verifies the frozen relational database before any substantive analysis. "
        "A failed check should be resolved before Chapter 5 tables or figures are generated.",
    )
    notebook["cells"].extend(
        [
            nbf.v4.new_code_cell(
                "import json\n"
                "import pandas as pd\n"
                "from av_hv_sim.config import load_config\n"
                "from av_hv_sim.validation import validate_database_directory\n"
                "\n"
                "config = load_config(CONFIG)\n"
                "report = validate_database_directory(DATA, config)\n"
                "pd.DataFrame(report.as_dict()['checks'])"
            ),
            nbf.v4.new_code_cell(
                "assert report.passed, 'Database validation failed'\n"
                "manifest = json.loads((ROOT / 'metadata' / 'manifest.json').read_text(encoding='utf-8'))\n"
                "manifest['config_sha256'], manifest['source_tree_sha256']"
            ),
            nbf.v4.new_code_cell(
                "specs = config['output_tables']\n"
                "scenarios = pd.read_csv(DATA / specs['scenarios']['filename'])\n"
                "games = pd.read_csv(DATA / specs['game_instances']['filename'])\n"
                "decisions = pd.read_csv(DATA / specs['decisions']['filename'])\n"
                "beliefs = pd.read_csv(DATA / specs['beliefs']['filename'])\n"
                "pd.Series({\n"
                "    'scenarios': len(scenarios),\n"
                "    'game_instances': len(games),\n"
                "    'decisions': len(decisions),\n"
                "    'beliefs': len(beliefs),\n"
                "})"
            ),
            nbf.v4.new_markdown_cell(
                "The two compressed audit tables are validated in chunks by the validation function. "
                "Load them only when trajectory-level or candidate-level diagnostics are required."
            ),
        ]
    )
    return notebook


def create_results_notebook() -> nbf.NotebookNode:
    notebook = _base_notebook(
        "Chapter 5 Results Workflow",
        "This notebook follows the frozen descriptive and matched analysis. "
        "It adds follower-response support, policy sequences, action-transition matrices, "
        "belief trajectories, efficiency/control outcomes, and deterministic matched cases. "
        "It deliberately reports no p-values and does not run sensitivity or robustness variants.",
    )
    notebook["cells"].extend(
        [
            nbf.v4.new_code_cell(
                "import pandas as pd\n"
                "from av_hv_sim.analysis import (\n"
                "    action_distribution, belief_trajectory_summary, condition_summary,\n"
                "    decision_sequence_patterns, efficiency_control_summary,\n"
                "    final_action_transitions, hv_response_distribution, learning_summary,\n"
                "    matched_contrasts, select_matched_case_examples,\n"
                ")\n"
                "from av_hv_sim.config import load_config\n"
                "\n"
                "config = load_config(CONFIG)\n"
                "specs = config['output_tables']\n"
                "games = pd.read_csv(DATA / specs['game_instances']['filename'])\n"
                "decisions = pd.read_csv(DATA / specs['decisions']['filename'])\n"
                "scenarios = pd.read_csv(DATA / specs['scenarios']['filename'])\n"
                "games.shape, decisions.shape"
            ),
            nbf.v4.new_markdown_cell(
                "## 1. Overall condition outcomes\n\n"
                "Use explicit denominators, especially for prediction error and exposure-dependent safety measures. "
                "Lower-tail quantiles are retained for safety outcomes."
            ),
            nbf.v4.new_code_cell("condition_summary(games)"),
            nbf.v4.new_markdown_cell(
                "## 2. AV decisions and realised HV responses\n\n"
                "Report A1/A2/A3 and H1/H2/H3 separately. The HV-response table retains zero-support categories "
                "and is fully stratified by condition, AV profile, true HV profile, and delay."
            ),
            nbf.v4.new_code_cell(
                "av_actions = action_distribution(games)\n"
                "hv_responses = hv_response_distribution(games, response_order=config['hv_actions']['order'])\n"
                "av_actions.head(), hv_responses.head()"
            ),
            nbf.v4.new_markdown_cell(
                "## 3. Matched contrasts and final-action transitions\n\n"
                "`BU - FB` is the total within-model consequence of enabling posterior revision, `FB - OL` is the "
                "total consequence of feedback and repeated re-solving, and `CI - BU` is the residual information gap. "
                "After a first policy divergence, later physical states may also diverge."
            ),
            nbf.v4.new_code_cell(
                "contrasts = matched_contrasts(games)\n"
                "transitions = final_action_transitions(games)\n"
                "contrasts[['contrast_id', 'metric', 'pair_count', 'mean_difference', "
                "'median_difference', 'improvement_count', 'deterioration_count', 'tie_count']]"
            ),
            nbf.v4.new_code_cell(
                "transitions[(transitions['aggregation'] == 'overall') & (transitions['changed'] == 1)]"
            ),
            nbf.v4.new_markdown_cell(
                "## 4. BU policy-sequence patterns\n\n"
                "Final actions alone do not show repeated waiting, trigger acceleration, or a switch from A3 to A1/A2."
            ),
            nbf.v4.new_code_cell(
                "sequences = decision_sequence_patterns(games, decisions, condition='BU')\n"
                "sequences[sequences['aggregation'] == 'overall'].sort_values('count', ascending=False)"
            ),
            nbf.v4.new_markdown_cell(
                "## 5. Belief trajectories\n\n"
                "The generated table reports joint true-state probability, true-profile and true-delay marginal posterior, "
                "entropy, changes from the initial prior, number at risk, and epoch-level prediction error. "
                "Use the generated table rather than loading all belief rows manually unless an additional audit is required."
            ),
            nbf.v4.new_code_cell(
                "analysis_tables = ROOT / 'analysis' / 'tables'\n"
                "belief_trajectories = pd.read_csv(analysis_tables / 'bu_belief_trajectories.csv')\n"
                "belief_trajectories[(belief_trajectories['aggregation'] == 'overall') & "
                "(belief_trajectories['snapshot_type'] == 'executable_premerge')]"
            ),
            nbf.v4.new_markdown_cell(
                "## 6. Efficiency and control outcomes\n\n"
                "Initiation time, completion time, waiting time, temporary waits, AV speed change, and AV/HV control effort "
                "are reported with their own denominators. Non-zero effort rates are included because all-run medians can be zero."
            ),
            nbf.v4.new_code_cell("efficiency_control_summary(games)"),
            nbf.v4.new_markdown_cell(
                "## 7. Deterministic matched case examples\n\n"
                "The three cases are selected by fixed rules: learning without a final-action change, BU avoidance of an FB "
                "margin violation, and an FB/OL policy divergence with the largest observed margin improvement."
            ),
            nbf.v4.new_code_cell("select_matched_case_examples(games, scenarios, decisions)"),
            nbf.v4.new_markdown_cell(
                "## 8. Generate all submission tables and figures\n\n"
                "Run the command below from the project root. It writes twelve CSV tables and nine PNG/PDF figure pairs."
            ),
            nbf.v4.new_code_cell(
                "import subprocess\n"
                "subprocess.run([sys.executable, str(ROOT / 'scripts' / 'analyze_baseline.py')], check=True)"
            ),
        ]
    )
    return notebook


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    nbf.write(create_validation_notebook(), OUTPUT / "01_database_validation.ipynb")
    nbf.write(create_results_notebook(), OUTPUT / "02_results_workflow.ipynb")
    print(f"Notebooks written to {OUTPUT}")


if __name__ == "__main__":
    main()
