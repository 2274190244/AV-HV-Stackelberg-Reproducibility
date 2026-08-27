#!/usr/bin/env python3
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cells=[
 {'cell_type':'markdown','metadata':{},'source':['# Sensitivity and Robustness Workflow\n','This notebook is a readable entry point to the registered, resumable command-line workflow.\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['from pathlib import Path\n','ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()\n','ROOT\n']},
 {'cell_type':'markdown','metadata':{},'source':['## Inspect the registry\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['import json, pandas as pd\n','registry = json.loads((ROOT / "config/sensitivity/sensitivity_registry.json").read_text())\n','pd.DataFrame([{\"variant_id\": v[\"variant_id\"], \"group\": v[\"group\"], \"executions\": len(v[\"execution_seeds\"]), \"purpose\": v[\"purpose\"]} for v in registry[\"variants\"]])\n']},
 {'cell_type':'markdown','metadata':{},'source':['## Run and validate\n','The following commands are intentionally commented to avoid accidental multi-hour execution.\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['# !PYTHONPATH=src python scripts/run_sensitivity.py --workers 3\n','# !PYTHONPATH=src python scripts/validate_sensitivity.py\n','# !PYTHONPATH=src python scripts/analyze_sensitivity.py\n']},
 {'cell_type':'markdown','metadata':{},'source':['## Load generated summaries\n']},
 {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['tables = ROOT / "analysis/sensitivity/tables"\n','core = pd.read_csv(tables / "core_conclusion_stability.csv")\n','core.head()\n']}
]
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
out=ROOT/'notebooks/03_sensitivity_workflow.ipynb';out.write_text(json.dumps(nb,indent=1)+'\n');print(out)
