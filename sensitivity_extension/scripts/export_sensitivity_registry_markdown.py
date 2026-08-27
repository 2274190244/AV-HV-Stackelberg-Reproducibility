#!/usr/bin/env python3
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'config/sensitivity/sensitivity_registry.json').read_text())
lines=['# Sensitivity Variant Registry','',f"Variants: {len(r['variants'])}; executions: {sum(len(v['execution_seeds']) for v in r['variants'])}.",'','| Variant | Group | Executions | Simulated conditions | Purpose |','|---|---|---:|---|---|']
for v in r['variants']:
 lines.append(f"| `{v['variant_id']}` | {v['group']} | {len(v['execution_seeds'])} | {', '.join(v['simulate_conditions'])} | {v['purpose']} |")
out=ROOT/'docs/sensitivity_variant_registry.md';out.write_text('\n'.join(lines)+'\n');print(out)
