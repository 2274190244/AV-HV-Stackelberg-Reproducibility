#!/usr/bin/env python3
"""Validate every registered compact sensitivity execution and exact reuse contract."""
from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from av_hv_sim.identity import sha256_file
from av_hv_sim.sensitivity import execution_plan,load_registry,SENSITIVITY_TABLES
from av_hv_sim.serialization import read_csv_auto, resolve_csv_path

def reference_frame(ref,table):
 if ref in (None,'baseline'):
  name={'game_instances':'game_instances.csv','decisions':'decisions.csv'}[table]
  return pd.read_csv(ROOT/'data/baseline'/name,low_memory=False)
 d=ROOT/'data/sensitivity'/ref['variant_id']/f"seed_{int(ref['execution_seed']):04d}"
 return pd.read_csv(d/SENSITIVITY_TABLES[table],low_memory=False).drop(columns=['variant_id','execution_seed'])
def validate_one(v,seed):
 d=ROOT/'data/sensitivity'/v['variant_id']/f'seed_{seed:04d}';errors=[];complete=d/'complete.json'
 if not complete.exists():return False,['missing complete.json']
 meta=json.loads(complete.read_text());count=int(v['scenario_spec']['count']);expected=count*108
 try:
  sc=pd.read_csv(d/'scenarios.csv');g=pd.read_csv(d/'game_instances.csv.gz',low_memory=False);dec=pd.read_csv(d/'decisions.csv.gz',low_memory=False);bel=pd.read_csv(d/'beliefs_bu.csv.gz',low_memory=False)
 except Exception as e:return False,[f'unreadable table: {e!r}']
 if len(sc)!=count:errors.append(f'scenario rows {len(sc)} != {count}')
 if len(g)!=expected:errors.append(f'game rows {len(g)} != {expected}')
 if g[['scenario_id','av_profile','true_latent_state_id','information_condition']].duplicated().any():errors.append('duplicate matched game key')
 expected_condition=count*27
 for condition in ('CI','OL','FB','BU'):
  if int((g.information_condition==condition).sum())!=expected_condition:errors.append(f'{condition} count mismatch')
 # beliefs_bu.csv is BU-only by construction; the condition is encoded in the run_id suffix ('...__BU')
 if not all(str(r).rsplit('__',1)[-1]=='BU' for r in bel.run_id):errors.append('belief table contains non-BU rows')
 if not set(bel.run_id).issubset(set(g.loc[g.information_condition=='BU','run_id'])):errors.append('belief run foreign key failure')
 if set(g.variant_id.astype(str))!={v['variant_id']} or set(g.execution_seed.astype(int))!={seed}:errors.append('execution identity columns mismatch')
 for name,path in SENSITIVITY_TABLES.items():
  p=d/path
  if not p.exists():errors.append(f'missing {path}')
  elif name in meta.get('tables',{}) and meta['tables'][name].get('file_sha256')!=sha256_file(p):errors.append(f'{path} SHA-256 mismatch')
 reused=[x for x in ('CI','OL','FB','BU') if x not in v['simulate_conditions']]
 if reused:
  for table,frame in (('game_instances',g),('decisions',dec)):
   # reference rows must match exactly the reused-condition run_ids present in this execution.
   # use run_id membership (works for both tables; decisions has no scenario_id column).
   got=frame[frame.information_condition.isin(reused)].drop(columns=['variant_id','execution_seed'],errors='ignore').copy()
   ref=reference_frame(v.get('reuse_reference','baseline'),table)
   ref=ref.drop(columns=['variant_id','execution_seed'],errors='ignore')
   ref=ref[ref.run_id.isin(set(got.run_id))].copy()
   keys=['run_id'] if table=='game_instances' else ['run_id','decision_epoch']
   ref=ref.sort_values(keys,kind='mergesort').reset_index(drop=True);got=got.sort_values(keys,kind='mergesort').reset_index(drop=True)
   if list(ref.columns)!=list(got.columns) or not ref.equals(got):errors.append(f'{table} reused fields differ from reference')
 return not errors,errors

def main():
 reg=load_registry(ROOT/'config/sensitivity/sensitivity_registry.json');rows=[];lines=['# Sensitivity and Robustness Validation Report','']
 for v,seed in execution_plan(reg):
  ok,errors=validate_one(v,seed);rows.append({'variant_id':v['variant_id'],'execution_seed':seed,'status':'PASS' if ok else 'FAIL','message':'; '.join(errors)})
  d=ROOT/'data/sensitivity'/v['variant_id']/f'seed_{seed:04d}'
  (d/'validation_report.json').write_text(json.dumps({'variant_id':v['variant_id'],'execution_seed':seed,'status':'PASS' if ok else 'FAIL','errors':errors},indent=2)+'\n')
 overall=all(r['status']=='PASS' for r in rows);lines.insert(2,f"**Overall status:** {'PASS' if overall else 'FAIL'}");lines+=['',f'Executions checked: {len(rows)}','']+[f"- `{r['variant_id']}` seed `{r['execution_seed']}`: **{r['status']}**"+(f" - {r['message']}" if r['message'] else '') for r in rows]
 out=ROOT/'logs/sensitivity';out.mkdir(parents=True,exist_ok=True);(out/'validation_report.md').write_text('\n'.join(lines)+'\n');pd.DataFrame(rows).to_csv(ROOT/'analysis/sensitivity/tables/validation_summary.csv',index=False)
 print(out/'validation_report.md');return 0 if overall else 1
if __name__=='__main__':raise SystemExit(main())
