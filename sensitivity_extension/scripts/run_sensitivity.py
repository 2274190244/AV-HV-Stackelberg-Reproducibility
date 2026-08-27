#!/usr/bin/env python3
"""Run registered sensitivity executions with resume support."""
from __future__ import annotations
import argparse,json,os,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from av_hv_sim.sensitivity import execute_variant,execution_plan,load_registry

def args():
 p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,default=ROOT/'config'/'sensitivity'/'sensitivity_registry.json')
 p.add_argument('--variant',action='append',default=[]);p.add_argument('--group',action='append',default=[]);p.add_argument('--seed',action='append',type=int,default=[])
 p.add_argument('--workers',type=int,default=max(1,min(3,(os.cpu_count() or 2)-1)));p.add_argument('--overwrite',action='store_true');return p.parse_args()
def work(payload):
 v,seed,overwrite=payload;return execute_variant(project_root=ROOT,variant=v,noise_seed=seed,overwrite=overwrite)
def main():
 a=args();r=load_registry(a.registry);plan=execution_plan(r)
 if a.variant: plan=[x for x in plan if x[0]['variant_id'] in set(a.variant)]
 if a.group: plan=[x for x in plan if x[0]['group'] in set(a.group)]
 if a.seed: plan=[x for x in plan if x[1] in set(a.seed)]
 print(f'executions={len(plan)} workers={a.workers}',flush=True);fail=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(work,(v,s,a.overwrite)):(v['variant_id'],s) for v,s in plan}
  for i,f in enumerate(as_completed(futures),1):
   ident,seed=futures[f]
   try:
    m=f.result();print(f"[{i}/{len(plan)}] PASS {ident} seed={seed} runs={m['run_count']} simulated={m['simulated_run_count']} elapsed={m['elapsed_seconds']:.1f}s",flush=True)
   except Exception as e:
    fail.append((ident,seed,repr(e)));print(f'[{i}/{len(plan)}] FAIL {ident} seed={seed}: {e!r}',flush=True)
 if fail:
  (ROOT/'logs'/'sensitivity').mkdir(parents=True,exist_ok=True);(ROOT/'logs'/'sensitivity'/'failures.json').write_text(json.dumps(fail,indent=2)+'\n');return 1
 return 0
if __name__=='__main__':raise SystemExit(main())
