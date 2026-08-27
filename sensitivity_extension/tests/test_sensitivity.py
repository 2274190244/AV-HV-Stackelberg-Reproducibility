from __future__ import annotations
import json,copy
from pathlib import Path
import numpy as np
from av_hv_sim.robustness import build_execution_config,interval_noise_scalar,observation_noise_key,perturb_interval_observation
from av_hv_sim.sensitivity import _write_atomic_json,build_scenarios,load_registry,public_resolved_config,resolve_variant_config
ROOT=Path(__file__).resolve().parents[1]
BASE=json.loads((ROOT/'config'/'frozen_config.json').read_text())
REG=load_registry(ROOT/'config'/'sensitivity'/'sensitivity_registry.json')
def get(i):return next(v for v in REG['variants'] if v['variant_id']==i)
def test_registry_counts():
 assert len(REG['variants'])==35 and sum(len(v['execution_seeds']) for v in REG['variants'])==71
def test_noise_deterministic():
 c=copy.deepcopy(BASE);c['_sensitivity_runtime']={'variant_id':'x','noise_seed':12,'observation_noise_std_mps2':.5}
 kwargs=dict(config=c,scenario_id='S',av_profile='a',true_hv_profile='aggressive',true_delay=.75,observation_interval=1)
 a=interval_noise_scalar(**kwargs)
 b=interval_noise_scalar(**kwargs)
 assert a==b
 assert perturb_interval_observation([0,1],**kwargs)==(.5+a,)

def test_noise_key_and_draw_ignore_call_order_and_unrelated_runtime_fields():
 c=copy.deepcopy(BASE);c['_sensitivity_runtime']={'variant_id':'x','noise_seed':12,'observation_noise_std_mps2':.5}
 kwargs=dict(config=c,scenario_id='S',av_profile='a',true_hv_profile='aggressive',true_delay=.75,observation_interval=2)
 key=observation_noise_key(**kwargs);draw=interval_noise_scalar(**kwargs)
 interval_noise_scalar(config=c,scenario_id='OTHER',av_profile='b',true_hv_profile='cautious',true_delay=1.5,observation_interval=5)
 c['_sensitivity_runtime'].update({'worker_id':99,'row_index':123,'output_path':'ignored'})
 assert observation_noise_key(**kwargs)==key
 assert interval_noise_scalar(**kwargs)==draw

def test_noise_key_changes_for_each_frozen_identity_component():
 c=copy.deepcopy(BASE);c['_sensitivity_runtime']={'variant_id':'x','noise_seed':12,'observation_noise_std_mps2':.5}
 base=dict(config=c,scenario_id='S',av_profile='a',true_hv_profile='aggressive',true_delay=.75,observation_interval=2)
 original=observation_noise_key(**base)
 for name,value in {'scenario_id':'T','av_profile':'b','true_hv_profile':'cautious','true_delay':1.25,'observation_interval':3}.items():
  changed={**base,name:value}
  assert observation_noise_key(**changed)!=original
 d=copy.deepcopy(c);d['_sensitivity_runtime']['variant_id']='y';assert observation_noise_key(**{**base,'config':d})!=original
 d=copy.deepcopy(c);d['_sensitivity_runtime']['noise_seed']=13;assert observation_noise_key(**{**base,'config':d})!=original

def test_resolved_runtime_declares_interval_noise_contract():
 c=resolve_variant_config(BASE,get('observation_noise_025'),noise_seed=1101)
 runtime=public_resolved_config(c)['sensitivity_runtime']
 assert runtime['observation_likelihood_mode']=='interval_mean'
 assert runtime['observation_aggregation']=='non_overlapping_interval_effective_hv_acceleration_mean'
 assert runtime['observation_draws_per_interval']==1
 assert runtime['observation_noise_key_version']=='interval-hv-mean-v1'
 assert runtime['deterministic_zero_sigma_draw']==0.0

def test_resolved_runtime_distinguishes_sequence_and_interval_mean_modes():
 sequence=public_resolved_config(resolve_variant_config(BASE,get('likelihood_025'),noise_seed=0))['sensitivity_runtime']
 control=public_resolved_config(resolve_variant_config(BASE,get('observation_interval_mean_control'),noise_seed=0))['sensitivity_runtime']
 assert sequence['observation_likelihood_mode']=='baseline_sequence_sse'
 assert sequence['observation_aggregation']=='non_overlapping_interval_effective_hv_acceleration_sequence'
 assert sequence['observation_draws_per_interval']==0
 assert control['observation_likelihood_mode']=='interval_mean'
 assert control['observation_noise_std_mps2']==0.0
 assert control['observation_draws_per_interval']==1

def test_positive_noise_rejects_sequence_sse_mode():
 variant=copy.deepcopy(get('observation_noise_025'))
 variant['observation_likelihood_mode']='baseline_sequence_sse'
 import pytest
 with pytest.raises(ValueError,match='Positive observation noise requires interval_mean'):
  resolve_variant_config(BASE,variant,noise_seed=1101)

def test_complete_marker_uses_atomic_replace(tmp_path,monkeypatch):
 calls=[]
 from av_hv_sim import sensitivity
 real_replace=sensitivity.os.replace
 def capture(source,target):
  calls.append((Path(source),Path(target)));real_replace(source,target)
 monkeypatch.setattr(sensitivity.os,'replace',capture)
 target=tmp_path/'complete.json';_write_atomic_json(target,{'status':'PASS'})
 assert json.loads(target.read_text())=={'status':'PASS'}
 assert calls==[(tmp_path/'complete.json.tmp',target)]
 assert not (tmp_path/'complete.json.tmp').exists()
def test_scenario_remap_and_counts():
 v=get('scenario_narrow');c=resolve_variant_config(BASE,v,noise_seed=0);s=build_scenarios(project_root=ROOT,config=c,variant=v)
 assert len(s)==500 and s[0].scenario_id=='SCN0001'
 v=get('bank_1000_augmented');c=resolve_variant_config(BASE,v,noise_seed=0);s=build_scenarios(project_root=ROOT,config=c,variant=v);assert len(s)==1000
def test_selective_bu_equals_full():
 from av_hv_sim.conditions import run_scenario_profile_block
 from av_hv_sim.solver import latent_states_from_config
 v=get('observation_noise_025');c=resolve_variant_config(BASE,v,noise_seed=1101);sc=build_scenarios(project_root=ROOT,config=c,variant=v)[0];st=latent_states_from_config(c)[0]
 full=run_scenario_profile_block(scenario=sc,av_profile='balanced',true_latent_states=(st,),config=c)
 sub=run_scenario_profile_block(scenario=sc,av_profile='balanced',true_latent_states=(st,),config=c,conditions=('BU',))
 assert sub[0]==next(x for x in full if x.key.information_condition=='BU')
 assert all(r.observation_audit is None for t in full if t.key.information_condition in {'CI','FB'} for r in t.belief_records)
 audits=[r.observation_audit for r in sub[0].belief_records if r.observation_audit is not None]
 assert audits and all(a.observed_interval_acceleration==a.true_interval_mean+a.noise_draw for a in audits)
 assert all(len(a.predicted_interval_accelerations)==9 for a in audits)

def test_observation_noise_does_not_modify_physics_before_posterior_use():
 from av_hv_sim.conditions import run_bu
 from av_hv_sim.solver import latent_states_from_config
 v=get('observation_noise_025');noisy=resolve_variant_config(BASE,v,noise_seed=1101)
 clean=resolve_variant_config(BASE,get('observation_interval_mean_control'),noise_seed=0)
 sc=build_scenarios(project_root=ROOT,config=noisy,variant=v)[0];st=latent_states_from_config(noisy)[0]
 noisy_trace=run_bu(sc,'balanced',st,noisy);clean_trace=run_bu(sc,'balanced',st,clean)
 boundary=float(noisy['timing']['decision_interval_s'])
 noisy_first=tuple(p for p in noisy_trace.trajectory if p.time<boundary-1e-12)
 clean_first=tuple(p for p in clean_trace.trajectory if p.time<boundary-1e-12)
 assert noisy_first==clean_first
 first_audit=next(r.observation_audit for r in noisy_trace.belief_records if r.observation_audit)
 physical_values=[p.hv_effective_acceleration for p in noisy_first if p.hv_effective_acceleration is not None]
 physical_mean=sum(physical_values)/len(physical_values)
 assert first_audit.true_interval_mean==physical_mean
 assert first_audit.observed_interval_acceleration==first_audit.true_interval_mean+first_audit.noise_draw
 assert all(r.observation_audit.noise_draw==0.0 for r in clean_trace.belief_records if r.observation_audit)

def test_zero_noise_interval_mean_control_records_one_mean_and_zero_draw():
 from av_hv_sim.conditions import run_bu
 from av_hv_sim.solver import latent_states_from_config
 v=get('observation_interval_mean_control');c=resolve_variant_config(BASE,v,noise_seed=0)
 sc=build_scenarios(project_root=ROOT,config=c,variant=v)[0];st=latent_states_from_config(c)[0]
 trace=run_bu(sc,'balanced',st,c)
 audits=[r.observation_audit for r in trace.belief_records if r.observation_audit]
 assert audits
 assert all(a.sigma==0.0 and a.noise_draw==0.0 for a in audits)
 assert all(a.observed_interval_acceleration==a.true_interval_mean for a in audits)
 assert all(len(a.predicted_interval_accelerations)==9 for a in audits)
def test_mismatch_execution_does_not_mutate_planner_and_is_used():
 from av_hv_sim.conditions import run_ol
 from av_hv_sim.solver import latent_states_from_config
 v=get('mismatch_adverse');c=resolve_variant_config(BASE,v,noise_seed=0)
 assert c['model']['hv_block_acceleration_mps2']==1.0 and c['_execution_config']['model']['hv_block_acceleration_mps2']==1.2
 sc=build_scenarios(project_root=ROOT,config=c,variant=v)[0];st=latent_states_from_config(c)[0]
 tr=run_ol(sc,'safety_oriented',st,c);vals=[p.hv_effective_acceleration for p in tr.trajectory if p.hv_effective_acceleration is not None and abs(p.hv_effective_acceleration)>1e-10]
 assert vals and np.allclose(vals,1.2)
