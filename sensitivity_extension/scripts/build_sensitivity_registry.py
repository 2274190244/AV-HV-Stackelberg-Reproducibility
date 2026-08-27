#!/usr/bin/env python3
"""Build the fixed sensitivity/robustness registry and per-variant configurations."""
from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'config'/'sensitivity'
SEEDS=list(range(1101,1111))
BASE_BOUNDS={'v_a_initial_mps':[22.0,30.0],'closing_speed_initial_mps':[-3.0,3.0],'safety_margin_initial_m':[-15.0,15.0]}
SEMANTIC_LABELS={
 'num_dt_005':'integration_dt_005','bank_250_coverage':'scenario_bank_250','bank_1000_augmented':'scenario_bank_1000',
 'scenario_narrow':'scenario_range_narrow','scenario_challenging':'scenario_range_challenging',
 'transition_4s':'transition_duration_4','transition_8s':'transition_duration_8',
 'decision_025s':'decision_interval_025','decision_100s':'decision_interval_100',
 'prior_uniform':'prior_uniform','prior_neutral_040':'prior_neutral_concentration_040',
 'prior_neutral_080':'prior_neutral_concentration_080','prior_optimistic':'prior_optimistic_anchor',
 'prior_pessimistic':'prior_pessimistic_anchor','likelihood_025':'likelihood_sigma_025',
 'likelihood_10':'likelihood_sigma_100','safety_threshold_90':'safety_threshold_090',
 'safety_threshold_99':'safety_threshold_099','noexposure_90':'outside_exposure_score_090',
 'noexposure_75':'outside_exposure_score_075','av_safety_weight_50':'safety_profile_weight_050',
 'av_safety_weight_55':'safety_profile_weight_055','av_safety_weight_65':'safety_profile_weight_065',
 'mismatch_attenuated':'mismatch_attenuated','mismatch_amplified':'mismatch_amplified',
 'mismatch_adverse':'mismatch_adverse_asymmetric','joint_wait_75_threshold_90':'waiting_joint_s075_t090',
 'joint_wait_75_threshold_99':'waiting_joint_s075_t099','joint_wait_90_threshold_90':'waiting_joint_s090_t090',
 'joint_wait_90_threshold_99':'waiting_joint_s090_t099','observation_noise_025':'observation_noise_025',
 'observation_noise_050':'observation_noise_050','observation_noise_100':'observation_noise_100',
 'observation_interval_mean_control':'observation_interval_mean_control',
 'joint_noise050_mismatch_adverse':'observation_noise_050_plus_adverse_mismatch',
}

def scenario(mode='baseline_units',count=500,bank='baseline_lhs_500_seed_2026_v1',bounds=None,**extra):
 d={'mode':mode,'count':count,'bank_id':bank}
 if bounds is not None:d['bounds']=bounds
 d.update(extra);return d

def variant(ident,group,purpose,*,over=None,exec_over=None,noise=0.0,seeds=(0,),scn=None,conditions=('CI','OL','FB','BU'),reuse='baseline',observation_mode='baseline_sequence_sse'):
 return {'variant_id':ident,'group':group,'purpose':purpose,'scenario_spec':scn or scenario(),
 'config_overrides':over or {},'execution_model_overrides':exec_over or {},
 'observation_noise_std_mps2':float(noise),'observation_likelihood_mode':observation_mode,'execution_seeds':list(seeds),
 'simulate_conditions':list(conditions),'reuse_reference':reuse,'semantic_label':SEMANTIC_LABELS[ident]}

def prior(anchor,c):
 order=['cautious__0.75','cautious__1.25','cautious__1.50','moderate__0.75','moderate__1.25','moderate__1.50','aggressive__0.75','aggressive__1.25','aggressive__1.50']
 rest=(1-c)/8; return {'belief':{'prior_anchor_state_id':anchor,'prior_probabilities':[c if x==anchor else rest for x in order]}}

def main():
 v=[]
 v.append(variant('num_dt_005','numerical','Integration-grid convergence.',over={'timing':{'integration_step_s':0.05}}))
 v.append(variant('bank_250_coverage','numerical','Coverage-preserving smaller scenario bank.',scn=scenario('coverage_subset',250,'baseline_coverage_subset_250',scientific_values_source='authoritative_baseline_exact_copy')))
 v.append(variant('bank_1000_augmented','numerical','Augmented scenario-bank size check.',scn=scenario('augment_baseline',1000,'baseline_augmented_1000',augmentation_seed=3031,original_count=500,original_scientific_values_source='authoritative_baseline_exact_copy',added_scientific_values_source='lhs_seed_3031')))
 narrow={'v_a_initial_mps':[22.,30.],'closing_speed_initial_mps':[-2.,2.],'safety_margin_initial_m':[-10.,10.]}
 challenge={'v_a_initial_mps':[22.,30.],'closing_speed_initial_mps':[0.,4.],'safety_margin_initial_m':[-20.,5.]}
 v.append(variant('scenario_narrow','scenario','Matched remap to a narrower interaction range.',scn=scenario('remap_baseline_units',500,'matched_narrow_500',narrow)))
 v.append(variant('scenario_challenging','scenario','Matched remap to a closing and lower-margin interaction range.',scn=scenario('remap_baseline_units',500,'matched_challenging_500',challenge)))
 v.append(variant('transition_4s','timing','Shorter modelled transition exposure.',over={'timing':{'lateral_transition_s':4.0}}))
 v.append(variant('transition_8s','timing','Longer modelled transition exposure.',over={'timing':{'lateral_transition_s':8.0}}))
 v.append(variant('decision_025s','timing','Higher-frequency replanning.',over={'timing':{'decision_interval_s':0.25,'integration_step_s':0.05}}))
 v.append(variant('decision_100s','timing','Lower-frequency replanning.',over={'timing':{'decision_interval_s':1.0}}))
 v.append(variant('prior_uniform','belief','Non-informative joint prior.',over={'belief':{'prior_anchor_state_id':'moderate__1.25','prior_probabilities':[1/9]*9}},conditions=('OL','FB','BU')))
 v.append(variant('prior_neutral_040','belief','Weakly concentrated neutral prior.',over=prior('moderate__1.25',0.40),conditions=('OL','FB','BU')))
 v.append(variant('prior_neutral_080','belief','Strongly concentrated neutral prior.',over=prior('moderate__1.25',0.80),conditions=('OL','FB','BU')))
 v.append(variant('prior_optimistic','belief','Fixed cautious/short-delay prior anchor.',over=prior('cautious__0.75',0.60),conditions=('OL','FB','BU')))
 v.append(variant('prior_pessimistic','belief','Fixed aggressive/long-delay prior anchor.',over=prior('aggressive__1.50',0.60),conditions=('OL','FB','BU')))
 v.append(variant('likelihood_025','belief','Sharper acceleration likelihood.',over={'belief':{'likelihood_scale_mps2':0.25}},conditions=('BU',)))
 v.append(variant('likelihood_10','belief','Flatter acceleration likelihood.',over={'belief':{'likelihood_scale_mps2':1.0}},conditions=('BU',)))
 v.append(variant('safety_threshold_90','safety','Less conservative posterior safety screen.',over={'belief':{'safe_probability_threshold':0.90}},conditions=('OL','FB','BU')))
 v.append(variant('safety_threshold_99','safety','More conservative posterior safety screen.',over={'belief':{'safe_probability_threshold':0.99}},conditions=('OL','FB','BU')))
 v.append(variant('noexposure_90','waiting','Reduced outside-exposure safety score.',over={'utility':{'outside_exposure_safety_score':0.90}}))
 v.append(variant('noexposure_75','waiting','Stronger diagnostic reduction in outside-exposure safety score.',over={'utility':{'outside_exposure_safety_score':0.75}}))
 for level in (0.50,0.55,0.65):
  v.append(variant(f'av_safety_weight_{int(level*100):02d}','utility','Safety-profile weight diagnostic.',over={'av_profiles':{'safety_oriented':{'weights':{'safety':level,'efficiency':0.85-level,'control_cost':0.15}}}}))
 v.append(variant('mismatch_attenuated','mismatch','Executed HV commands are twenty per cent weaker.',exec_over={'hv_yield_acceleration_mps2':-1.6,'hv_block_acceleration_mps2':0.8}))
 v.append(variant('mismatch_amplified','mismatch','Executed HV commands are twenty per cent stronger.',exec_over={'hv_yield_acceleration_mps2':-2.4,'hv_block_acceleration_mps2':1.2}))
 v.append(variant('mismatch_adverse','mismatch','Yield is weaker while blocking is stronger than planned.',exec_over={'hv_yield_acceleration_mps2':-1.6,'hv_block_acceleration_mps2':1.2}))
 for score in (0.75,0.90):
  for threshold in (0.90,0.99):
   ident=f'joint_wait_{int(score*100):02d}_threshold_{int(threshold*100):02d}'
   v.append(variant(ident,'joint_waiting','Joint waiting-value and safety-screen stress test.',over={'utility':{'outside_exposure_safety_score':score},'belief':{'safe_probability_threshold':threshold}}))
 v.append(variant('observation_interval_mean_control','observation','Zero-noise interval-mean observation control.',conditions=('BU',),observation_mode='interval_mean'))
 for scale,label in ((0.25,'025'),(0.50,'050'),(1.00,'100')):
  v.append(variant(f'observation_noise_{label}','observation','Gaussian noise on the interval-mean acceleration observation.',noise=scale,seeds=SEEDS,conditions=('BU',),observation_mode='interval_mean'))
 v.append(variant('joint_noise050_mismatch_adverse','joint_robustness','Moderate interval-mean observation noise with adverse execution mismatch.',noise=0.50,seeds=SEEDS,conditions=('BU',),exec_over={'hv_yield_acceleration_mps2':-1.6,'hv_block_acceleration_mps2':1.2},reuse={'variant_id':'mismatch_adverse','execution_seed':0},observation_mode='interval_mean'))
 registry={'registry_version':'1.0','created_utc':'2026-08-06T15:43:29.139357+00:00',
 'baseline_reference':'data/baseline with config/frozen_config.json',
 'design':{'variant_count':len(v),'execution_count':sum(len(x['execution_seeds']) for x in v),'principle':'RQ-driven OFAT with two joint stress tests; full matched design and fixed stochastic seeds.'},'variants':v}
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'variants').mkdir(exist_ok=True)
 (OUT/'sensitivity_registry.json').write_text(json.dumps(registry,indent=2,sort_keys=True)+'\n')
 for item in v:(OUT/'variants'/f"{item['variant_id']}.json").write_text(json.dumps(item,indent=2,sort_keys=True)+'\n')
 print(f"wrote {len(v)} variants and {registry['design']['execution_count']} executions")
if __name__=='__main__':main()
