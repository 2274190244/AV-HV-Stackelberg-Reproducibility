"""Cross-variant descriptive analysis for the compact sensitivity database."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .analysis import matched_contrasts
from .sensitivity import execution_plan,load_registry
from .serialization import read_csv_auto
EVENT_METRICS=("merge_completed","final_deferral","margin_violation","critical_ttc","conflict")

def _read(path):return read_csv_auto(path,low_memory=False)
def _sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def _validated_execution_dir(root,v,seed):
 d=root/'data/sensitivity'/v['variant_id']/f'seed_{seed:04d}';complete=d/'complete.json'
 if not complete.is_file():raise RuntimeError(f'missing complete.json: {d}')
 meta=json.loads(complete.read_text(encoding='utf-8'))
 if meta.get('status')!='PASS' or meta.get('variant_id')!=v['variant_id'] or int(meta.get('execution_seed',-1))!=int(seed):raise RuntimeError(f'invalid execution metadata: {d}')
 for key,name in (('scenarios','scenarios.csv'),('game_instances','game_instances.csv.gz'),('decisions','decisions.csv.gz'),('beliefs_bu','beliefs_bu.csv.gz')):
  path=d/name;entry=meta.get('tables',{}).get(key,{})
  if not path.is_file() or entry.get('filename')!=name or entry.get('file_sha256')!=_sha(path):raise RuntimeError(f'unvalidated {key}: {d}')
 return d
def condition_summary(games,vid,seed):
 rows=[]
 for condition,g in games.groupby('information_condition',sort=False):
  row={'variant_id':vid,'execution_seed':seed,'information_condition':condition,'run_count':len(g)}
  for m in EVENT_METRICS:row[f'{m}_rate']=float(g[m].mean())
  row['prediction_error_any_rate']=float(g.prediction_error_any.mean())
  for a in ('A1','A2','A3'):row[f'final_action_{a}_rate']=float((g.final_av_action==a).mean())
  sg=g[g.av_profile=='safety_oriented'];row['safety_oriented_deferral_rate']=float(sg.final_deferral.mean()) if len(sg) else np.nan
  for m in ('min_margin_m','min_ttc_s','waiting_time_s','av_control_effort_m2_s3','hv_control_effort_m2_s3'):
   x=g[m].dropna().astype(float);row[f'{m}_n']=len(x);row[f'{m}_median']=x.median() if len(x) else np.nan;row[f'{m}_q05']=x.quantile(.05) if len(x) else np.nan;row[f'{m}_q95']=x.quantile(.95) if len(x) else np.nan
  rows.append(row)
 return pd.DataFrame(rows)
def matched_summary(games,vid,seed):
 r=matched_contrasts(games);r.insert(0,'execution_seed',seed);r.insert(0,'variant_id',vid)
 pivot=games.pivot(index=['scenario_id','av_profile','true_latent_state_id'],columns='information_condition',values='final_av_action')
 extra=[]
 for cid,treat,ref in (('BU_minus_FB','BU','FB'),('FB_minus_OL','FB','OL'),('CI_minus_BU','CI','BU')):
  p=pivot[[treat,ref]].dropna();changed=p[treat]!=p[ref]
  extra.append({'variant_id':vid,'execution_seed':seed,'contrast_id':cid,'metric':'final_action_changed','metric_type':'binary_change','preferred_direction':'diagnostic','pair_count':len(p),'treatment_mean':np.nan,'reference_mean':np.nan,'mean_difference':float(changed.mean()),'median_difference':np.nan,'difference_q05':np.nan,'difference_q95':np.nan,'improvement_count':int(changed.sum()),'deterioration_count':0,'tie_count':int((~changed).sum()),'denominator_rule':'complete matched final-action pairs','treatment_condition':treat,'reference_condition':ref,'interpretation':'Frequency of final-policy divergence'})
 return pd.concat([r,pd.DataFrame(extra)],ignore_index=True,sort=False)
def prediction_summary(decisions,vid,seed):
 rows=[]
 for condition,g in decisions.groupby('information_condition',sort=False):
  e=g[g.prediction_error.notna()]
  rows.append({'variant_id':vid,'execution_seed':seed,'information_condition':condition,'prediction_epoch_count':len(e),'epoch_prediction_error_rate':float(e.prediction_error.mean()) if len(e) else np.nan,'mean_decisions_per_run':float(g.groupby('run_id').size().mean())})
 return pd.DataFrame(rows)
def learning_summary(games,beliefs,vid,seed):
 bg=games[games.information_condition=='BU'][['run_id','true_hv_profile','true_delay_nominal_s','terminal_entropy_nats','update_opportunities','terminal_true_state_probability']].copy()
 if beliefs.empty:return pd.DataFrame()
 maxe=beliefs.groupby('run_id').decision_epoch.transform('max');t=beliefs[beliefs.decision_epoch==maxe].merge(bg,on='run_id',how='inner',validate='many_to_one')
 initial=beliefs[beliefs.decision_epoch==0][['run_id','latent_state_id','posterior_probability']].rename(columns={'posterior_probability':'initial_probability'})
 t=t.merge(initial,on=['run_id','latent_state_id'],how='left',validate='one_to_one')
 t['delay_match']=np.isclose(t.delay_nominal_s.astype(float),t.true_delay_nominal_s.astype(float),atol=1e-12,rtol=0);t['profile_match']=t.hv_profile==t.true_hv_profile
 joint=t[t.true_state==1].set_index('run_id').posterior_probability;joint0=t[t.true_state==1].set_index('run_id').initial_probability
 profile=t[t.profile_match].groupby('run_id').posterior_probability.sum();delay=t[t.delay_match].groupby('run_id').posterior_probability.sum()
 run=bg.set_index('run_id');run['terminal_joint_probability']=joint;run['initial_joint_probability']=joint0;run['joint_probability_gain']=joint-joint0;run['terminal_true_profile_probability']=profile;run['terminal_true_delay_probability']=delay
 initialrows=beliefs[beliefs.decision_epoch==0].copy();probability_column='prior_probability' if 'prior_probability' in initialrows.columns else 'posterior_probability';probability=initialrows[probability_column].astype(float);initialrows['entropy_term']=np.where(probability>0,-probability*np.log(probability),0.0);run['prior_entropy_nats']=initialrows.groupby('run_id').entropy_term.sum();run['entropy_reduction_nats']=run.prior_entropy_nats-run.terminal_entropy_nats
 rows=[]
 for label,g in (('all_BU_runs',run),('update_opportunity',run[run.update_opportunities>0])):
  row={'variant_id':vid,'execution_seed':seed,'reporting_set':label,'run_count':len(g),'prior_entropy_nats':float(g.prior_entropy_nats.median()) if len(g) else np.nan,'numbers_at_risk':int(g.update_opportunities.sum())}
  for m in ('terminal_joint_probability','joint_probability_gain','terminal_true_profile_probability','terminal_true_delay_probability','terminal_entropy_nats','entropy_reduction_nats'):
   row[f'{m}_mean']=float(g[m].mean()) if len(g) else np.nan;row[f'{m}_median']=float(g[m].median()) if len(g) else np.nan;row[f'{m}_q25']=float(g[m].quantile(.25)) if len(g) else np.nan;row[f'{m}_q75']=float(g[m].quantile(.75)) if len(g) else np.nan
  rows.append(row)
 return pd.DataFrame(rows)
def analyse_execution(d,vid,seed):
 games=_read(d/'game_instances.csv.gz');dec=_read(d/'decisions.csv.gz');bel=_read(d/'beliefs_bu.csv.gz')
 return {'condition':condition_summary(games,vid,seed),'matched':matched_summary(games,vid,seed),'prediction':prediction_summary(dec,vid,seed),'learning':learning_summary(games,bel,vid,seed)}
def aggregate(frame,keys):
 nums=[c for c in frame.select_dtypes(include=[np.number]).columns if c!='execution_seed']
 m=frame.melt(id_vars=[*keys,'execution_seed'],value_vars=nums,var_name='measure',value_name='value').dropna(subset=['value']);rows=[]
 for key,g in m.groupby([*keys,'measure'],dropna=False,sort=True):
  if not isinstance(key,tuple):key=(key,)
  row=dict(zip([*keys,'measure'],key,strict=True));x=g.value.astype(float);row.update(execution_count=g.execution_seed.nunique(),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75),minimum=x.min(),maximum=x.max(),mean=x.mean());rows.append(row)
 return pd.DataFrame(rows)
def core_table(c,m,l,p):
 rows=[]
 for vid,seed in c[['variant_id','execution_seed']].drop_duplicates().itertuples(index=False):
  cc=c[(c.variant_id==vid)&(c.execution_seed==seed)].set_index('information_condition');mm=m[(m.variant_id==vid)&(m.execution_seed==seed)];ll=l[(l.variant_id==vid)&(l.execution_seed==seed)&(l.reporting_set=='update_opportunity')];pp=p[(p.variant_id==vid)&(p.execution_seed==seed)].set_index('information_condition')
  def mv(cid,metric):
   z=mm[(mm.contrast_id==cid)&(mm.metric==metric)];return float(z.iloc[0].mean_difference) if len(z) else np.nan
  rows.append({'variant_id':vid,'execution_seed':seed,**{f'{x}_completion_rate':float(cc.loc[x,'merge_completed_rate']) for x in ('CI','OL','FB','BU')},'safety_oriented_deferral_rate':float(cc.loc['BU','safety_oriented_deferral_rate']),'FB_minus_OL_completion_pp':100*mv('FB_minus_OL','merge_completed'),'BU_minus_FB_completion_pp':100*mv('BU_minus_FB','merge_completed'),'CI_minus_BU_completion_pp':100*mv('CI_minus_BU','merge_completed'),'BU_minus_FB_action_change_rate':mv('BU_minus_FB','final_action_changed'),'FB_minus_OL_action_change_rate':mv('FB_minus_OL','final_action_changed'),'BU_epoch_prediction_error_rate':float(pp.loc['BU','epoch_prediction_error_rate']),'FB_epoch_prediction_error_rate':float(pp.loc['FB','epoch_prediction_error_rate']),'BU_joint_probability_gain':float(ll.iloc[0].joint_probability_gain_mean) if len(ll) else np.nan,'BU_true_profile_probability':float(ll.iloc[0].terminal_true_profile_probability_mean) if len(ll) else np.nan,'BU_true_delay_probability':float(ll.iloc[0].terminal_true_delay_probability_mean) if len(ll) else np.nan,'BU_entropy_reduction_nats':float(ll.iloc[0].entropy_reduction_nats_mean) if len(ll) else np.nan,'BU_margin_violation_rate':float(cc.loc['BU','margin_violation_rate']),'FB_margin_violation_rate':float(cc.loc['FB','margin_violation_rate'])})
 return pd.DataFrame(rows)
def analyse_all(root):
 root=Path(root);reg=load_registry(root/'config/sensitivity/sensitivity_registry.json');col={k:[] for k in ('condition','matched','prediction','learning')}
 games=_read(root/'data/baseline/game_instances.csv');dec=_read(root/'data/baseline/decisions.csv');bel=_read(root/'data/baseline/beliefs.csv');bel=bel[bel.run_id.str.endswith('__BU')]
 base={'condition':condition_summary(games,'baseline',0),'matched':matched_summary(games,'baseline',0),'prediction':prediction_summary(dec,'baseline',0),'learning':learning_summary(games,bel,'baseline',0)}
 for k in col:col[k].append(base[k])
 plan=list(execution_plan(reg))
 for v,seed in plan:
  d=_validated_execution_dir(root,v,seed);r=analyse_execution(d,v['variant_id'],seed)
  for k in col:col[k].append(r[k])
 out={k:pd.concat(x,ignore_index=True,sort=False) for k,x in col.items()};out['condition_stability']=aggregate(out['condition'],['variant_id','information_condition']);out['matched_stability']=aggregate(out['matched'],['variant_id','contrast_id','metric']);out['learning_stability']=aggregate(out['learning'],['variant_id','reporting_set']);out['prediction_stability']=aggregate(out['prediction'],['variant_id','information_condition']);out['core']=core_table(out['condition'],out['matched'],out['learning'],out['prediction']);return out
