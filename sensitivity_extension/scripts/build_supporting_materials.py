#!/usr/bin/env python3
"""Build the single-file English reproducibility and technical appendix DOCX."""
from __future__ import annotations
import argparse,hashlib,json,platform,sys
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches,Pt
ROOT=Path(__file__).resolve().parents[1]
REQUIRED_SENSITIVITY_FIGURES = [
    'figure_s1_completion_deferral',
    'figure_s2_three_matched_contrasts',
    'figure_s3_noise_median_iqr',
    'figure_s4_four_mismatch_tests',
    'figure_s5_waiting_2x2',
    'figure_s6_belief_learning',
]

def args():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);return p.parse_args()
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def setup(doc):
 sec=doc.sections[0];sec.top_margin=Inches(.65);sec.bottom_margin=Inches(.65);sec.left_margin=Inches(.7);sec.right_margin=Inches(.7)
 styles=doc.styles
 styles['Normal'].font.name='Arial';styles['Normal'].font.size=Pt(9)
 for name,size in [('Title',22),('Heading 1',16),('Heading 2',13),('Heading 3',11)]:styles[name].font.name='Arial';styles[name].font.size=Pt(size)
 code=styles.add_style('Code Block',1);code.font.name='Courier New';code.font.size=Pt(6.5);code.paragraph_format.space_after=Pt(0);code.paragraph_format.line_spacing=1
 caption=styles['Caption'];caption.font.name='Arial';caption.font.size=Pt(8)
def add_title(doc):
 p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('AV–HV Lane-Changing Simulation\nReproducibility and Technical Appendix').bold=True;p.style='Title'
 p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run('Baseline, sensitivity analysis, robustness tests, source code, configurations and audit records')
 doc.add_paragraph('This supporting document is designed as the single-file technical appendix required by the submission platform. It contains the information and code needed to regenerate the project. Large row-level outputs are described by schema, count and checksum rather than reproduced as millions of printed rows.')
 doc.add_page_break()
def table(doc,headers,rows,font=7.5):
 t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=True
 for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h)
 trPr=t.rows[0]._tr.get_or_add_trPr();e=OxmlElement('w:tblHeader');e.set(qn('w:val'),'true');trPr.append(e)
 for row in rows:
  cells=t.add_row().cells
  for i,x in enumerate(row):cells[i].text='' if pd.isna(x) else str(x)
 for row in t.rows:
  for c in row.cells:
   c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
   for p in c.paragraphs:
    p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1
    for r in p.runs:r.font.size=Pt(font)
 return t
def add_code(doc,path,label=None):
 doc.add_heading(label or path.relative_to(ROOT).as_posix(),level=3)
 text=path.read_text(encoding='utf-8',errors='replace').replace('\t','    ')
 lines=text.splitlines()
 for i in range(0,len(lines),60):
  p=doc.add_paragraph(style='Code Block');p.add_run('\n'.join(lines[i:i+60]))
def add_figure(doc,path,caption):
 if path.exists():
  doc.add_picture(str(path),width=Inches(7.0));doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
  p=doc.add_paragraph(caption,style='Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
def file_inventory(base):
 rows=[]
 for p in sorted(base.rglob('*')):
  if p.is_file():
   try:
    if p.suffix=='.csv' or p.name.endswith('.csv.gz'):
     df=pd.read_csv(p,nrows=5,low_memory=False);cols=len(df.columns)
     if p.name.endswith('.gz'):
      import gzip
      with gzip.open(p,'rt',encoding='utf-8') as f:count=sum(1 for _ in f)-1
     else:
      with p.open(encoding='utf-8') as f:count=sum(1 for _ in f)-1
    else:count='';cols=''
   except Exception:count='';cols=''
   rows.append((p.relative_to(ROOT).as_posix(),p.stat().st_size,count,cols,sha(p)))
 return rows
def main():
 a=args();doc=Document();setup(doc);add_title(doc)
 doc.add_heading('1. Scope and reproducibility claim',level=1)
 doc.add_paragraph('The project implements a matched four-condition computational experiment: complete information (CI), open-loop commitment under incomplete information (OL), frozen-belief feedback (FB), and unilateral belief updating (BU). The frozen baseline contains 500 Latin-hypercube scenarios, three AV preference profiles, nine true HV profile-delay states and 54,000 run-level records. The sensitivity extension preserves this matched structure, adds registered deterministic and stochastic variants, and records exact seeds and resolved configurations.')
 doc.add_paragraph('Reproducibility is supported at four levels: computational environment, source and configuration identity, relational data schemas, and automated validation. The complete executable archive supplied separately during project development contains the row-level outputs. This DOCX is self-contained for the formal single-file submission and includes the reproduction-essential code and configuration text.')
 doc.add_heading('2. Software environment and execution order',level=1)
 req=(ROOT/'requirements.txt').read_text().splitlines();table(doc,['Component','Version or command'],[['Python',platform.python_version()],['Platform',platform.platform()],*[[x.split('==')[0],x] for x in req if x.strip() and not x.startswith('#')]])
 doc.add_paragraph('Recommended commands:',style=None)
 p=doc.add_paragraph(style='Code Block');p.add_run('python -m pip install -r requirements.txt\nPYTHONPATH=src pytest -q\nPYTHONPATH=src python scripts/run_baseline.py\nPYTHONPATH=src python scripts/validate_database.py\nPYTHONPATH=src python scripts/analyze_baseline.py\nPYTHONPATH=src python scripts/run_sensitivity.py --workers 3\nPYTHONPATH=src python scripts/validate_sensitivity.py\nPYTHONPATH=src python scripts/analyze_sensitivity.py')
 doc.add_heading('3. Project structure and observational units',level=1)
 rows=[['data/baseline','Frozen six-table scientific database, including full trajectories and policy-pair audit records.'],['config/sensitivity','Machine-readable registry and one JSON file per variant.'],['data/sensitivity','Compact scenario, run, decision and BU-belief records per execution.'],['analysis/tables and analysis/figures','Baseline result tables and figures.'],['analysis/sensitivity','Cross-variant result tables, figures and generated summaries.'],['src/av_hv_sim','Simulation, belief, validation and analysis modules.'],['scripts','Command-line entry points and document builders.'],['logs','Validation and execution audit records.'],['metadata','Dictionaries, manifests, hashes and production metadata.']];table(doc,['Path','Role'],rows)
 doc.add_heading('4. Frozen baseline database',level=1)
 inv=file_inventory(ROOT/'data/baseline');table(doc,['File','Bytes','Rows','Columns','SHA-256'],inv,font=6.5)
 doc.add_paragraph('The baseline run-level key is scenario_id × AV profile × true latent state × information condition. Decision and belief tables use run_id and decision epoch; trajectories use run_id and numerical time step; policy-pair records use run, decision epoch, candidate plan, latent state and follower response.')
 doc.add_heading('5. Baseline analysis outputs',level=1)
 tinv=file_inventory(ROOT/'analysis/tables');table(doc,['File','Bytes','Rows','Columns','SHA-256'],tinv,font=6.5)
 for i,p in enumerate(sorted((ROOT/'analysis/figures').glob('*.png')),1):add_figure(doc,p,f'Baseline analysis figure {i}: {p.stem.replace("_"," ")}.')
 doc.add_heading('6. Sensitivity and robustness registry',level=1)
 reg=json.loads((ROOT/'config/sensitivity/sensitivity_registry.json').read_text());rrows=[]
 for v in reg['variants']:
  rrows.append([v['variant_id'],v['group'],len(v['execution_seeds']),', '.join(v['simulate_conditions']),v['observation_noise_std_mps2'],v['purpose']])
 table(doc,['Variant','Group','Executions','Simulated conditions','Noise SD','Purpose'],rrows,font=6.5)
 doc.add_paragraph('All deterministic variants use the registered matched bank once. Observation-noise and joint noise–mismatch variants use seeds 1101–1110. Scenario-range variants preserve the baseline Latin-hypercube unit coordinates and scenario identifiers. The challenging remap uses closing speed [0, 4] m/s and safety margin [−20, 5] m. Exact condition reuse is permitted only when a parameter cannot affect the reused condition, and the validator compares reused records field-for-field with the declared reference.')
 doc.add_heading('7. Sensitivity execution inventory and results',level=1)
 status=ROOT/'logs/sensitivity/execution_status.csv'
 if status.exists():
  f=pd.read_csv(status);table(doc,list(f.columns),f.values.tolist(),font=6.5)
 else:doc.add_paragraph('Execution status is generated after all registered runs complete.')
 core=ROOT/'analysis/sensitivity/tables/core_conclusion_stability.csv'
 if core.exists():
  f=pd.read_csv(core);cols=['variant_id','execution_seed','CI_completion_rate','FB_completion_rate','BU_completion_rate','FB_minus_OL_completion_pp','BU_minus_FB_completion_pp','CI_minus_BU_completion_pp','BU_epoch_prediction_error_rate','BU_joint_probability_gain'];table(doc,cols,f[cols].values.tolist(),font=6.2)
 for stem in REQUIRED_SENSITIVITY_FIGURES:
  p=ROOT/'analysis/sensitivity/figures'/f'{stem}.png'
  if not p.is_file():raise FileNotFoundError(p)
  add_figure(doc,p,f'Sensitivity analysis: {p.stem.replace("_"," ")}.')
 doc.add_heading('8. Data dictionary, validation and audit trail',level=1)
 dictionary=pd.read_csv(ROOT/'metadata/dictionary.csv');table(doc,list(dictionary.columns),dictionary.values.tolist(),font=6.2)
 for path in [ROOT/'logs/baseline_validation_report.md',ROOT/'logs/sensitivity/validation_report.md',ROOT/'logs/sensitivity/execution_report.md']:
  if path.exists():doc.add_heading(path.name,level=2);doc.add_paragraph(path.read_text())
 for path in [ROOT/'metadata/run_metadata.json',ROOT/'analysis/analysis_manifest.json',ROOT/'metadata/sensitivity_manifest.json']:
  if path.exists():add_code(doc,path)
 doc.add_heading('9. Complete configurations and schemas',level=1)
 for path in [ROOT/'requirements.txt',ROOT/'config/frozen_config.json',ROOT/'config/config.schema.json',ROOT/'config/sensitivity/sensitivity_registry.json',ROOT/'config/sensitivity/sensitivity_registry.schema.json']:
  add_code(doc,path)
 doc.add_heading('10. Reproduction-essential source code',level=1)
 core_files=['models.py','dynamics.py','policies.py','utilities.py','solver.py','beliefs.py','conditions.py','outcomes.py','scenario_design.py','config.py','validation.py','writers.py','analysis.py','robustness.py','sensitivity.py','sensitivity_analysis.py']
 for name in core_files:add_code(doc,ROOT/'src/av_hv_sim'/name)
 doc.add_heading('11. Command-line entry points',level=1)
 for name in ['run_baseline.py','validate_database.py','analyze_baseline.py','build_sensitivity_registry.py','run_sensitivity.py','validate_sensitivity.py','analyze_sensitivity.py','build_execution_report.py','build_sensitivity_manifest.py']:
  add_code(doc,ROOT/'scripts'/name)
 doc.add_heading('12. Sensitivity-specific automated tests',level=1);add_code(doc,ROOT/'tests/test_sensitivity.py')
 doc.add_heading('13. Regenerating omitted large tables',level=1)
 doc.add_paragraph('The baseline archive retains complete trajectories and candidate policy-pair tables. To avoid duplicating many gigabytes across sensitivity variants, the compact extension stores the sufficient run, decision and BU-belief records used in the reported analysis. Any variant can be rerun with the resolved configuration and seed while replacing the compact writer with DatabaseWriters, which writes trajectories and policy_pairs through the same RunTrace object. No inference in the sensitivity summary depends on an unrecorded manually edited value.')
 doc.add_heading('14. Final file identity',level=1)
 if (ROOT/'metadata/sensitivity_manifest.json').exists():
  m=json.loads((ROOT/'metadata/sensitivity_manifest.json').read_text());table(doc,['Path','Bytes','SHA-256'],[[x['path'],x['bytes'],x['sha256']] for x in m['files']],font=6.0)
 a.output.parent.mkdir(parents=True,exist_ok=True);doc.save(a.output);print(a.output)
if __name__=='__main__':main()
