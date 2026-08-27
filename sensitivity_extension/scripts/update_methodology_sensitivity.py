#!/usr/bin/env python3
"""Align Section 4.8, Table A2 and Appendix D with the executed registry."""
from __future__ import annotations
import argparse
from pathlib import Path
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]

def parse_args():
 parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);return parser.parse_args()

def para(doc,text):
 for p in doc.paragraphs:
  if p.text.strip()==text:return p
 raise ValueError(text)
def remove_between(start,end):
 node=start._p.getnext()
 while node is not None and node is not end._p:
  nxt=node.getnext();node.getparent().remove(node);node=nxt
def insert_p_before(doc,anchor,text='',style='Normal'):
 p=doc.add_paragraph(text,style=style);anchor._p.addprevious(p._p);return p
def set_repeat_header(row):
 trPr=row._tr.get_or_add_trPr();e=OxmlElement('w:tblHeader');e.set(qn('w:val'),'true');trPr.append(e)
def insert_table_before(doc,anchor,headers,rows,widths=None):
 t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=True
 for i,h in enumerate(headers):t.rows[0].cells[i].text=h
 set_repeat_header(t.rows[0])
 for row in rows:
  cells=t.add_row().cells
  for i,x in enumerate(row):cells[i].text=str(x)
 for row in t.rows:
  for cell in row.cells:
   cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
   for p in cell.paragraphs:
    p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1
    for r in p.runs:r.font.size=Pt(8)
 anchor._p.addprevious(t._tbl);return t

def update_table_a2(doc):
 table=doc.tables[4]
 replacements={
  'Integration step':'Repeated at 0.05 s for numerical convergence.',
  'Baseline scenario-bank size':'Coverage-preserving 250-scenario and augmented 1,000-scenario banks.',
  'Initial closing-speed range':'Matched narrow [−2, 2] m/s and challenging [0, 4] m/s ranges.',
  'Initial safety-margin range':'Matched narrow [−10, 10] m and challenging [−20, 5] m ranges.',
  'Safety-score upper bound':'Held fixed at 30 m in the final registry.',
  'Outside-exposure safety score':'0.90 and 0.75 tested, including a 2 × 2 joint test with the posterior safety threshold.',
  'Minimum completed-merge efficiency':'Held fixed at 0.30 in the final registry.',
  'HV final-speed normalisation bounds':'Held fixed at [−4, +2] m/s in the final registry.',
  'HV positional normalisation bounds':'Held fixed at [−30, 30] m in the final registry.',
  'Decision/replanning interval':'0.25 and 1.00 s tested; the 0.25 s variant uses a 0.05 s integration step.',
  'Common incomplete-information prior':'Uniform, concentrations 0.40 and 0.80, and fixed optimistic and pessimistic anchors tested.',
  'Acceleration-likelihood scale':'0.25 and 1.00 m/s² tested; observation-noise robustness is specified separately in Appendix D.',
  'Posterior safety-probability threshold':'0.90 and 0.99 tested, including the joint waiting-dominance check.'}
 for row in table.rows[1:]:
  key=' '.join(row.cells[1].text.split())
  for target,text in replacements.items():
   if target.lower() in key.lower():row.cells[4].text=text;break

def main():
 args=parse_args();source=args.source.resolve();output=args.output.resolve()
 if not source.is_file():raise FileNotFoundError(source)
 output.parent.mkdir(parents=True,exist_ok=True)
 doc=Document(source)
 h=para(doc,'4.8 Verification, Sensitivity and Reproducibility');ref=para(doc,'Reference');remove_between(h,ref)
 text=("Implementation checks verify the vehicle dynamics, response-delay timing, posterior normalisation, information-condition rules and commitment boundary (Appendix C). The frozen baseline is supplemented by matched one-factor-at-a-time checks of scenario range, numerical resolution, transition and decision timing, prior specification, likelihood scale, posterior safety screening, waiting valuation and the safety-oriented utility profile. Observation robustness adds three interval-level acceleration-noise scales over ten fixed seeds, while planner–execution mismatch changes realised HV command magnitudes without changing the planner model. Two joint stress tests combine moderate observation noise with adverse execution mismatch and outside-exposure scoring with the posterior safety threshold. Scenario remapping preserves the baseline Latin-hypercube coordinates and identifiers; invariant condition records are reused exactly and verified against their declared reference. Appendix D reports the complete registry and reporting rules, while Appendix E records the computational environment and reproducibility files. External validation remains necessary before interpreting model-implied outcomes as real-road risk estimates.")
 insert_p_before(doc,ref,text,'Normal')
 update_table_a2(doc)
 try:
  hd=para(doc,'Appendix D. Detailed Robustness Design')
 except ValueError:
  hd=para(doc,'Appendix D. Sensitivity and Robustness Design')
 he=para(doc,'Appendix E. Computational Environment and Reproducibility Files');remove_between(hd,he);hd.text='Appendix D. Sensitivity and Robustness Design'
 insert_p_before(doc,he,'D.1 Design principles and classification','Heading 2')
 insert_p_before(doc,he,'The final registry is fixed before the sensitivity results are interpreted. The baseline configuration and baseline database remain unchanged. One-factor-at-a-time variants isolate the dependence of the three primary contrasts on a single modelling choice, while two joint tests examine mechanisms expected to interact. Deterministic variants retain the matched AV-profile × true-state × information-condition design. Random observation variants use the same physical scenarios and ten fixed seeds. Frequencies remain model-implied proportions in the designed scenario space, so population significance tests are not used.','Normal')
 insert_table_before(doc,he,['Layer','Included checks','Role'],[
  ['Numerical and design','Integration step; scenario-bank size; matched scenario-range remapping','Checks discretisation, finite design coverage and state-space dependence.'],
  ['Substantive sensitivity','Transition duration; decision interval; prior; likelihood; safety threshold; waiting value; safety-profile weights','Tests whether the baseline interpretation depends on decision-relevant experimental choices.'],
  ['Model robustness','Observation noise; planner–execution mismatch','Tests imperfect observation and an internally mismatched execution model.'],
  ['Joint stress tests','Noise × adverse mismatch; outside-exposure score × safety threshold','Tests two theoretically linked parameter pairs beyond OFAT.']])
 insert_p_before(doc,he,'D.2 Scenario and numerical checks','Heading 2')
 insert_table_before(doc,he,['Variant','Baseline','Alternative','Matching rule'],[
  ['Integration step','0.10 s','0.05 s','Same 500 scenarios and factors; delay quantisation is recomputed on the finer grid.'],
  ['Scenario-bank size','500','Coverage-preserving 250; baseline-preserving augmented 1,000','The 250 bank is selected by a deterministic farthest-point rule; the 1,000 bank retains all baseline scenarios and adds 500 seeded Latin-hypercube points.'],
  ['Narrow range','Margin [−15, 15] m; closing speed [−3, 3] m/s','Margin [−10, 10] m; closing speed [−2, 2] m/s','The baseline Latin-hypercube unit coordinates and scenario identifiers are retained and remapped.'],
  ['Challenging range','Same baseline bounds','Margin [−20, 5] m; closing speed [0, 4] m/s','The same remapping rule is used; the closing-speed upper bound remains compatible with the 33.3 m/s speed cap.']])
 insert_p_before(doc,he,'D.3 Timing, prior and likelihood sensitivity','Heading 2')
 insert_table_before(doc,he,['Dimension','Baseline','Alternatives','Primary diagnostic'],[
  ['Transition duration','6.7 s','4.0 and 8.0 s','Completion, minimum margin and primary matched contrasts.'],
  ['Decision interval','0.50 s','0.25 and 1.00 s','Policy revision, FB–OL and BU–FB changes.'],
  ['Prior','0.60 on moderate/1.25 s; 0.05 elsewhere','Uniform; neutral concentration 0.40 and 0.80; cautious/0.75 s and aggressive/1.50 s anchors at 0.60','Completion, prediction error, posterior gain and remaining CI–BU gap.'],
  ['Likelihood scale','0.50 m/s²','0.25 and 1.00 m/s²','Joint/profile/delay learning and decision translation.']])
 insert_p_before(doc,he,'D.4 Safety screening and waiting-dominance diagnostics','Heading 2')
 insert_table_before(doc,he,['Dimension','Baseline','Alternatives','Purpose'],[
  ['Posterior-safe probability','0.95','0.90 and 0.99','Tests conservative feasibility screening.'],
  ['Outside-exposure safety score','1.00','0.90 and 0.75','Diagnoses whether non-initiation is mechanically favoured.'],
  ['Safety-oriented AV weight','Safety 0.60; efficiency 0.25; control 0.15','Safety 0.50, 0.55 and 0.65; control fixed at 0.15 and efficiency set to 0.85 minus safety','Locates whether complete deferral depends on a narrow preference boundary.'],
  ['Joint waiting test','Baseline pair','Outside-exposure score {0.75, 0.90} × threshold {0.90, 0.99}','Separates waiting valuation from probability-based feasibility and checks their interaction.']])
 insert_p_before(doc,he,'D.5 Observation noise and planner–execution mismatch','Heading 2')
 insert_p_before(doc,he,'Observation noise is applied as one Gaussian offset to the mean effective HV acceleration from each non-overlapping observation interval. The stable random key contains the variant, seed, scenario, AV profile, true latent state and observation epoch. This prevents sample reuse across intervals while making every execution exactly reproducible.','Normal')
 insert_table_before(doc,he,['Test','Planner assumption','Executed/observed alternative','Replications'],[
  ['Observation noise','Simulator-consistent acceleration observation','Gaussian standard deviation 0.25, 0.50 or 1.00 m/s²','Ten fixed seeds (1101–1110) per level.'],
  ['Attenuated execution','Yield −2.0; block +1.0 m/s²','Yield −1.6; block +0.8 m/s²','One full matched deterministic execution.'],
  ['Amplified execution','Same planner values','Yield −2.4; block +1.2 m/s²','One full matched deterministic execution.'],
  ['Adverse asymmetric execution','Same planner values','Yield −1.6; block +1.2 m/s²','One full matched deterministic execution.'],
  ['Joint robustness','Same planner values','Observation noise 0.50 m/s² plus adverse asymmetric execution','Ten fixed seeds.']])
 insert_p_before(doc,he,'D.6 Execution, storage and exact reuse','Heading 2')
 insert_p_before(doc,he,'Each 500-scenario execution archives 54,000 run-level records across CI, OL, FB and BU. Conditions that cannot be affected by a variant are copied field-for-field from the declared reference: likelihood and observation-noise variants recompute BU; prior and safety-threshold variants recompute OL, FB and BU; the joint noise–mismatch test recomputes BU and reuses CI, OL and FB from the adverse-mismatch execution. BU is always recomputed so that belief diagnostics are available. The execution metadata records simulated and reused conditions, and the validator checks exact equality of reused game-instance and decision records. Compact variant storage retains run, decision and BU belief tables. Full trajectories and candidate-policy audits are regenerated on demand from the resolved configuration and seed; the frozen baseline retains both complete audit tables.','Normal')
 insert_p_before(doc,he,'D.7 Reporting and stability criteria','Heading 2')
 insert_p_before(doc,he,'Every variant reports condition-level completion, final deferral, action support, rear-gap violation, conditional TTC, conflict, efficiency and control effort. Primary matched summaries retain BU–FB, FB–OL and CI–BU with explicit eligible-pair counts. Learning summaries include epoch-level and any-run prediction error, joint true-state probability, marginal true-profile and true-delay probability, probability gain and entropy reduction. Random variants are summarised across seeds by the median, interquartile range and full range. A baseline conclusion is treated as directionally stable when its sign and qualitative interpretation persist across the relevant variants; magnitude changes and isolated reversals are reported rather than suppressed.','Normal')
 doc.save(output);print(output)
if __name__=='__main__':main()
