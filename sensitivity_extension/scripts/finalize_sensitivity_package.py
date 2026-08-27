#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def args():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--methodology',type=Path);p.add_argument('--supporting',type=Path);return p.parse_args()
def main():
 a=args();deliver=ROOT/'docs/deliverables';deliver.mkdir(parents=True,exist_ok=True)
 for p in (a.methodology,a.supporting):
  if p and p.exists():shutil.copy2(p,deliver/p.name)
 for p in ROOT.rglob('__pycache__'):
  if p.is_dir():shutil.rmtree(p)
 for p in ROOT.rglob('*.pyc'):p.unlink()
 if (ROOT/'.pytest_cache').exists():shutil.rmtree(ROOT/'.pytest_cache')
 with zipfile.ZipFile(a.archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
  for p in sorted(ROOT.rglob('*')):
   if p.is_file():z.write(p,arcname=f'{ROOT.name}/{p.relative_to(ROOT).as_posix()}')
 with zipfile.ZipFile(a.archive) as z:bad=z.testzip()
 if bad:raise RuntimeError(bad)
 print(a.archive,a.archive.stat().st_size)
if __name__=='__main__':main()
