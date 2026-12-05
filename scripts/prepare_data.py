"""Install and verify the processed GPS dataset."""
import argparse, hashlib, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parquet',type=Path,help='Copy the original cleaned Parquet instead of preprocessing raw CSVs')
a=p.parse_args(); target=ROOT/'data/processed/gps_cleaned.parquet'
if a.parquet:
    if a.parquet.resolve()!=target.resolve(): shutil.copy2(a.parquet,target)
elif not target.exists():
    subprocess.run([sys.executable,str(ROOT/'reference/preprocess_data.py')],check=True,cwd=ROOT)
expected=(target.parent/'gps_cleaned.sha256').read_text().split()[0]
with target.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
if actual!=expected:
    raise SystemExit('Parquet differs from original byte hash. Raw preprocessing may produce equivalent rows but is not verified; use the original Parquet for exact reproduction.')
subprocess.run([sys.executable,str(ROOT/'scripts/check_setup.py')],check=True,cwd=ROOT)
print('Original dataset hash verified.')
