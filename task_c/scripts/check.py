"""Check delivered bytes or validate generated main CSVs; no analysis packages."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
from prepare_data import prepare_matrix
ROOT=Path(__file__).resolve().parents[1]

def integrity():
    prepare_matrix(ROOT)
    lines=(ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in lines:
        digest,name=line.split('  ',1);p=ROOT/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Integrity mismatch: '+name)
    originals=json.loads((ROOT/'scripts/original_files.json').read_text(encoding='utf-8'))
    for r in originals:
        if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Original snapshot mismatch: '+r['path'])
    print('PASS: '+str(len(lines))+' distribution files and '+str(len(originals))+' original snapshots verified.')

def results(path,expected):
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty result: '+str(path))
    if expected is not None and len(rows)!=expected:raise ValueError('Incorrect measured row count')
    keys=['reference_true_relative_residual','solver_true_relative_residual','true_relative_residual']
    for i,r in enumerate(rows):
        if r.get('converged') not in ['1','true','True']:raise ValueError('Nonconverged row '+str(i))
        seen=False;tol=float(r.get('tolerance','1e-8'))
        if not math.isfinite(tol) or tol<=0:raise ValueError('Invalid tolerance')
        for key in keys:
            if key in r and r[key]!='':
                seen=True;v=float(r[key])
                if not math.isfinite(v) or v<0 or v>tol:raise ValueError('Residual failed in row '+str(i)+': '+key)
        if not seen:raise ValueError('No true residual column')
        t=float(r['solve_seconds'])
        if not math.isfinite(t) or t<0:raise ValueError('Invalid solve time')
    print('PASS: '+str(len(rows))+' measured solves converge at the recorded true-residual requirement.')

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    s.add_parser('integrity');q=s.add_parser('results');q.add_argument('csv',type=Path);q.add_argument('--expected-runs',type=int)
    a=p.parse_args()
    if a.action=='integrity':integrity()
    else:results(a.csv,a.expected_runs)

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,EOFError) as e:print('ERROR: '+str(e),file=sys.stderr);sys.exit(1)
