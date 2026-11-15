"""Small, standard-library-only build and reproduction entry point."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from prepare_data import prepare_matrix

ROOT=Path(__file__).resolve().parents[1]
CASES=json.loads((ROOT/'scripts/cases.json').read_text(encoding='utf-8'))

def command(name):
    configured=os.environ.get(name.upper())
    found=configured or shutil.which(name)
    if not found:raise RuntimeError('Required executable is not available: '+name)
    return found

def execute(args,log=None,env=None):
    print('$ '+shlex.join([str(x) for x in args]) if hasattr(shlex,'join') else '$ '+' '.join(map(str,args)),flush=True)
    if log is None:
        subprocess.run([str(x) for x in args],cwd=str(ROOT),env=env,check=True)
        return
    with open(log,'a',encoding='utf-8') as f:
        f.write('$ '+' '.join(map(str,args))+'\n')
        proc=subprocess.Popen([str(x) for x in args],cwd=str(ROOT),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:
            print(line,end='',flush=True);f.write(line)
        status=proc.wait()
    if status:raise subprocess.CalledProcessError(status,args)

def get_profile(version,profile=None):
    return profile or os.environ.get('BUILD_PROFILE') or ('cuda' if version.startswith('g') else 'default')

def build_dir(version,profile):
    return Path(os.environ.get('BUILD_DIR',str(ROOT/'build'/version/profile))).resolve()

def build(version,profile):
    cmake=command('cmake');profile=get_profile(version,profile)
    if profile not in ['default','cpu','cuda','nvhpc']:raise ValueError('Unknown build profile: '+profile)
    if version.startswith('g') and profile not in ['cuda','cpu']:raise ValueError('G1 to G3 use cpu or cuda profiles')
    if not version.startswith('g') and profile=='cuda':raise ValueError('CUDA profile is only for G1 to G3')
    if profile in ['cpu','nvhpc'] and not (version in ['v0','v1'] or version.startswith('g')):raise ValueError('This version requires its MPI default profile')
    opts=['-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=ON']
    if version.startswith('g'):
        cuda=profile=='cuda';opts+=['-DCG_ENABLE_CUDA='+('ON' if cuda else 'OFF')]
        if cuda:
            command('nvcc');opts+=['-DCMAKE_CUDA_ARCHITECTURES='+os.environ.get('CUDA_ARCHITECTURES','89')]
    elif version in ['v0','v1']:
        opts+=['-DCG_ENABLE_MPI='+('OFF' if profile in ['cpu','nvhpc'] else 'ON'),'-DCG_ENABLE_OPENMP_GPU='+('ON' if profile=='nvhpc' else 'OFF')]
        if profile=='nvhpc':opts+=['-DCMAKE_CXX_COMPILER='+os.environ.get('CXX','nvc++')]
    elif version in ['v5','v5_1']:opts+=['-DCG_ENABLE_METIS=ON','-DCG_METIS_INDEX64=OFF']
    if not version.startswith('g') and profile=='default' and os.name!='nt':
        command('mpicxx')
    opts+=shlex.split(os.environ.get('CMAKE_ARGS',''))
    b=build_dir(version,profile);b.mkdir(parents=True,exist_ok=True)
    execute([cmake,'-S',ROOT/'experiments'/version,'-B',b]+opts,b/'configure.log')
    args=[cmake,'--build',b,'--config','Release','--parallel',os.environ.get('JOBS','1' if os.name=='nt' else '4')]
    if 'CMAKE_GENERATOR:INTERNAL=Visual Studio' in (b/'CMakeCache.txt').read_text(encoding='utf-8',errors='replace'):
        args+=['--','/nr:false']
    execute(args,b/'build.log')

def test(version,profile):
    profile=get_profile(version,profile);b=build_dir(version,profile)
    if not (b/'CMakeCache.txt').is_file():raise RuntimeError('Build the selected profile before testing: '+str(b))
    execute([command('ctest'),'--test-dir',b,'-C','Release','--output-on-failure','--timeout','180'],b/'ctest.log')

def executable(b,name):
    for p in [b/name,b/(name+'.exe'),b/'Release'/(name+'.exe'),b/'Release'/name]:
        if p.is_file():return p
    raise RuntimeError('Executable not found. Build the correct version/profile first: '+str(b/name))

def capture(args):
    try:return subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=30).stdout
    except (OSError,subprocess.TimeoutExpired) as e:return 'Unavailable: '+str(e)+'\n'

def metadata(folder,cmd,version,profile,c,mode,inputs,env):
    (folder/'command.json').write_text(json.dumps({'version':version,'case':c['id'],'mode':mode,'profile':profile,'argv':list(map(str,cmd)),'recorded_reference':c['reference']},indent=2)+'\n',encoding='utf-8')
    lines=['UTC: '+datetime.datetime.now(datetime.timezone.utc).isoformat(),'Python: '+sys.version,'Platform: '+sys.platform]
    for key in ['OMP_NUM_THREADS','OMP_PROC_BIND','OMP_PLACES','MPI_LAUNCHER','MPI_BIND_ARGS','CUDA_ARCHITECTURES','REPEATS','WARMUPS','BUILD_DIR','BUILD_PROFILE']:
        lines.append(key+'='+env.get(key,'(default)'))
    for name,args in [('OS',['uname','-a']),('CPU',['lscpu']),('CMake',['cmake','--version']),('MPI',shlex.split(os.environ.get('MPI_LAUNCHER','mpirun'))+['--version']),('CUDA',['nvcc','--version']),('GPU',['nvidia-smi'])]:
        lines+=['\n'+name+':',capture(args)]
    (folder/'environment.txt').write_text('\n'.join(lines),encoding='utf-8')
    cache=build_dir(version,profile)/'CMakeCache.txt'
    if cache.exists():shutil.copyfile(cache,folder/'CMakeCache.txt')
    hashes=[]
    for p in inputs:hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p))
    (folder/'inputs.sha256').write_text('\n'.join(hashes)+'\n',encoding='utf-8')
    source=ROOT/'experiments'/version
    hashes=[]
    for p in sorted(source.rglob('*')):
        if p.is_file() and (p.suffix in ['.cpp','.hpp','.cu','.c','.h','.cmake'] or p.name=='CMakeLists.txt'):
            hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix())
    (folder/'source.sha256').write_text('\n'.join(hashes)+'\n',encoding='utf-8')

def run(version,case_id,mode):
    if case_id=='list':
        for c in CASES[version]:print(c['id'])
        return
    c=next((x for x in CASES[version] if x['id']==case_id),None)
    if c is None:raise ValueError('Unknown case. Use: bash scripts/run.sh '+version+' list')
    if mode not in ['smoke','full']:raise ValueError('Mode must be smoke or full')
    dry=os.environ.get('DRY_RUN')=='1'
    profile=get_profile(version);b=build_dir(version,profile)
    repeats=int(os.environ.get('REPEATS','1' if mode=='smoke' else '10'))
    warmups=int(os.environ.get('WARMUPS','1' if mode=='smoke' else '5'))
    if repeats<1 or warmups<0:raise ValueError('REPEATS must be positive and WARMUPS nonnegative')
    if c['solver'] in ['serial','nvhpc'] and warmups==0:raise ValueError('The original serial/NVHPC runner requires at least one warmup')
    input_value=str(c['size']);inputs=[]
    if c['kind']=='thermal2':
        if mode=='full' and not dry:prepare_matrix(ROOT)
        matrix=ROOT/('data/smoke/A.mtx' if mode=='smoke' else 'data/thermal2/thermal2.mtx')
        rhs=ROOT/('data/smoke/b.mtx' if mode=='smoke' else 'data/thermal2/thermal2_b.mtx')
        input_value=str(matrix);inputs=[matrix]+([rhs] if c['rhs']=='file' else [])
        for p in inputs:
            if not p.is_file() and not (dry and mode=='full' and p==matrix and matrix.with_suffix('.mtx.gz').is_file()):
                raise RuntimeError('Missing input: '+str(p))
    elif mode=='smoke':input_value='32' if c['kind']=='2d' else '16'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder=Path(os.environ.get('RUN_DIR',str(ROOT/'results/runs'/version/case_id/(mode+'_'+stamp)))).resolve()
    try:folder.relative_to((ROOT/'results/runs').resolve())
    except ValueError:raise ValueError('RUN_DIR must be a new directory inside results/runs')
    output=folder/(c['id']+'.csv')
    # Dry runs work without a compiled binary and do not create output directories.
    dry=os.environ.get('DRY_RUN')=='1'
    name={'cpu':'run_cg_benchmark','gpu':'run_cg_benchmark','nvhpc':'run_gpu_benchmark'}.get(c['solver'],'run_'+c['solver']+'_benchmark')
    binary=(b/name) if dry else executable(b,name)
    if c['solver'] in ['hybrid','openmp','cpu','gpu']:
        args=[c['kind'],input_value,str(c['threads']),'static','0',str(repeats),str(output),str(warmups)]+c['flags']
    else:args=[c['kind'],input_value,str(repeats),str(output),str(warmups)]+c['flags']
    if version.startswith('g'):args+=['--gpu-block-size','256','--tolerance','1e-8','--max-iterations','10000']
    if c['rhs']=='file':args+=['--rhs',str(rhs)]
    cmd=[str(binary)]+args
    if c['solver'] in ['hybrid','mpi']:
        launcher=shlex.split(os.environ.get('MPI_LAUNCHER','mpirun'))
        binding=os.environ.get('MPI_BIND_ARGS','--map-by slot:PE={threads} --bind-to core --report-bindings').format(threads=c['threads'])
        cmd=launcher+[os.environ.get('MPI_NUMPROC_FLAG','-np'),str(c['ranks'])]+shlex.split(binding)+cmd
    if dry:
        print('DRY RUN: '+' '.join(shlex.quote(x) for x in cmd));return
    folder.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update({'OMP_NUM_THREADS':str(c['threads']),'OMP_PROC_BIND':env.get('OMP_PROC_BIND','true'),'OMP_PLACES':env.get('OMP_PLACES','cores')})
    metadata(folder,cmd,version,profile,c,mode,inputs,env)
    execute(cmd,folder/'run.log',env)
    execute([sys.executable,ROOT/'scripts/check.py','results',output,'--expected-runs',str(repeats)],folder/'check.log')
    print('Run complete: '+str(folder))

def all_runs(collection,mode):
    versions=[v for v in CASES if v.startswith('g')==(collection=='cuda')]
    for v in versions:
        profile='cuda' if collection=='cuda' else 'default'
        os.environ['BUILD_PROFILE']=profile
        build(v,profile);test(v,profile)
        for c in CASES[v]:
            if c['status']=='supplementary recipe':continue
            run(v,c['id'],mode)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ['build','test']:
        q=sub.add_parser(action);q.add_argument('version',choices=CASES);q.add_argument('profile',nargs='?')
    q=sub.add_parser('run');q.add_argument('version',choices=CASES);q.add_argument('case');q.add_argument('mode',nargs='?',default='smoke',choices=['smoke','full'])
    q=sub.add_parser('all');q.add_argument('collection',choices=['cpu','cuda']);q.add_argument('mode',nargs='?',default='smoke',choices=['smoke','full'])
    a=p.parse_args()
    if a.action=='build':build(a.version,a.profile)
    elif a.action=='test':test(a.version,a.profile)
    elif a.action=='run':run(a.version,a.case,a.mode)
    else:all_runs(a.collection,a.mode)

if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,EOFError,subprocess.CalledProcessError) as e:print('ERROR: '+str(e),file=sys.stderr);sys.exit(1)
