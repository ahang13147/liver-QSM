from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl,math
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
EC=BASE/'fieldmag_e1_continuation_20261113'
sys.path.insert(0,str(EC))
import common_e1 as ec
from ri_common import read,write,sha,setup,clear_kernels
BG=ec.BG;RI=ec.RI;NI=ec.NI;BENCH=ec.BENCH
NB=BASE/'fieldmag_noise_background_20261112'
AUDIT=ROOT/'audit80'
def plan():return read(ROOT/'runtime_plan.json')
def parent(seed):return Path(next(p['checkpoint_path'] for p in plan()['parents'] if p['seed']==seed))
def full_id(code):return plan()['family']+'-'+code
def run_name(code,seed):return f'{full_id(code)}_s{seed}'
def environment(gpu):return ec.environment(gpu)|{'PYTHONDONTWRITEBYTECODE':'1'}
def csv_write(path,rows):return ec.csv_write(path,rows)
def verify():
 m=ec.verify()
 assert sha(BENCH/'benchmark_manifest.json')==plan()['evaluation']['benchmark_manifest_sha256']
 for p in plan()['parents']:assert sha(p['checkpoint_path'])==p['sha256']
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('Source changed',p)
 return m
def lr_at(step):
 p=plan()['optimization'];return p['lr_end']+(p['lr_start']-p['lr_end'])*.5*(1+math.cos(math.pi*step/p['additional_updates']))
def identity(code,seed):
 return dict(experiment_id=full_id(code),code=code,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),runtime_plan_sha256=sha(ROOT/'runtime_plan.json'),spectral_calibration_sha256=sha(ROOT/'spectral_calibration.json'),response_calibration_sha256=sha(ROOT/'response_calibration.json'),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None)
def prior_complete():
 p=EC/'queue_status.json'
 if not p.exists() or read(p).get('state')!='complete':return False
 expected=[f'C_s{s}_step{k:07d}' for s in plan()['optimization']['seeds'] for k in [2000,10000,30000]]+[f'{a}_s{s}_step0002000' for a in ['N','R','NR'] for s in plan()['optimization']['seeds']]
 for n in expected:
  d=read(EC/'evaluations'/n/'status.json')
  assert d['state']=='complete' and [d[k] for k in ['regression_cases','validation_cases','real_pairs','geometry_cases']]==[62,54,480,192]
 return True
