from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl,math
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;NF=BASE/'fieldmag_nf_20261114'
sys.path.insert(0,str(NF))
import common_nf as nf
from common_nf import read,write,sha,setup,clear_kernels,environment,csv_write
EC=nf.EC;BG=nf.BG;RI=nf.RI;NI=nf.NI;NB=nf.NB;BENCH=nf.BENCH;AUDIT=nf.AUDIT
def plan():return read(ROOT/'runtime_plan.json')
def parent(seed):return Path(next(p['checkpoint_path'] for p in plan()['parents'] if p['seed']==seed))
def full_id(code):return plan()['family']+'-'+code
def run_name(code,seed):return f'{full_id(code)}_s{seed}'
def verify():
 nf.verify()
 for p in plan()['parents']:assert sha(p['checkpoint_path'])==p['sha256']
 assert read(NF/'queue_status.json')['state']=='complete'
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('Source changed',p)
def lr_at(step):
 p=plan()['optimization'];return p['lr_end']+(p['lr_start']-p['lr_end'])*.5*(1+math.cos(math.pi*step/p['additional_updates']))
def identity(code,seed):return dict(experiment_id=full_id(code),code=code,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),runtime_plan_sha256=sha(ROOT/'runtime_plan.json'),response_calibration_sha256=sha(NF/'response_calibration.json'),nf_source_lock_sha256=sha(NF/'source_lock.json'),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None)
def response_weight():return float(read(NF/'response_calibration.json')['coefficient'])
