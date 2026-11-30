from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl,math
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;AR=BASE/'fieldmag_ar_20261116'
sys.path.insert(0,str(AR))
import common_ar as ar
from common_ar import read,write,sha,setup,clear_kernels,environment,csv_write
NF=ar.NF;EC=ar.EC;BG=ar.BG;RI=ar.RI;NI=ar.NI;NB=ar.NB;BENCH=ar.BENCH;AUDIT=ar.AUDIT
CODES=['T01','T02','T03','T04']
def plan():return read(ROOT/'runtime_plan.json')
def parent(seed):return Path(next(p['checkpoint_path'] for p in plan()['parents'] if p['seed']==seed))
def full_id(code):return plan()['family']+'-'+code
def run_name(code,seed):return f'{full_id(code)}_s{seed}'
def arm(code):return next(v for v in plan()['training'] if v['code']==code)
def verify():
 ar.verify();assert read(AR/'queue_status.json')['state']=='complete'
 for p in plan()['parents']:assert sha(p['checkpoint_path'])==p['sha256']
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('Source changed',p)
def lr_at(step):
 p=plan()['optimization'];return p['lr_end']+(p['lr_start']-p['lr_end'])*.5*(1+math.cos(math.pi*step/p['additional_updates']))
def response_weight():return float(read(ROOT/'gradient_calibration.json')['coefficient'])
def identity(code,seed):return dict(experiment_id=full_id(code),code=code,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),runtime_plan_sha256=sha(ROOT/'runtime_plan.json'),gradient_calibration_sha256=sha(ROOT/'gradient_calibration.json'),ar_source_lock_sha256=sha(AR/'source_lock.json'),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None)
