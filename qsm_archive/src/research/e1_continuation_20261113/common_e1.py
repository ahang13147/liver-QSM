from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl,math
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;BG=BASE/'fieldmag_background_geometry_20261113'
sys.dont_write_bytecode=True;sys.path.insert(0,str(BG))
import common_bg as bg
from ri_common import read,write,sha,setup,clear_kernels
RI=bg.RI;NI=bg.NI;BENCH=bg.BENCH
def plan():return read(ROOT/'plan_e1.json')
def parent(seed):return BG/'runs'/f'E1_s{seed}'/'final.pt'
def verify():
 m=bg.verify();assert read(BG/'queue_status.json')['state']=='complete'
 assert sha(BENCH/'benchmark_manifest.json')==plan()['benchmark_manifest_sha256']
 for seed in plan()['seeds']:assert sha(parent(seed))==read(parent(seed).parent/'training_complete.json')['checkpoint_sha256']
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('Source mismatch',p)
 return m
def environment(gpu):return bg.environment(gpu)
def csv_write(path,rows):return bg.csv_write(path,rows)
def lr_at(step):
 p=plan();n=p['short_steps']
 if step<n:return p['short_final_lr']+(p['initial_lr']-p['short_final_lr'])*.5*(1+math.cos(math.pi*step/n))
 return p['long_final_lr']+(p['short_final_lr']-p['long_final_lr'])*.5*(1+math.cos(math.pi*(step-n)/(p['long_steps']-n)))
def identity(arm,seed):return dict(arm=arm,seed=seed,parent_checkpoint_sha256=sha(parent(seed)),plan_sha256=sha(ROOT/'plan_e1.json'),previous_source_lock_sha256=sha(BG/'source_lock.json'),calibration_sha256=sha(ROOT/'noise_calibration.json'),source_lock_sha256=sha(ROOT/'source_lock.json') if (ROOT/'source_lock.json').exists() else None)
