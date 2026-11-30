from pathlib import Path
import sys,os,json,time,subprocess,hashlib,fcntl
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
NI=BASE/'fieldmag_real_increment_r2_20261112';RI=BASE/'fieldmag_real_increment_20261112'
sys.dont_write_bytecode=True;sys.path.insert(0,str(NI))
import common_ni as ni
from ri_common import read,write,sha,setup,parent,clear_kernels
BENCH=ni.BENCH
def plan():return read(ROOT/'plan_bg.json')
def verify():
 manifest=ni.verify()
 assert sha(BENCH/'benchmark_manifest.json')==plan()['benchmark_manifest_sha256']
 if (ROOT/'source_lock.json').exists():
  for file,h in read(ROOT/'source_lock.json')['files'].items():assert sha(file)==h,('Source mismatch',file)
 return manifest
def environment(gpu):return ni.gpu_environment(gpu)
def identity():return dict(plan_sha256=sha(ROOT/'plan_bg.json'),old_source_lock_sha256=sha(NI/'source_lock.json'),data_manifest_sha256=sha(ROOT/'geometry/manifest.json'),model_sha256=sha(ROOT/'model_bg.py'),loss_sha256=sha(ROOT/'train_bg.py'))
def csv_write(path,rows):return ni.csv_write(path,rows)
