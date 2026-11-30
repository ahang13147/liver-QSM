from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PREV=BASE/'fieldmag_real_increment_20261112'
sys.dont_write_bytecode=True
sys.path.insert(0,str(PREV))
import ri_common as previous
from ri_common import read,write,sha,setup,load_model,parent,clear_kernels
BENCH=previous.BENCH

def plan():return read(ROOT/'plan_ni.json')

def code_identity():
 return dict(plan_sha256=sha(ROOT/'plan_ni.json'),previous_source_lock_sha256=sha(PREV/'source_lock.json'),
             loss_code_sha256=sha(ROOT/'loss_ni.py'),common_code_sha256=sha(__file__),
             real_manifest_sha256=sha(PREV/'real_manifest.json'),intervention_manifest_sha256=sha(PREV/'intervention_manifest.json'))

def verify(deep=False):
 manifest=previous.verify()
 assert sha(BENCH/'benchmark_manifest.json')==plan()['benchmark_manifest_sha256']
 assert read(PREV/'queue_status.json')['state']=='complete'
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('Immutable source changed',p)
 if deep:
  records=read(PREV/'real_manifest.json')['records']
  assert len(records)==12 and len({r['patient_key'] for r in records})==12
  for row in records:assert sha(PREV/row['file'])==row['sha256']
  for row in read(PREV/'intervention_manifest.json')['records']:assert sha(PREV/row['file'])==row['sha256']
 return manifest

def coefficients():
 d=read(ROOT/'calibration.json');assert d['identity']==code_identity()
 assert d['calibration_code_sha256']==sha(ROOT/'calibrate_ni.py')
 return d['coefficients']

def gpu_environment(gpu):
 return os.environ|{'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}

def csv_write(path,rows):
 import csv
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
