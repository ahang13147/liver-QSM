"""Portable experiment utilities. Importing never connects to or starts a server."""
from pathlib import Path
import hashlib, json, os, random, sys, time

ROOT = Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def plan(): return read(ROOT/'plan.json')
def base(): return Path(os.environ.get('QSM_LAB_BASE', plan()['base']))
def flow_root(): return Path(os.environ.get('QSM_FLOW_ROOT', plan()['original_flow']))
def ev2(): return base()/'fieldmag_eval_v2_20261117'
def bench(): return base()/'fieldmag_benchmark_v1_20261112'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''): h.update(b)
 return h.hexdigest()
def write(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def stamp():
 import datetime
 return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def arm(code): return plan()['arms'][code]
def run_name(code,seed): return f"{plan()['family']}-{code}_s{seed}"
def runs():
 return [(c,s) for c in plan()['arms'] for s in (plan()['seeds'][:1] if c=='F00' else plan()['seeds'])]
def parent_path(code,seed):
 return flow_root()/'output/cfm_v4/best_model_30k.pt' if arm(code)['route']=='flow' else base()/f'fieldmag_e1_continuation_20261113/runs/N_s{seed}/ema_step0002000.pt'
def initialize(seed,device='cuda'):
 import numpy as np, torch
 random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
 if device.startswith('cuda'): torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def generator(device,seed):
 import torch
 return torch.Generator(device=device).manual_seed(int(seed))
def identity(code,seed):
 return dict(code=code,seed=seed,experiment_id=plan()['family']+'-'+code,parent_checkpoint_sha256=sha(parent_path(code,seed)),plan_sha256=sha(ROOT/'plan.json'),data_manifest_sha256=sha(ROOT/'data_manifest.json'),source_lock_sha256=sha(ROOT/'source_lock.json'))
def verify():
 lock=read(ROOT/'source_lock.json')
 for name,h in lock['local_files'].items():
  if sha(ROOT/name)!=h: raise RuntimeError('Changed package: '+name)
 for path,h in lock['external_files'].items():
  if sha(path)!=h: raise RuntimeError('Changed dependency: '+path)
def torch_save(p,value):
 import torch
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(p)
def csv_write(p,rows):
 import csv
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if not rows: p.write_text('',encoding='utf-8');return
 keys=sorted(set().union(*(r.keys() for r in rows)))
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def upstream_n():
 sys.path.insert(0,str(base()/'fieldmag_e1_continuation_20261113'))
 import model_e1
 return model_e1
def state_digest(module):
 h=hashlib.sha256()
 for k,v in module.state_dict().items(): h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
