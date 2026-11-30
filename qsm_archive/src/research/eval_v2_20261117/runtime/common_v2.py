from pathlib import Path
import sys,os,json,time,hashlib,subprocess,fcntl
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;GC=BASE/'fieldmag_gc_20261116'
sys.path.insert(0,str(GC))
import common_gc as gc
from common_gc import read,write,sha,setup,clear_kernels,environment,csv_write
def plan():return read(ROOT/'protocol.json')
def stamp():
 import datetime
 return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def checkpoint(name,seed):
 if name=='N':return gc.parent(seed)
 if name=='NF-T00':return gc.NF/'runs'/f'QSM-NF-20261114-T00_s{seed}'/'final.pt'
 if name.startswith('GC-'):return GC/'runs'/f'QSM-GC-20261116-{name[3:]}_s{seed}'/'final.pt'
 assert name=='xQSM';return BASE/'flow_xqsm_fresh_20261108/assets/best_xqsm.pth'
def jobs():return [(m,s) for m in plan()['models'] for s in ([26111251] if m=='xQSM' else plan()['model_seeds'])]
def runname(name,seed):return f'{name}_s{seed}'
def verify():
 assert plan()['training_allowed'] is False
 gc.verify()
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(p)==h,('changed',p)
def inputs(row):
 import numpy as np
 p=ROOT/row['input'];assert sha(p)==row['input_sha256']
 with np.load(p) as f:d={k:f[k].copy() for k in f.files}
 if row['kind']=='absolute':
  field=d['field']+d[row['condition']] if row['condition']!='clean' else d['field']
 else:
  field=d['field'].copy();c=row['condition']
  if c in ['shared_noise','independent_noise']:field+=d['noise']
  if c=='shared_background':field+=d['background']
  if row.get('injection_input'):
   p=ROOT/row['injection_input'];assert sha(p)==row['injection_input_sha256']
   with np.load(p) as f:field+=float(row['amplitude_ppm'])*f['delta_field']
   if c=='independent_noise':field+=d['noise_independent']-d['noise']
 return dict(field=field.astype('float32'),magnitude=d['magnitude'],mask=d['mask'].astype(bool),valid=d['valid'].astype(bool),reference=d['reference'].astype(bool),spacing=d['spacing'],b0=d['b0'],affine=d['affine'])
def labels(row):
 import numpy as np
 if row['kind']=='real_base':return None
 p=ROOT/row['label'];assert sha(p)==row['label_sha256']
 with np.load(p) as f:d={k:f[k].copy() for k in f.files}
 if row['kind']=='real_delta':d['chi']=d['unit']*float(row['amplitude_ppm'])
 return d
