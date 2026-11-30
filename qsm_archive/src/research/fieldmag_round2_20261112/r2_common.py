from pathlib import Path
import json,hashlib,os
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;BENCH=BASE/'fieldmag_benchmark_v1_20261112'
MANIFEST_SHA='f1f73b4e801cf2f4fed1fcadbdbc69de8651f4f88eeaee9eca912f49cd64f54b'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def verify():
 assert sha(BENCH/'benchmark_manifest.json')==MANIFEST_SHA
 m=read(BENCH/'benchmark_manifest.json')
 for key,name in [('protocol_sha256','protocol.json'),('metric_source_sha256','metrics.py'),('generator_source_sha256','build_dataset.py'),('physics_source_sha256','physics.py'),('asset_sha256','phantom_asset.npz')]:assert sha(BENCH/name)==m[key],name
 return m
def gpu():
 import torch
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.7)
 return dict(name=torch.cuda.get_device_name(),index=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=str(torch.__version__))
def score_predictions(folder):
 import subprocess,sys
 subprocess.run([sys.executable,str(BENCH/'evaluate.py'),'--predictions',str(folder/'predictions'),'--output',str(folder)],cwd=BENCH,check=True)
 result=read(folder/'metrics.json');assert result['scored_cases']==62 and result['manifest_sha256']==MANIFEST_SHA
 return result
