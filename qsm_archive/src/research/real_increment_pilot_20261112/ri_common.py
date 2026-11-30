from pathlib import Path
import sys,os,json,hashlib,time,subprocess
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
BENCH=BASE/'fieldmag_benchmark_v1_20261112';R2=BASE/'fieldmag_round2_20261112';NB=BASE/'fieldmag_noise_background_20261112'
for p in [BENCH,R2,NB]:sys.path.insert(0,str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
 return h.hexdigest()
def setup():
 import torch
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 return dict(gpu=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=str(torch.__version__),free_bytes=torch.cuda.mem_get_info()[0])
def verify():
 from evaluate import validate_manifest
 m=validate_manifest();assert sha(BENCH/'benchmark_manifest.json')==read(ROOT/'plan_ri.json')['benchmark_manifest_sha256']
 if (ROOT/'source_lock.json').exists():
  for p,h in read(ROOT/'source_lock.json')['files'].items():assert sha(Path(p))==h,('Source changed',p)
 return m
def score62(folder):
 subprocess.run([sys.executable,str(BENCH/'evaluate.py'),'--predictions',str(folder/'predictions'),'--output',str(folder)],cwd=BENCH,check=True)
 m=read(folder/'metrics.json');assert m['scored_cases']==62 and m['split']=='regression';return m
def parent(seed):return NB/'runs'/f'L_noiseaware_s{seed}'/'final.pt'
def load_model(seed,checkpoint=None):
 import torch
 from models_nb import NoiseAwareUnrolled
 p=Path(checkpoint) if checkpoint else parent(seed);ck=torch.load(p,map_location='cpu',weights_only=True)
 if not checkpoint:
  assert ck['model_code_sha256']==sha(NB/'models_nb.py') and ck['noise_code_sha256']==sha(NB/'noise_background.py')
 model=NoiseAwareUnrolled().cuda();model.load_state_dict(ck['model']);return model
def clear_kernels():
 from physics import _TORCH_KERNELS
 _TORCH_KERNELS.clear()
def postprocess(field,prior,mask,spacing,b0):
 import torch
 from noise_background import sigma_hat
 from proximal_nb import reconstruct
 p=read(ROOT/'plan_ri.json')['postprocess'];sigma=float(sigma_hat(field,mask));mean=(field*mask).sum()/mask.sum();var=float(((field-mean).square()*mask).sum()/mask.sum())
 lam=p['lambda_base']+p['lambda_noise_coefficient']*min(1.,sigma*sigma/max(var,1e-12))
 result,bg,meta=reconstruct(field,prior,mask,spacing,b0,True,p|{'lambda':lam});return result,meta|{'lambda':lam,'sigma_proxy_ppm':sigma}
