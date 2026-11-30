from common_v2 import *
import numpy as np,torch
from model_gc import load,postprocess
from ri_data import T
class Predictor:
 def __init__(self,name,seed):
  self.name=name;self.seed=seed;self.arm='R_EV2_'+name;p=checkpoint(name,seed);self.identity=dict(model=name,seed=seed,checkpoint=str(p),checkpoint_sha256=sha(p),adapter_sha256=sha(__file__),external_image_inputs=['local_field_ppm','magnitude'],uses_magnitude=name!='xQSM')
  if name=='xQSM':
   assert sha(p)=='537345ee36660c7e0db8924830b9c0303584f0537a5213831adf816eed66a326';sys.path.insert(0,str(BASE/'flow_xqsm_fresh_20261108/inherited_snapshot'));from xQSM import xQSM
   self.model=xQSM(2).cuda().eval();ck=torch.load(p,map_location='cpu',weights_only=False);self.model.load_state_dict({k.removeprefix('module.'):v for k,v in ck.items()})
   self.identity.update(adapter='Frozen v1 native mask-std FP32 adapter',training='Existing abdominal-trained checkpoint, not official brain pretrained',post='Shared N physics postprocess; distinct from native xQSM')
  else:self.model=load('T00',seed,p).eval()
  for q in self.model.parameters():q.requires_grad_(False)
 @torch.inference_mode()
 def __call__(self,field,mag,mask,spacing,b0):
  start=time.perf_counter();f=T(field);m=T(mask)
  if self.name=='xQSM':
   from eval_legacy import xqsm_prediction
   raw=xqsm_prediction(self.model,field,mask,spacing,'native');prior=T(raw)
  else:prior=self.model(torch.cat([f,T(mag)],1),m,spacing,b0)
  torch.cuda.synchronize();mid=time.perf_counter();post,meta=postprocess('T00',f,prior,m,spacing,b0);torch.cuda.synchronize()
  values={'raw':prior[0,0].cpu().numpy(),'post':post[0,0].cpu().numpy()};assert all(np.isfinite(x).all() for x in values.values())
  return values,dict(raw=mid-start,post_extra=time.perf_counter()-mid,lambda_value=meta.get('lambda'))
