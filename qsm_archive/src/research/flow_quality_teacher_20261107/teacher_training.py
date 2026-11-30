"""Paired quality-first training; synthetic truth is never an inference input."""
from pathlib import Path
import copy,hashlib,math,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'raw_echo_flow_20261107'))
import train_direct as previous
from train_direct import Loader,read,digest,summarize,metrics,signed_contrast_errors,Dipole,endpoint_loss
from train_direct import write as write,save as save
from v2_model import make_noise
from v2_data import evaluation_noise
from teacher_model import QualityTeacher,sample_teacher,boundary_mixture_time
from orientation import orientation_index,reorient_tensor,reorient_geometry,reorient_metadata


def verify():
    release=read(ROOT/'training_release.json')
    for name,sha in release['files'].items():assert digest(ROOT/name)==sha,name
    for name,sha in release['inherited'].items():assert digest(ROOT.parent/name)==sha,name
    _,paired=previous.verify_release()
    plan=read(ROOT/'training_plan.json');manifest=read(previous.V2/'learning_manifest.json')
    assert digest(previous.DATA/'manifest.json')==plan['paired_manifest_sha256']
    assert digest(previous.V2/'learning_manifest.json')==plan['source_manifest_sha256']
    assert len(manifest['train'])==104 and len(manifest['validation'])==20
    assert not {r['patient_key'] for r in manifest['train']}&{r['patient_key'] for r in manifest['validation']}
    return plan,manifest,paired


class HybridLoader(Loader):
    def load_hybrid(self,row,index=None):
        field,truth,masks,geometry,acquisition=self.load(row,'fitted_field')
        p=previous.DATA/row['relative_folder']/'gram_features.npy'
        if (row['case'],'hybrid') not in self.verified:
            assert digest(p)==self.records[row['case']]['files']['gram_features.npy']
            self.verified.add((row['case'],'hybrid'))
        raw=torch.from_numpy(np.load(p))[None].cuda().float()
        assert raw.shape[1]==26 and raw.shape[-3:]==field.shape[-3:]
        transformed=row
        if index is not None:
            field,raw,truth=[reorient_tensor(x,index) for x in [field,raw,truth]]
            masks={k:reorient_tensor(v,index) for k,v in masks.items()}
            geometry=reorient_geometry(geometry,index);transformed=reorient_metadata(row,index)
        assert torch.equal(field[:,4:5],masks['body'])
        return field,raw,truth,masks,geometry,acquisition,transformed


def state_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize(arm,seed,plan):
    torch.manual_seed(seed)
    model=QualityTeacher(width=plan['width'],conditioning=arm,checkpoint_blocks=True)
    initial=state_digest(model);model.cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['learning_rate'],weight_decay=plan['weight_decay'])
    generator=torch.Generator(device='cuda').manual_seed(seed+70000)
    return model,ema,optimizer,generator,initial


def training_update(model,ema,optimizer,generator,loader,row,seed,updates,plan,time_override=None):
    model.train();optimizer.zero_grad(set_to_none=True)
    index=orientation_index(seed,updates)
    field,raw,truth,masks,geometry,acquisition,transformed=loader.load_hybrid(row,index)
    total=plan['epochs']*104
    if updates<plan['warmup_updates']:lr=plan['learning_rate']*(updates+1)/plan['warmup_updates']
    else:
        progress=(updates-plan['warmup_updates'])/(total-plan['warmup_updates'])
        lr=plan['minimum_learning_rate']+.5*(plan['learning_rate']-plan['minimum_learning_rate'])*(1+math.cos(math.pi*progress))
    for group in optimizer.param_groups:group['lr']=lr
    u=torch.rand((1,),device='cuda',generator=generator)
    t=boundary_mixture_time(u,plan['boundary_fraction'])
    if time_override is not None:t=torch.full_like(t,time_override)
    noise=make_noise(truth.shape,masks['body'],generator,plan['noise_sigma_ppm'],'multiscale')
    z0=(field[:,:1]+noise)*masks['body'];weight=t.reshape(-1,1,1,1,1)
    state=(1-weight)*z0+weight*truth
    operator=Dipole(transformed['shape'],transformed['spacing_mm'],transformed['b0'])
    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(state,field,raw,masks['body'],t,geometry,acquisition)
    loss,parts=endpoint_loss(prediction,truth,masks,transformed['spacing_mm'],operator)
    assert torch.isfinite(loss),(row['case'],updates)
    loss.backward()
    if updates<2:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),plan['gradient_clip_norm'],error_if_nonfinite=True))
    tower_gradient={name:float(getattr(model,name)[0].weight.grad.abs().sum()) for name in ['field_stem','raw_stem']}
    optimizer.step()
    decay=min(plan['ema_decay_maximum'],1-1/(updates+2))
    with torch.no_grad():
        for target,current in zip(ema.parameters(),model.parameters()):target.lerp_(current,1-decay)
        for target,current in zip(ema.buffers(),model.buffers()):target.copy_(current)
    record=dict(loss=float(loss.detach()),loss_components={k:float(v.detach()) for k,v in parts.items()},
        gradient_norm=gradient,learning_rate=lr,time=float(t),orientation=index,tower_gradient=tower_gradient)
    draw=hashlib.sha256(row['case'].encode()+bytes([index])+u.cpu().numpy().tobytes()+t.cpu().numpy().tobytes()+generator.get_state().cpu().numpy().tobytes()).hexdigest()
    optimizer.zero_grad(set_to_none=True)
    return record,draw


def fixed_noise(row,mask,draw,plan):
    if draw==0:return evaluation_noise(row,mask,plan['noise_sigma_ppm'],'multiscale')
    seed=int(hashlib.sha256(f"quality-teacher-fixed:{row['case']}:{draw}".encode()).hexdigest()[:8],16)
    generator=torch.Generator(device=mask.device).manual_seed(seed)
    return make_noise(mask.shape,mask,generator,plan['noise_sigma_ppm'],'multiscale')


def measure(output,truth,masks,row,loader):
    result=metrics(output,truth,masks)
    regions,count,missing=loader.regions[row['case']]
    errors=[float(x) for x in signed_contrast_errors(output,truth,regions)]
    result.update(case=row['case'],patient_key=row['patient_key'],scenario=row['scenario'],
        lesion_components=count,lesion_components_without_ring=missing,signed_lesion_contrast_errors_ppm=errors,
        lesion_contrast_mae_ppm=float(np.mean(np.abs(errors))) if errors else None,
        primary_score=result['body_mae_ppm']+result['liver_mae_ppm']+.25*result['liver_p95_abs_error_ppm'])
    return result


@torch.no_grad()
def evaluate(model,rows,loader,plan,progress=None):
    model.eval();records=[];individual=[];variability=[]
    for case_index,row in enumerate(rows):
        field,raw,truth,masks,geometry,acquisition,_=loader.load_hybrid(row)
        mean=torch.zeros_like(truth);m2=torch.zeros_like(truth)
        with torch.autocast('cuda',dtype=torch.bfloat16):cached=model.encode_condition(field,raw,masks['body'],geometry,acquisition)
        for draw in range(plan['evaluation_draws']):
            noise=fixed_noise(row,masks['body'],draw,plan)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=sample_teacher(model,field,raw,masks['body'],geometry,acquisition,noise,nfe=plan['evaluation_nfe'],solver='heun',cached=cached)
            assert torch.isfinite(output).all() and not output[masks['body']<=0].any(),row['case']
            delta=output-mean;mean+=delta/(draw+1);m2+=delta*(output-mean)
            individual.append(dict(measure(output,truth,masks,row,loader),draw=draw))
            if progress:progress(case_index=case_index+1,total_cases=len(rows),draw=draw+1)
        records.append(measure(mean,truth,masks,row,loader))
        std=(m2/(plan['evaluation_draws']-1)).clamp_min(0).sqrt()
        variability.append(dict(case=row['case'],patient_key=row['patient_key'],
            body_mean_sample_std_ppm=float(std[masks['body']>0].mean()),liver_mean_sample_std_ppm=float(std[masks['liver']>0].mean())))
        del cached,field,raw,truth,masks,geometry,acquisition,mean,m2,noise,output,delta,std
    return dict(summarize(records),individual_samples=summarize(individual),variability=variability,
        nfe_per_sample=plan['evaluation_nfe'],draws=plan['evaluation_draws'],
        nfe_per_reconstruction=plan['evaluation_nfe']*plan['evaluation_draws'],solver='Heun with terminal Euler',
        output='mean of fixed source draws; no clipping; not calibrated posterior guarantee')
