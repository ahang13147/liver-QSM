"""Frozen old V2 at teacher sampling budget; no training or checkpoint reselection."""
from pathlib import Path
import argparse,gc,hashlib,os,sys,time,traceback
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;V2=ROOT.parent/'flow_v2_20261105'
sys.path.insert(0,str(V2));sys.path.insert(0,str(ROOT.parent/'flow_v3_contrast_20261106'))
from v2_common import read,write,digest,configure_gpu,PACKETS
from v2_model import EndpointFlow,make_noise,sample
from v2_data import load_packet,evaluation_noise
from v2_loss import metrics
from contrast_objective import region_indices,signed_contrast_errors
METRICS=['body_mae_ppm','liver_mae_ppm','liver_bias_ppm','liver_p95_abs_error_ppm','lesion_mae_ppm',
    'lesion_contrast_mae_ppm','synthetic_focal_excess_fraction_gt_0p2ppm','primary_score']


def summarize(records):
    patients=[]
    for key in sorted({r['patient_key'] for r in records}):
        row=dict(patient_key=key)
        for metric in METRICS:
            values=[r[metric] for r in records if r['patient_key']==key and r[metric] is not None]
            row[metric]=float(np.mean(values)) if values else None
        patients.append(row)
    means={};counts={}
    for metric in METRICS:
        values=[r[metric] for r in patients if r[metric] is not None]
        means[metric]=float(np.mean(values)) if values else None;counts[metric]=len(values)
    return dict(patient_means=means,patient_counts=counts,patients=patients,records=records)


def measure(output,truth,masks,row,regions):
    result=metrics(output,truth,masks);indices,count,missing=regions
    errors=[float(x) for x in signed_contrast_errors(output,truth,indices)]
    result.update(case=row['case'],patient_key=row['patient_key'],scenario=row['scenario'],
        lesion_components=count,lesion_components_without_ring=missing,signed_lesion_contrast_errors_ppm=errors,
        lesion_contrast_mae_ppm=float(np.mean(np.abs(errors))) if errors else None,
        primary_score=result['body_mae_ppm']+result['liver_mae_ppm']+.25*result['liver_p95_abs_error_ppm'])
    return result


def fixed_noise(row,mask,draw,sigma,kind):
    if draw==0:return evaluation_noise(row,mask,sigma,kind)
    seed=int(hashlib.sha256(f"quality-teacher-fixed:{row['case']}:{draw}".encode()).hexdigest()[:8],16)
    generator=torch.Generator(device=mask.device).manual_seed(seed)
    return make_noise(mask.shape,mask,generator,sigma,kind)


class CachedModel:
    def __init__(self,model,cached):self.model=model;self.cached=cached
    def encode_condition(self,condition,geometry):return self.cached
    def __call__(self,*args,**kwargs):return self.model(*args,**kwargs)


def process(pid):
    p=Path('/proc')/str(pid)/'cmdline'
    return p.read_bytes().replace(b'\x00',b' ').decode() if p.exists() else ''


@torch.no_grad()
def main(seed):
    out=ROOT/f'reference_seed{seed}';out.mkdir(exist_ok=True)
    assert not (out/'started.json').exists(),'Inspect prior process; never implicitly restart'
    release=read(ROOT/'reference_release.json');plan=read(ROOT/'reference_plan.json')
    for name,sha in release['files'].items():assert digest(ROOT/name)==sha,name
    for name,sha in release['inherited'].items():assert digest(ROOT.parent/name)==sha,name
    assert seed in plan['seeds']
    def status(stage,**kw):write(out/'status.json',dict(state='running',stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw))
    write(out/'started.json',dict(pid=os.getpid(),started_unix=time.time(),release_sha256=digest(ROOT/'reference_release.json')))
    while True:
        transfer=read(ROOT/'reference_inputs/status.json')
        if transfer['state']=='complete':break
        assert transfer['state']!='failed' and 'pull_reference_inputs.py' in process(transfer['pid']),transfer
        status('waiting_for_verified_reference_inputs');time.sleep(20)
    expected=read(ROOT/'reference_input_plan.json')['files']
    for name,sha in expected.items():assert digest(PACKETS/name)==sha,name
    lease,environment=configure_gpu();start=time.time()
    checkpoint_path=V2/'training'/f'endpoint_v2_seed{seed}'/'best.pt'
    assert digest(checkpoint_path)==plan['checkpoint_sha256'][str(seed)]
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    model=EndpointFlow().cuda().eval().requires_grad_(False);model.load_state_dict(checkpoint['model']);del checkpoint
    rows=read(V2/'learning_manifest.json')['validation'];assert len(rows)==20
    records={name:[] for name in plan['noise_variants']};individual={name:[] for name in records};variability={name:[] for name in records}
    reproduce=[]
    for case_index,row in enumerate(rows):
        status('evaluating',case_index=case_index+1,total_cases=len(rows),case=row['case'])
        condition,truth,masks,geometry=load_packet(row)
        regions=region_indices(masks['lesion'][0,0].cpu().numpy(),masks['liver'][0,0].cpu().numpy(),row['spacing_mm'])
        with torch.autocast('cuda',dtype=torch.bfloat16):cached=CachedModel(model,model.encode_condition(condition,geometry))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=sample(cached,condition,geometry,fixed_noise(row,masks['body'],0,.05,'white'),nfe=2,solver='euler')
        reproduce.append(measure(pred,truth,masks,row,regions));del pred
        for variant,config in plan['noise_variants'].items():
            mean=torch.zeros_like(truth);m2=torch.zeros_like(truth)
            for draw in range(plan['draws']):
                noise=fixed_noise(row,masks['body'],draw,config['sigma'],config['kind'])
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=sample(cached,condition,geometry,noise,nfe=plan['nfe'],solver='heun')
                assert torch.isfinite(pred).all() and not pred[masks['body']<=0].any()
                individual[variant].append(dict(measure(pred,truth,masks,row,regions),draw=draw))
                delta=pred-mean;mean+=delta/(draw+1);m2+=delta*(pred-mean)
                status('evaluating',case_index=case_index+1,total_cases=len(rows),case=row['case'],variant=variant,draw=draw+1)
            records[variant].append(measure(mean,truth,masks,row,regions))
            std=(m2/(plan['draws']-1)).clamp_min(0).sqrt()
            variability[variant].append(dict(case=row['case'],patient_key=row['patient_key'],
                body_mean_sample_std_ppm=float(std[masks['body']>0].mean()),liver_mean_sample_std_ppm=float(std[masks['liver']>0].mean())))
            del mean,m2,std,noise,pred,delta
        del condition,truth,masks,geometry,regions,cached;gc.collect();torch.cuda.empty_cache()
    reproduced=summarize(reproduce);frozen=read(ROOT/'reference_frozen_v2.json')['seeds'][str(seed)];checks=[]
    for metric in METRICS:
        tol=plan['cross_hardware_focal_tolerance'] if metric=='synthetic_focal_excess_fraction_gt_0p2ppm' else plan['cross_hardware_ppm_tolerance']
        difference=abs(reproduced['patient_means'][metric]-frozen[metric])
        checks.append(dict(metric=metric,absolute_difference=difference,tolerance=tol,passed=difference<=tol))
    result=dict(state='complete_reference_only' if all(r['passed'] for r in checks) else 'completed_reproduction_mismatch',seed=seed,
        environment=environment,seconds=time.time()-start,checkpoint_sha256=digest(checkpoint_path),
        release_sha256=digest(ROOT/'reference_release.json'),reproduced_two_nfe=summarize(reproduce),reproduction_checks=checks,
        variants={name:dict(summarize(records[name]),individual_samples=summarize(individual[name]),variability=variability[name]) for name in records},
        nfe_per_draw=plan['nfe'],draws=plan['draws'],nfe_per_mean_reconstruction=plan['nfe']*plan['draws'],
        checkpoint_reselected=False,model_trained=False,clinical_accuracy_established=False,finished_unix=time.time())
    write(out/'results.json',result);write(out/'status.json',dict(state=result['state'],pid=os.getpid(),finished_unix=time.time(),results_sha256=digest(out/'results.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int);args=p.parse_args()
    try:main(args.seed)
    except Exception as error:
        write(ROOT/f'reference_seed{args.seed}'/'status.json',dict(state='failed',pid=os.getpid(),error=repr(error),traceback=traceback.format_exc(),updated_unix=time.time()));raise
