"""Matched development experiment, with immutable data/source provenance and EMA."""
from pathlib import Path
import argparse,copy,hashlib,json,math,os,sys,time,traceback
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;V2=ROOT.parent/'flow_v2_20261105'
sys.path.insert(0,str(V2))
from v2_common import read,write,digest,configure_gpu
from v2_loss import endpoint_loss,metrics
from v2_physics import Dipole
from v2_data import evaluation_noise
sys.path.insert(0,str(ROOT.parent/'flow_v3_contrast_20261106'))
from contrast_objective import region_indices,signed_contrast_errors
from raw_endpoint import DirectEndpointFlow,sample
from paired_initialization import initialize,shared_digest
DATA=ROOT/'paired_data';PACKETS=ROOT.parent/'upstream_calibrated_20261105/data/learning_packets'


def verify_release():
    release=read(ROOT/'training_release.json')
    for name,sha in release['files'].items():assert digest(ROOT/name)==sha,('source changed',name)
    for name,sha in release['inherited'].items():assert digest(ROOT.parent/name)==sha,('inherited source changed',name)
    assert read(DATA/'status.json')['state']=='complete'
    manifest=read(DATA/'manifest.json')
    assert manifest['data_release_sha256']==digest(ROOT/'data_release.json')
    assert manifest['source_manifest_sha256']==read(ROOT/'development_design.json')['source_manifest_sha256']
    return read(ROOT/'development_design.json'),manifest


class Loader:
    def __init__(self,manifest):
        self.records={r['case']:r for split in ['train','validation'] for r in manifest[split]}
        self.verified=set();self.regions={}

    def load(self,row,arm):
        src=PACKETS/row['relative_folder'];cache=DATA/row['relative_folder'];record=self.records[row['case']]
        if (row['case'],arm) not in self.verified:
            for name,key in [('chi.npy','paired_truth_sha256'),('masks.npz','paired_masks_sha256'),
                             ('geometry.npy','paired_geometry_sha256')]:assert digest(src/name)==record[key]
            if arm=='raw_gram':assert digest(cache/'gram_features.npy')==record['files']['gram_features.npy']
            else:assert digest(src/'matched.npy')==record['paired_field_condition_sha256']
            assert digest(cache/'acquisition.npy')==record['files']['acquisition.npy']
            self.verified.add((row['case'],arm))
        truth=torch.from_numpy(np.load(src/'chi.npy'))[None,None].cuda().float()
        with np.load(src/'masks.npz') as f:
            masks={name:torch.from_numpy(f[name].copy())[None,None].cuda().float() for name in f.files}
            if row['case'] not in self.regions:
                self.regions[row['case']]=region_indices(f['lesion'],f['liver'],row['spacing_mm'])
        geometry=torch.from_numpy(np.load(src/'geometry.npy'))[None].cuda().float()
        acquisition=torch.from_numpy(np.load(cache/'acquisition.npy'))[None].cuda().float()
        if arm=='raw_gram':
            features=torch.from_numpy(np.load(cache/'gram_features.npy'))[None].cuda().float()
            condition=torch.cat([features,masks['body']],1)
        else:condition=torch.from_numpy(np.load(src/'matched.npy'))[None].cuda().float()
        assert condition.shape[-3:]==truth.shape[-3:]
        assert torch.equal(condition[:,-1:] if arm=='raw_gram' else condition[:,4:5],masks['body'])
        return condition,truth,masks,geometry,acquisition


def summarize(records):
    keys=['body_mae_ppm','liver_mae_ppm','liver_bias_ppm','liver_p95_abs_error_ppm','lesion_mae_ppm',
          'lesion_contrast_mae_ppm','synthetic_focal_excess_fraction_gt_0p2ppm','primary_score']
    patients=[]
    for key in sorted({r['patient_key'] for r in records}):
        row=dict(patient_key=key)
        for metric in keys:
            values=[r[metric] for r in records if r['patient_key']==key and r[metric] is not None]
            row[metric]=float(np.mean(values)) if values else None
        patients.append(row)
    means={};counts={}
    for metric in keys:
        values=[r[metric] for r in patients if r[metric] is not None]
        means[metric]=float(np.mean(values)) if values else None;counts[metric]=len(values)
    return dict(patient_means=means,patient_counts=counts,patients=patients,records=records)


@torch.no_grad()
def evaluate(model,rows,loader,arm):
    model.eval();records=[]
    for row in rows:
        condition,truth,masks,geometry,acquisition=loader.load(row,arm)
        noise=evaluation_noise(row,masks['body'],.05,'white')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=sample(model,condition,masks['body'],geometry,acquisition,noise,nfe=2)
        assert torch.isfinite(output).all()
        result=metrics(output,truth,masks)
        regions,count,missing=loader.regions[row['case']]
        errors=[float(x) for x in signed_contrast_errors(output,truth,regions)]
        result.update(case=row['case'],patient_key=row['patient_key'],scenario=row['scenario'],nfe=2,
            lesion_components=count,lesion_components_without_ring=missing,signed_lesion_contrast_errors_ppm=errors,
            lesion_contrast_mae_ppm=float(np.mean(np.abs(errors))) if errors else None,
            primary_score=result['body_mae_ppm']+result['liver_mae_ppm']+.25*result['liver_p95_abs_error_ppm'])
        records.append(result)
    return summarize(records)


def save(path,value):
    temporary=path.with_name(path.name+'.tmp');torch.save(value,temporary);os.replace(temporary,path)


def main(args):
    design,paired=verify_release();manifest=read(V2/'learning_manifest.json')
    assert args.arm in design['arms'] and args.seed in design['seeds']
    assert digest(V2/'learning_manifest.json')==design['source_manifest_sha256']
    assert read(ROOT/'imported_native_preflight.json')['state']=='complete'
    dest=ROOT/'training'/f'{args.arm}_seed{args.seed}';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'complete.json').exists(),'Completed run must not be restarted'
    assert args.resume or not (dest/'started.json').exists(),'Explicit inspected resume required'
    lease,environment=configure_gpu()
    provenance=dict(training_release_sha256=digest(ROOT/'training_release.json'),data_manifest_sha256=digest(DATA/'manifest.json'))
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    model=initialize(DirectEndpointFlow(27 if args.arm=='raw_gram' else 7,checkpoint_blocks=True),args.seed)
    common_init=shared_digest(model);model.cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=design['learning_rate'],weight_decay=design['weight_decay'])
    generator=torch.Generator(device='cuda').manual_seed(args.seed+70000)
    loader=Loader(paired)
    train,validation=manifest['train'],manifest['validation']
    updates=0;best=math.inf;history=[];elapsed=0.;draw_hash=hashlib.sha256()
    if args.resume:
        old=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        assert old['provenance']==provenance
        model.load_state_dict(old['model']);ema.load_state_dict(old['ema']);optimizer.load_state_dict(old['optimizer'])
        generator.set_state(old['generator_state']);updates=old['updates'];best=old['best'];history=old['history'];elapsed=old['seconds']
        # Draw hash is an explicit hash chain, so restart preserves its audit state.
        draw_chain=old['draw_chain']
    else:
        draw_chain='initial'
        write(dest/'started.json',dict(pid=os.getpid(),started_unix=time.time(),arm=args.arm,seed=args.seed,
            environment=environment,shared_initial_weights_sha256=common_init,provenance=provenance,
            parameters=sum(p.numel() for p in model.parameters()),source='random per-module paired initialization'))
    total=design['epochs']*len(train);start=time.time()
    def checkpoint():
        save(dest/'last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
            generator_state=generator.get_state(),updates=updates,best=best,history=history,draw_chain=draw_chain,
            seconds=elapsed+time.time()-start,provenance=provenance))
    while updates<total:
        epoch,position=divmod(updates,len(train))
        order=np.random.default_rng(args.seed+epoch).permutation(len(train));row=train[int(order[position])]
        model.train();optimizer.zero_grad(set_to_none=True)
        condition,truth,masks,geometry,acquisition=loader.load(row,args.arm)
        if updates<design['warmup_updates']:lr=design['learning_rate']*(updates+1)/design['warmup_updates']
        else:
            progress=(updates-design['warmup_updates'])/(total-design['warmup_updates'])
            lr=design['minimum_learning_rate']+.5*(design['learning_rate']-design['minimum_learning_rate'])*(1+math.cos(math.pi*progress))
        for group in optimizer.param_groups:group['lr']=lr
        t=torch.rand((1,),device='cuda',generator=generator)
        z0=torch.randn(truth.shape,device='cuda',generator=generator)*design['noise_sigma_ppm']*masks['body']
        draw_chain=hashlib.sha256(draw_chain.encode()+row['case'].encode()+t.cpu().numpy().tobytes()+generator.get_state().cpu().numpy().tobytes()).hexdigest()
        state=(1-t.reshape(1,1,1,1,1))*z0+t.reshape(1,1,1,1,1)*truth
        op=Dipole(row['shape'],row['spacing_mm'],row['b0'])
        with torch.autocast('cuda',dtype=torch.bfloat16):output=model(state,condition,masks['body'],t,geometry,acquisition)
        loss,parts=endpoint_loss(output,truth,masks,row['spacing_mm'],op)
        assert torch.isfinite(loss),(row['case'],updates)
        loss.backward();gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),design['gradient_clip_norm'],error_if_nonfinite=True))
        loss_value=float(loss.detach());optimizer.step();updates+=1
        decay=min(design['ema_decay_maximum'],1-1/(updates+1))
        with torch.no_grad():
            for target,current in zip(ema.parameters(),model.parameters()):target.lerp_(current,1-decay)
            for target,current in zip(ema.buffers(),model.buffers()):target.copy_(current)
        del condition,truth,masks,geometry,acquisition,t,z0,state,op,output,loss,parts
        optimizer.zero_grad(set_to_none=True)
        validation_due=updates%len(train)==0 and ((epoch+1)%design['validation_every_epochs']==0 or updates==total)
        if updates%26==0:
            if not validation_due:checkpoint()
            write(dest/'status.json',dict(state='running',stage='training',pid=os.getpid(),updates=updates,total_updates=total,
                epoch=epoch+1,loss=loss_value,gradient_norm=gradient,learning_rate=lr,seconds=elapsed+time.time()-start,updated_unix=time.time()))
        if validation_due:
            write(dest/'status.json',dict(state='running',stage='validation',pid=os.getpid(),updates=updates,total_updates=total,updated_unix=time.time()))
            evaluation=evaluate(ema,validation,loader,args.arm);score=evaluation['patient_means']['primary_score']
            entry=dict(epoch=epoch+1,updates=updates,ema_score=score,ema_metrics=evaluation['patient_means'],seconds=elapsed+time.time()-start)
            history.append(entry)
            if score<best:
                best=score
                save(dest/'best.pt',dict(model=ema.state_dict(),arm=args.arm,seed=args.seed,updates=updates,score=score,
                    uses_ema=True,provenance=provenance,noise_sigma_ppm=design['noise_sigma_ppm'],source_prior='zero mean white Gaussian'))
                write(dest/'best_validation.json',dict(**evaluation,updates=updates,epoch=epoch+1))
            write(dest/'history.json',history);checkpoint();print(json.dumps(entry),flush=True)
    complete=dict(state='complete',arm=args.arm,seed=args.seed,pid=os.getpid(),updates=updates,epochs=design['epochs'],
        best_validation_score=best,seconds=elapsed+time.time()-start,checkpoint_sha256=digest(dest/'best.pt'),
        shared_initial_weights_sha256=common_init,draw_chain=draw_chain,provenance=provenance,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),finished_unix=time.time())
    write(dest/'complete.json',complete);write(dest/'status.json',complete)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True,choices=['raw_gram','fitted_field'])
    parser.add_argument('--seed',required=True,type=int);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    try:main(args)
    except Exception as error:
        write(ROOT/'training'/f'{args.arm}_seed{args.seed}'/'status.json',dict(state='failed',pid=os.getpid(),
            error=repr(error),traceback=traceback.format_exc(),updated_unix=time.time()))
        raise
