from common_v2 import *
from predict_v2 import Predictor
from metrics_v2 import scores
import numpy as np,nibabel as nib,argparse,traceback
def panel_data(row,data,pred,truth=None):
 mask=data['mask'];center=row.get('center')
 if center is None:center=[int(np.argmax(mask.sum(tuple(j for j in range(3) if j!=i)))) for i in range(3)]
 arrays={'spacing':np.asarray(data['spacing'])};ref=data['reference']&mask
 for axis in range(3):
  sl=[slice(None)]*3;sl[axis]=center[axis];sl=tuple(sl)
  arrays[f'mag_{axis}']=data['magnitude'][sl];arrays[f'field_{axis}']=data['field'][sl];arrays[f'mask_{axis}']=mask[sl]
  for variant,a in pred.items():arrays[f'{variant}_{axis}']=((a-a[ref].mean())*mask)[sl]
  if truth is not None:arrays[f'truth_{axis}']=((truth-truth[ref].mean())*mask)[sl]
 return arrays,center
def main(name,seed):
 setup();verify();manifest=read(ROOT/'dataset_manifest.json');out=ROOT/'evaluations'/runname(name,seed);out.mkdir(parents=True,exist_ok=True);p=Predictor(name,seed)
 if (out/'complete.json').exists():assert read(out/'complete.json')['checkpoint_sha256']==p.identity['checkpoint_sha256'];return
 write(out/'identity.json',p.identity|dict(dataset_manifest_sha256=sha(ROOT/'dataset_manifest.json'),source_lock_sha256=sha(ROOT/'source_lock.json')))
 start=time.time();allrows=[];times=[];completed=0
 try:
  for row in manifest['cases']:
   statusfile=out/'case_metrics'/(row['case']+'.json')
   if statusfile.exists():allrows+=read(statusfile)['rows'];completed+=1;continue
   data=inputs(row);pred,t=p(data['field'],data['magnitude'],data['mask'],data['spacing'],data['b0']);times.append(t);truth=None;label=None
   if row['kind']=='real_base':
    for variant,a in pred.items():
     dest=out/'base_maps'/variant;dest.mkdir(parents=True,exist_ok=True);np.save(dest/(row['case']+'.npy'),a.astype('float32'))
   else:
    label=labels(row);truth=label['chi']
    if row['kind']=='real_delta':pred={v:a-np.load(out/'base_maps'/v/(row['base_case']+'.npy')) for v,a in pred.items()}
   keep3d=(row['kind']=='real_base' and row['condition']=='original') or (row['kind']=='absolute' and row['condition'] in ['clean','correlated'] and row['relation']=='aligned')
   if keep3d:
    for variant,a in pred.items():
     dest=out/'nifti'/variant;dest.mkdir(parents=True,exist_ok=True);nib.save(nib.Nifti1Image(a.astype('float32'),data['affine']),dest/(row['case']+'.nii.gz'))
   panels,center=panel_data(row,data,pred,truth);dest=out/'slices';dest.mkdir(exist_ok=True);np.savez_compressed(dest/(row['case']+'.npz'),**panels)
   values=[]
   if truth is not None:
    for variant,a in pred.items():
     for metrics in scores(a,truth,data,label):values.append({k:row.get(k) for k in ['case','kind','category','source','patient','relation','condition','shape_name','radius_mm','amplitude_ppm','core_fraction','core_valid_fraction']}|dict(model=name,seed=seed,variant=variant,**metrics))
   write(statusfile,dict(rows=values,center=center,timing=t,checkpoint_sha256=p.identity['checkpoint_sha256']));allrows+=values;completed+=1;clear_kernels()
   write(out/'status.json',dict(state='evaluating',completed=completed,total=len(manifest['cases']),seconds=time.time()-start,last_case=row['case'],updated=stamp()))
  assert completed==568
  keys=sorted(set().union(*(r.keys() for r in allrows)));csv_write(out/'per_case_metrics.csv',[{k:r.get(k) for k in keys} for r in allrows])
  if name=='xQSM':
   # New shared postprocessing comparator receives the full original 62-volume evaluation too.
   import eval_ri
   eval_ri.regression(p,out/'v1_62')
  write(out/'complete.json',dict(state='complete',input_volumes=completed,absolute_cases=160,real_pairs=384,real_bases=24,metric_rows=len(allrows),seconds=time.time()-start,updated=stamp(),**p.identity))
  write(out/'status.json',dict(state='complete',completed=completed,total=completed,seconds=time.time()-start,updated=stamp()))
 except Exception as e:write(out/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc(),updated=stamp()));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();main(a.model,a.seed)
