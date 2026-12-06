from pathlib import Path
import os
import csv,json,random,collections,hashlib
HERE=Path(os.environ.get('QSM_DATASET', '.')).resolve()
rng=random.Random(2026120603)
dx=.72916668653488
grid=(dx,dx*2,dx*4)
candidates=list(csv.DictReader((HERE/'template_candidates.csv').open(encoding='utf-8-sig')))
donors=sorted(r['source_key'] for r in candidates if int(r['recon_rows'])==480)
assert len(set(donors))==13
rows=[dict(id=i,source='dicom',source_key=k,split='dicom_geometry',severity='normal',phenotype='normal',spacing_mm=[dx,dx,2.5]) for i,k in enumerate(donors,1)]
original=[]
for sev,counts in zip(['normal','mild','moderate','severe'],[[85,121,36],[51,73,21],[25,36,11],[8,12,4]]):
    n=sum(counts)
    phen=(['normal']*n if sev=='normal' else (['diffuse','speckled','tumor_like']*((n+2)//3))[:n])
    rng.shuffle(phen)
    for sp,num in zip(grid,counts):
        sub=[dict(source='original',source_key='original_abdominal_qsm_phantom',severity=sev,phenotype=phen.pop(),spacing_mm=[sp,sp,2.5]) for i in range(num)]
        original.extend(sub)
rng.shuffle(original)
# Stratify the split by severity and grid while retaining the exact sample counts.
groups=collections.defaultdict(list)
for r in original:groups[(r['severity'],r['spacing_mm'][0])].append(r)
for part,count in [('test',48),('validation',48)]:
    available={k:[r for r in g if not r.get('split')] for k,g in groups.items()}
    total=sum(map(len,available.values()));frac={k:len(g)*count/total for k,g in available.items()}
    sizes={k:int(v) for k,v in frac.items()}
    for k in sorted(sizes,key=lambda k:frac[k]-sizes[k],reverse=True)[:count-sum(sizes.values())]:sizes[k]+=1
    for k,g in available.items():
        for r in g[:sizes[k]]:r['split']=part
for i,r in enumerate(original,14):
    r.setdefault('split','train');r['id']=i;rows.append(r)
additional_cases=[
    ('normal','normal',1,'train'),('normal','normal',0,'validation'),
    ('mild','speckled',1,'train'),('moderate','tumor_like',2,'test')]
for sev,phen,level,part in additional_cases:
    sp=grid[level]
    rows.append(dict(id=len(rows)+1,source='original',source_key='original_abdominal_qsm_phantom',
                     severity=sev,phenotype=phen,spacing_mm=[sp,sp,2.5],split=part))
for r in rows:
    r['seed']=612060000+r['id']
    r['slice_thickness_reference_mm']=5
assert len(rows)==500 and len(set(r['seed'] for r in rows))==500
(HERE/'plan.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(collections.Counter(r['split'] for r in rows))
