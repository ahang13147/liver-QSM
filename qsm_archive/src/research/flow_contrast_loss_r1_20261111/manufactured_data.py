"""Separate measured-input tensors from manufactured supervision and split policy."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from scipy import ndimage as ndi


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def checked_file(root,spec):
    root=Path(root).resolve();path=(root/spec['path']).resolve()
    assert root in path.parents and sha(path)==spec['sha256'],spec['path']
    return path


@dataclass(frozen=True)
class ModelInputs:
    field: torch.Tensor
    raw: torch.Tensor
    echoes: torch.Tensor
    body: torch.Tensor
    geometry: torch.Tensor
    acquisition: torch.Tensor
    spacing_mm: tuple
    b0: tuple
    echo_times_s: tuple
    center_frequency_hz: float

    def teacher_arguments(self):
        return dict(field=self.field,raw=self.raw,body=self.body,geometry=self.geometry,acquisition=self.acquisition)


@dataclass(frozen=True)
class Supervision:
    chi: torch.Tensor
    source_body: torch.Tensor
    reference: torch.Tensor
    unit: torch.Tensor
    core: torch.Tensor
    control: torch.Tensor
    delta_chi: torch.Tensor
    amplitude_ppm: float


def build_index(raw,fitted,raw_sha256,fitted_sha256,expected_world_counts):
    assert raw['state']=='raw_observation_bank_complete_field_fit_pending'
    assert fitted['state']=='world_field_fits_complete_pending_physics_and_visual_review' and fitted['normal_repeat_exact']
    # This index establishes input availability only. It does not authorize a
    # training launch or assert that the prior/field/truth review passed.
    fit={r['case']:r for r in fitted['records']};worlds={r['world']:r for r in raw['worlds']}
    assert len(fit)==len(fitted['records'])
    records=[];pairs={}
    for row in raw['records']:
        assert row['split'] in expected_world_counts and row['kind'] in ['simple','freeform']
        fit_key=row.get('identical_normal_reuses_case',row['case']);f=fit[fit_key]
        assert f['state']=='input_only_fit_complete_pending_review'
        for name in ['echo_signal.npy','input_support.npy','geometry.npy','acquisition.json']:
            assert f['input_files'][name]==row['files'][name],(row['case'],name)
        assert f['acquisition']==row['acquisition']
        raw_folder=Path(row['relative_folder']);fit_folder=Path(f['relative_folder'])
        def source(name):return dict(path=(raw_folder/name).as_posix(),sha256=row['files'][name])
        def output(name):return dict(path=(fit_folder/name).as_posix(),sha256=f['files'][name])
        shared=Path('observations01/worlds')/row['world']/'shared_truth.npz'
        record=dict(case=row['case'],world=row['world'],kind=row['kind'],split=row['split'],amplitude_ppm=row['extra_contrast_ppm'],
                    input_files=dict(field=output('matched.npy'),fit_geometry=output('geometry.npy'),raw=source('gram_features.npy'),
                                     echoes=source('echo_signal.npy'),body=source('input_support.npy'),geometry=source('geometry.npy'),
                                     acquisition=source('acquisition.npy'),metadata=source('acquisition.json')),
                    supervision_files=dict(chi=source('chi.npy'),masks=source('truth_masks.npz'),physics=source('physics_truth.npz'),
                                           shared=dict(path=shared.as_posix(),sha256=worlds[row['world']]['files']['shared_truth.npz'])))
        assert all(Path(value['path']).name!='heldout_echo.npy' for value in record['input_files'].values())
        key=(row['world'],row['extra_contrast_ppm']);pairs.setdefault(key,{})
        assert row['kind'] not in pairs[key];pairs[key][row['kind']]=record
        records.append(record)
    for key,pair in pairs.items():
        assert set(pair)=={'simple','freeform'},key
        a,b=pair['simple'],pair['freeform'];assert a['split']==b['split']
        for name in ['geometry','acquisition','body']:
            assert a['input_files'][name]['sha256']==b['input_files'][name]['sha256'],(key,name)
        if key[1]==0:
            assert a['input_files']==b['input_files'],('Normal controls differ',key)
    for split,count in expected_world_counts.items():
        split_records=[r for r in records if r['split']==split]
        assert len({r['world'] for r in split_records})==count
        for world in {r['world'] for r in split_records}:
            for kind in ['simple','freeform']:
                assert sorted(r['amplitude_ppm'] for r in split_records if r['world']==world and r['kind']==kind)==[-.4,0.,.1,.4]
    return dict(schema='manufactured-training-index-v1',records=records,world_counts=expected_world_counts,
                raw_complete_sha256=raw_sha256,fitting_complete_sha256=fitted_sha256,
                training_launched=False,model_quality_established=False,independent_patients=0)


def training_records(index,kind):
    assert kind in ['simple','freeform']
    records=[r for r in index['records'] if r['split']=='train' and r['kind']==kind]
    assert len(records)==4*index['world_counts']['train']
    return sorted(records,key=lambda r:(r['world'],r['amplitude_ppm']))


def load_inputs(root,record,device='cpu'):
    specs=record['input_files']
    assert set(specs)=={'field','fit_geometry','raw','echoes','body','geometry','acquisition','metadata'}
    arrays={name:np.load(checked_file(root,specs[name]),allow_pickle=False) for name in specs if name!='metadata'}
    meta=read(checked_file(root,specs['metadata']));shape=tuple(meta['shape'])
    assert meta['echo_indices']==[0,1,2,4,5] and not meta['heldout_echo_used'] and not meta['chi_or_target_mask_used']
    field=arrays['field'];body=arrays['body'];raw=arrays['raw'];echoes=arrays['echoes']
    assert field.shape==(7,*shape) and raw.shape==(26,*shape) and echoes.shape==shape+(5,)
    assert body.shape==shape and body.dtype==bool and body.any() and echoes.dtype==np.complex64
    assert np.array_equal(field[4]>.5,body)
    assert np.array_equal(arrays['geometry'],arrays['fit_geometry']) and arrays['geometry'].shape==(6,)
    spacing=np.asarray(meta['spacing_mm'],'float64');b0=np.asarray(meta['b0'],'float64');times=np.asarray(meta['echo_times_s'],'float64')
    assert np.array_equal(arrays['geometry'],np.concatenate([np.log(spacing),b0]).astype('float32'))
    assert np.all(spacing>0) and np.isclose(np.linalg.norm(b0),1.,rtol=0,atol=1e-12) and np.all(np.diff(times)>0)
    assert arrays['acquisition'].shape==(11,) and times.shape==(5,) and times[0]>0
    assert np.isfinite(meta['center_frequency_hz']) and meta['center_frequency_hz']>0
    t=torch.from_numpy(times.astype('float32'));f=torch.tensor(meta['center_frequency_hz'],dtype=torch.float32)
    encoded=torch.cat([1000*t,2*torch.pi*f*1e-6*t,(f*1e-6).reshape(1)]).numpy()
    assert np.allclose(arrays['acquisition'],encoded,rtol=0,atol=1e-5),'Acquisition vector disagrees with TE/frequency'
    for name,array in arrays.items():assert np.isfinite(array).all(),name
    def tensor(array):return torch.from_numpy(np.ascontiguousarray(array)).to(device=device)
    return ModelInputs(field=tensor(field.astype('float32'))[None],raw=tensor(raw.astype('float32'))[None],
                       echoes=tensor(np.moveaxis(echoes,-1,0))[None],body=tensor(body.astype('float32'))[None,None],
                       geometry=tensor(arrays['geometry'].astype('float32'))[None],acquisition=tensor(arrays['acquisition'].astype('float32'))[None],
                       spacing_mm=tuple(spacing),b0=tuple(b0),echo_times_s=tuple(times),center_frequency_hz=float(meta['center_frequency_hz']))


def load_supervision(root,record,inputs):
    specs=record['supervision_files'];assert set(specs)=={'chi','masks','physics','shared'}
    chi=np.load(checked_file(root,specs['chi']),allow_pickle=False)
    with np.load(checked_file(root,specs['masks']),allow_pickle=False) as masks:
        body=masks['source_support'];reference=masks['reference_region']
    with np.load(checked_file(root,specs['physics']),allow_pickle=False) as physics:delta=physics['delta_chi_ppm']
    with np.load(checked_file(root,specs['shared']),allow_pickle=False) as shared:
        unit=shared['unit_'+record['kind']];assert np.array_equal(reference,shared['reference_region'])
    assert chi.shape==body.shape==reference.shape==unit.shape==delta.shape==tuple(inputs.body.shape[-3:])
    assert body.dtype==reference.dtype==bool and body.any() and reference.any() and not reference[~body].any()
    assert np.isfinite(chi).all() and np.isfinite(unit).all() and not chi[~body|reference].any()
    assert np.array_equal(delta,np.float32(record['amplitude_ppm'])*unit)
    core=(unit>=.5)&body&~reference
    distance=ndi.distance_transform_edt(unit<.05,sampling=inputs.spacing_mm)
    control=(unit<.05)&body&~reference&(distance>=2.)
    assert core.any() and control.any()
    def tensor(array):return torch.from_numpy(np.ascontiguousarray(array,dtype='float32')).to(device=inputs.body.device)[None,None]
    return Supervision(chi=tensor(chi),source_body=tensor(body),reference=tensor(reference),unit=tensor(unit),
                       core=tensor(core),control=tensor(control),delta_chi=tensor(delta),amplitude_ppm=float(record['amplitude_ppm']))
