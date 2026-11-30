"""Untrained operator-aware CFM prototype; current sealed runs do not import this.

The dynamic branch changes learned features, never projects the state onto a
fitted field or treats dephased echoes as zero. The outer flow/sampler is intact.
"""
from pathlib import Path
import sys
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
for name in ['flow_v2_20261105','raw_echo_flow_20261107','flow_quality_teacher_20261107']:
    sys.path.insert(0,str(ROOT.parent/name))
from teacher_model import QualityTeacher
from v2_physics import Dipole
from state_echo_math import dephase_gram


def make_operators(geometry,shape,device):
    assert geometry.ndim==2 and geometry.shape[1]==6
    parameters=geometry.detach().float().cpu()
    return [Dipole(shape,g[:3].exp().tolist(),g[3:].tolist(),device=device,pad_factor=2) for g in parameters]


def state_features(state,raw,body,acquisition,operators,mode):
    assert mode in ['dynamic','static'] and len(operators)==len(state)
    assert raw.shape[1]==26 and acquisition.shape==(len(state),11)
    # Both controls evaluate the same operator; static mode discards its value.
    # This is a mechanistic control, not an optimized deployment path.
    with torch.autocast(device_type=state.device.type,enabled=False):
        field=torch.cat([operator.forward(state[i:i+1].float()*body[i:i+1]) for i,operator in enumerate(operators)],0)
        if mode=='dynamic':
            gram=dephase_gram(raw,field,acquisition[:,5:10])
        else:
            field=torch.zeros_like(field);gram=raw.float()
        return torch.cat([field,gram],1)*body


class DynamicPhysicsTeacher(QualityTeacher):
    def __init__(self,width=32,checkpoint_blocks=True,mode='dynamic'):
        assert mode in ['dynamic','static']
        super().__init__(width=width,checkpoint_blocks=checkpoint_blocks,conditioning='hybrid')
        self.physics_mode=mode
        widths=[width,2*width,4*width,6*width]
        self.dynamic_stem=nn.Sequential(nn.Conv3d(27,width,1),nn.GroupNorm(4,width),nn.SiLU(),
                                        nn.Conv3d(width,width,3,padding=1,padding_mode='replicate'),nn.SiLU())
        self.dynamic_down=nn.ModuleList([nn.Sequential(nn.Conv3d(widths[i],widths[i+1],3,stride=(2,2,1) if i==0 else 2,padding=1),
                                                       nn.GroupNorm(4,widths[i+1]),nn.SiLU()) for i in range(3)])
        self.dynamic_projection=nn.ModuleList([nn.Conv3d(w,w,1) for w in widths])
        for layer in self.dynamic_projection:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def load_teacher(self,parameters):
        result=self.load_state_dict(parameters,strict=False)
        assert not result.unexpected_keys and result.missing_keys
        assert all(name.startswith(('dynamic_stem.','dynamic_down.','dynamic_projection.')) for name in result.missing_keys)
        return result

    def encode_condition(self,field,raw,body,geometry,acquisition):
        features,embedding=super().encode_condition(field,raw,body,geometry,acquisition)
        operators=make_operators(geometry,field.shape[-3:],field.device)
        return features,embedding,operators

    def forward(self,state,field,raw,body,time,geometry,acquisition,cached=None):
        state=state*body
        features,embedding,operators=self.encode_condition(field,raw,body,geometry,acquisition) if cached is None else cached
        residual=state_features(state,raw,body,acquisition,operators,self.physics_mode)
        values=[self.call(self.dynamic_stem,residual)]
        for down in self.dynamic_down:values.append(self.call(down,values[-1]))
        augmented=[original+self.call(project,value) for original,project,value in zip(features,self.dynamic_projection,values)]
        return super().forward(state,field,raw,body,time,geometry,acquisition,cached=(augmented,embedding))
