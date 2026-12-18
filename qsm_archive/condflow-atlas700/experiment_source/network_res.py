"""Frozen architecture file is imported read-only. The 2nd arm only adds a zero-initialized native branch."""
from common_res import *
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(V))
from modules.config import load_model
from schedulers.flow_matching_scheduler import FlowMatchScheduler
P=load(ROOT/'plan.json')
SEED=P['seed']
NN=P['steps']
ORIG={
'train_cond.py':'06c219102e46151f159f0775e772aac08abd852b9dddbcaad64e14953ed09d1e',
'dataset_cond.py':'cd7f7aa4a5712b1a688b68069142218f239264c697b0b34e770032404bea1861',
'config/model_cond_v3.json':'25a4bdcaced860f2905c6007c128b7c3e6a0ce93d5dba9e88a4a914216ecd642',
'modules/model_blocks.py':'34259fcdf09f5bdb5d0eff9821dfcdc34d0c73960d9b564d6cf73a64549fb2c0',
'modules/unet3d.py':'136322c630f39b7b347ac974e295941d4b147533f3fcdcf5f8f4c70fbedfd631',
'modules/config.py':'20fedca1641164c998e011a5f395c5d2503e27bc5124df0987cfb1ac002cd731',
'modules/normalization.py':'667a6735f36e32225bdbf6d1edd76de55569e5263394e9dae4550593d8626325',
'schedulers/flow_matching_scheduler.py':'700e38aebc2611e3c3cfe4809419cf026e1794bb26eb4f635353cdc68cdb0f48',
'inference_cond.py':'86b4af0bab4ac3588628dceeaa3b6843819128ee37c8c3853a7f5b6b32e5b53b'}
TAGS=('I00','T00','T01','B00','B01')
def seedfix(seed=SEED):
    import random
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
def high(x):
    # Unit-gain bypass around encoder. Subtract a local mean from the added residual only.
    return x-F.avg_pool3d(F.pad(x,(0,0,1,1,1,1),mode='replicate'),kernel_size=(3,3,1),stride=1)
class Fine(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv3d(9,20,(3,3,1),padding=(1,1,0)),nn.SiLU(),
            nn.Conv3d(20,20,3,padding=1),nn.SiLU(),nn.Conv3d(20,12,(3,3,1),padding=(1,1,0)),nn.SiLU(),
            nn.Conv3d(12,1,1,bias=False))
        nn.init.zeros_(self.conv[-1].weight)
    def forward(self,x,v,t,space):
        scale=(space/space[:,2:3]).log()[:,:2]
        sigma=(t.float()+1)/1000.
        desc=torch.cat([sigma[:,None],scale],1)[:,:,None,None,None].expand(-1,-1,*x.shape[-3:])
        f=torch.cat([x,v,high(x[:,1:]),desc],1)
        return high(self.conv(f).float())
def full_velocity(net,x,t,pos):
    """Same v4 blocks. Choose the high-resolution gate by decoder stage, not by pre-cat width.
    Original finest and second finest stages both entered at 128 channels. The old 64 gate was unused.
    Keep the old last-stage spectral logits as a constant offset + a trainable 32^3 correction."""
    from modules.unet3d import get_timestep_embedding
    emb=net.time_embed(get_timestep_embedding(t,net.block_out_channels[0]).to(x.dtype))+net.pos_proj(pos).to(x.dtype)
    h=net.conv_in(x); skips=[h]
    for down in net.down_blocks:
        h,res=down(hidden_states=h,temb=emb,context=None)
        skips.extend(res)
    h=net.middle_block(hidden_states=h,temb=emb,context=None)
    for j,up in enumerate(net.up_blocks):
        n=len(up.resnets);res=skips[-n:];skips=skips[:-n]
        if j==len(net.up_blocks)-1:
            assert h.shape[-3:]==x.shape[-3:] and h.shape[1]==128
            h=net.backbone_mod_64(h)
            def logit(q):return F.interpolate(q,size=h.shape[2:],mode='trilinear',align_corners=False)
            w=(logit(net.high_base)+logit(net.skip_mod_64.mask_param)).sigmoid()
            w=torch.fft.ifftshift(w,dim=(-3,-2,-1))
            def mod(q):
                axes=(-3,-2,-1)
                return torch.fft.ifftn(torch.fft.fftn(q.float(),dim=axes)*w,dim=axes).real.to(q.dtype)
            res=[mod(q) for q in res]
        elif h.shape[1]==128:
            h=net.backbone_mod_128(h)
            res=[net.skip_mod_128(q) for q in res]
        else:assert h.shape[1]==256
        h=up(hidden_states=h,res_hidden_states_list=res,temb=emb,context=None)
    assert not skips
    return net.out(h)
class Model(nn.Module):
    def __init__(self,tag):
        super().__init__()
        assert tag in TAGS
        for name,h in ORIG.items():pin(V/name,h)
        self.net=load_model(str(V/'config/model_cond_v3.json'))
        self.net.load_state_dict(torch.load(pin(PARENT,H0),map_location='cpu',weights_only=True),strict=True)
        # Historical AttentionBlock defines proj_attn but never calls it. Remain compatible
        # with strict state_dict loading without optimizing an unused projection.
        for key,param in self.net.named_parameters():
            # Time conditioning is injected by AdaGroupNorm. The separate temb expression
            # in ResnetBlock is evaluated, then discarded by the historical forward.
            if any(q in key for q in ('.proj_attn.','.time_emb_proj.')):param.requires_grad_(False)
        self.route=tag!='I00'
        if self.route:
            assert not torch.count_nonzero(self.net.skip_mod_64.mask_param).item()
            self.net.register_buffer('high_base',self.net.skip_mod_128.mask_param.detach().clone())
            self.net.backbone_mod_64.load_state_dict(self.net.backbone_mod_128.state_dict())
        self.extra=Fine() if tag[-1]=='1' else None
        assert all(w.dtype==torch.float32 for w in self.parameters())
    def forward(self,x,t,pos,space):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=(full_velocity(self.net,x,t,pos) if self.route else self.net(x=x,timesteps=t,position_labels=pos)).float()
            if self.extra is not None:v=v+self.extra(x,v,t,space)
        return v
def window(n,dev):
    p=torch.arange(n,device=dev,dtype=torch.float32)
    return torch.sin((torch.minimum(p+.5,n-.5-p)/16.).clamp(max=1.)*(math.pi/2))**2
def weight_xy(n,dev):
    a=window(n,dev)
    return (a[:,None]*a[None,:])[None,None,:,:,None]
def dip_kernel(shape,vox,b):
    dim=[-3,-2,-1];freq=[];u=b/b.norm(dim=1,keepdim=True).clamp(min=1.e-8)
    for j,n in enumerate(shape):
        spec=[1]*5;spec[dim[j]]=-1
        freq.append(torch.fft.fftfreq(n,device=vox.device).reshape(spec)/vox[:,j,None,None,None,None])
    k=sum(x.square() for x in freq)
    d=sum(x*u[:,j,None,None,None,None] for j,x in enumerate(freq))
    return (1./3-d.square()/k.clamp_min(1e-15))*(k!=0)
def masked(err,w):
    return (err*w).sum((1,2,3,4))/w.expand_as(err).sum((1,2,3,4)).clamp(min=1.e-6)
def components(pred,target,x,chi,m,sig,weight,vox,b):
    # FP32 throughout. Padding in the FFT of a tapered prediction error does not enlarge the label.
    dev=x.device;w=weight_xy(x.shape[2],dev); use=m*w
    main=masked((pred-target).abs(),(.025+.975*m)*(.10+.90*w))
    main=(main*weight.flatten()).mean()
    e=(x-sig*pred)-chi
    gate=(sig.flatten()<=.7).float()
    mean=lambda v:(v*gate).sum()/gate.sum().clamp(min=1.)
    loss0=mean(masked(e.abs(),use))
    grad=0.; edge=0.
    for j in range(3):
        axis=j+2
        wa=use.narrow(axis,0,use.shape[axis]-1)
        wb=use.narrow(axis,1,use.shape[axis]-1)
        wa=torch.minimum(wa,wb)
        delta=torch.diff(e,dim=axis).abs()
        importance=(1./vox[:,j]).clamp(.35,1.5)
        targetgrad=torch.diff(chi,dim=axis).abs()
        # Bounded soft edge emphasis only for the loss, never an input.
        hard=wa*targetgrad.clamp(max=1.)
        grad=grad+mean(masked(delta,wa)*importance)/3.
        edge=edge+mean(masked(delta,hard)*importance)/3.
    err=F.pad(e*use,(8,8,8,8,8,8))
    d=dip_kernel(err.shape[-3:],vox,b)
    spectrum=torch.fft.fftn(err,dim=(-3,-2,-1),norm='ortho')
    # With prediction equal to the target this is exactly zero. D applies to prediction error
    # with equal exterior on both sides. No whole-field target is compared to a periodic crop.
    field=torch.fft.ifftn(spectrum*d,dim=(-3,-2,-1),norm='ortho').real[:,:,8:-8,8:-8,8:-8]
    physics=mean(masked(field.abs(),use))
    cone=mean(masked(spectrum.abs(),(d.abs()<.05).float()))
    loss=main+.2*loss0+.5*grad+.25*edge+.3*physics+.10*cone
    return torch.stack([loss,main,loss0,grad,edge,physics,cone])
def objective(model,batch,gen):
    block,pos,space,b=batch
    chi,field,tkd,mask=block.split(1,dim=1)
    noise=torch.randn(chi.shape,dtype=torch.float32,device=chi.device,generator=gen)
    t=torch.randint(0,1000,(len(chi),),device=chi.device,generator=gen)
    sig=(t.float()+1).view(-1,1,1,1,1)/1000
    x=(1-sig)*chi+sig*noise
    weight=2/(math.pi*(1.-2*sig+2*sig.square()))
    pred=model(torch.cat((x,field,tkd),1),t,pos,space)
    return components(pred,noise-chi,x,chi,mask,sig,weight,space,b)