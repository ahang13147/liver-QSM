"""
train_qsm_v3.py — ShallowResUNet for vessel-preserving QSM
===========================================================

Key fixes over v1/v2:
  1. depth=2 (not 4) — bottleneck at 1/4 resolution. Vessels at 4px survive.
  2. Residual ConvBlocks — better gradient flow, sharper outputs
  3. No horizontal flips — preserves L-R anatomical orientation
  4. Huber loss — robust to heavy-tailed χ distribution
  5. Fourier upsampling — zero-pad in k-space, no learned up-conv artifacts

Architecture:
  Input (3, H, W, D)
    → ResBlock(64)           H×W×D
    → MaxPool → ResBlock(128)   H/2×W/2×D/2
    → MaxPool → ResBlock(256)   H/4×W/4×D/4  (bottleneck)
    → FourierUp → ResBlock(128) H/2×W/2×D/2
    → FourierUp → ResBlock(64)  H×W×D
    → Conv(1) → χ map

Usage:
    python train_qsm_v3.py --data_root ./dataset --epochs 200 --batch_size 4
"""

import argparse, json, os, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="./dataset")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_min", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--patch_size", type=int, nargs=3, default=[64, 64, 32])
    p.add_argument("--patches_per_volume", type=int, default=8)
    p.add_argument("--steps_per_epoch", type=int, default=3000,
                   help="Training patches sampled per epoch; set <=0 to use all volumes * patches_per_volume")
    p.add_argument("--val_steps", type=int, default=300,
                   help="Validation patches per epoch; set <=0 to use all validation volumes")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--base_features", type=int, default=64)
    p.add_argument("--lambda_l1", type=float, default=1.0)
    p.add_argument("--lambda_physics", type=float, default=0.5)
    p.add_argument("--lambda_smooth", type=float, default=0.01)
    p.add_argument("--huber_delta", type=float, default=0.1)
    p.add_argument("--voxel_size", type=float, nargs=3, default=[1.4583334, 1.4583334, 2.5])
    p.add_argument("--output_dir", type=str, default="./checkpoints_v3")
    p.add_argument("--save_every", type=int, default=20)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--use_amp", action="store_true", default=True)
    p.add_argument("--use_ema", action="store_true", default=True)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--vertical_flip_prob", type=float, default=0.05)
    p.add_argument("--z_flip_prob", type=float, default=0.05)
    p.add_argument("--min_mask_frac", type=float, default=0.05,
                   help="Reject random training patches with less ROI mask than this fraction")
    return p.parse_args()


# ===========================================================================
# Residual ConvBlock
# ===========================================================================

class ResBlock(nn.Module):
    """Conv3d→IN→LReLU→Conv3d→IN + skip → LReLU"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        # Projection if channels change
        self.proj = nn.Conv3d(in_ch, out_ch, 1, stride, bias=False) if in_ch != out_ch or stride != 1 else nn.Identity()

    def forward(self, x):
        identity = self.proj(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out += identity
        return self.act(out)


# ===========================================================================
# Fourier upsampling — zero artifact, no learned params
# ===========================================================================

class FourierUp3d(nn.Module):
    """
    Upsample by 2× via zero-padding in k-space (Fourier interpolation).
    Equivalent to sinc interpolation. No checkerboard, no learned params.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.post = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        # x: (B, C, H, W, D)
        out_dtype = x.dtype
        with autocast(enabled=False):
            x32 = x.float()
            B, C, H, W, D = x32.shape
            H2, W2, D2 = H*2, W*2, D*2
            # FFT -> zero-pad centre -> IFFT. Keep this in float32 under AMP
            # because complex half FFT is still experimental in PyTorch.
            x_fft = torch.fft.fftn(x32, dim=(-3,-2,-1))
            x_pad = torch.zeros(B, C, H2, W2, D2, dtype=torch.complex64, device=x.device)
            h0, w0, d0 = (H2-H)//2, (W2-W)//2, (D2-D)//2
            x_pad[:, :, h0:h0+H, w0:w0+W, d0:d0+D] = x_fft
            x_up = torch.fft.ifftn(x_pad, dim=(-3,-2,-1)).real
        return self.post(x_up.to(out_dtype))


# ===========================================================================
# ShallowResUNet (depth=2, bottleneck at 1/4 resolution)
# ===========================================================================

class ShallowResUNet(nn.Module):
    """
    depth=2:  H×W×D → H/2 → H/4 (bottleneck) → H/2 → H×W×D

    Bottleneck at 1/4 resolution preserves structures ≥4 voxels wide.
    Old model (depth=4) compressed to 1/16 → structures <16 voxels lost.
    """
    def __init__(self, in_channels=3, out_channels=1, base_features=64):
        super().__init__()
        f = base_features

        # Encoder
        self.enc0 = ResBlock(in_channels, f)        # (B, f,   H,   W,   D)
        self.pool0 = nn.MaxPool3d(2)
        self.enc1 = ResBlock(f, f*2)                  # (B, 2f,  H/2, W/2, D/2)
        self.pool1 = nn.MaxPool3d(2)

        # Bottleneck
        self.bottleneck = ResBlock(f*2, f*4)          # (B, 4f,  H/4, W/4, D/4)

        # Decoder
        self.up1 = FourierUp3d(f*4, f*2)
        self.dec1 = ResBlock(f*4, f*2)                # concat skip → 4f in
        self.up0 = FourierUp3d(f*2, f)
        self.dec0 = ResBlock(f*2, f)                  # concat skip → 2f in

        self.out_conv = nn.Conv3d(f, out_channels, 1)

    def forward(self, x):
        # Encoder
        e0 = self.enc0(x)                  # (B, f,   H,   W,   D)
        e1 = self.enc1(self.pool0(e0))     # (B, 2f,  H/2, W/2, D/2)

        # Bottleneck
        bn = self.bottleneck(self.pool1(e1))  # (B, 4f, H/4, W/4, D/4)

        # Decoder
        d1 = self.dec1(torch.cat([self.up1(bn), e1], dim=1))  # (B, 2f, H/2, W/2, D/2)
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))  # (B, f,  H,   W,   D)

        return self.out_conv(d0)


# ===========================================================================
# Dipole kernel
# ===========================================================================

class DipoleKernel(nn.Module):
    def __init__(self, matrix_size, voxel_size):
        super().__init__()
        Nx, Ny, Nz = [int(s) for s in matrix_size]
        dx, dy, dz = [float(v) for v in voxel_size]
        cx, cy, cz = [s//2 + 1 for s in matrix_size]
        kx = (torch.arange(1,Nx+1,dtype=torch.float32)-cx)/(Nx*dx)
        ky = (torch.arange(1,Ny+1,dtype=torch.float32)-cy)/(Ny*dy)
        kz = (torch.arange(1,Nz+1,dtype=torch.float32)-cz)/(Nz*dz)
        kx=kx.view(-1,1,1).expand(Nx,Ny,Nz)
        ky=ky.view(1,-1,1).expand(Nx,Ny,Nz)
        kz=kz.view(1,1,-1).expand(Nx,Ny,Nz)
        k2=-3.0+torch.cos(2*np.pi*kx)+torch.cos(2*np.pi*ky)+torch.cos(2*np.pi*kz)
        k2[k2==0]=torch.finfo(torch.float32).eps
        kernel=1.0/3.0-(-1.0+torch.cos(2*np.pi*kz))/k2
        kernel=torch.fft.ifftshift(kernel)
        kernel[0,0,0]=0.0
        self.register_buffer("kernel",kernel)

    def forward(self,chi):
        out_dtype = chi.dtype
        with autocast(enabled=False):
            chi32 = chi.float()
            chi_fft=torch.fft.fftn(chi32,dim=(-3,-2,-1))
            phi_fft=self.kernel.to(chi.device)*chi_fft
            phi=torch.fft.ifftn(phi_fft,dim=(-3,-2,-1)).real
        return phi.to(out_dtype)


# ===========================================================================
# Loss
# ===========================================================================

def huber(pred, target, delta=0.1):
    diff = pred - target
    abs_d = torch.abs(diff)
    return torch.where(abs_d <= delta, 0.5*diff**2/delta, abs_d - 0.5*delta).mean()


def tv3d(x):
    return (torch.abs(x[:,:,1:,:,:]-x[:,:,:-1,:,:]).mean() +
            torch.abs(x[:,:,:,1:,:]-x[:,:,:,:-1,:]).mean() +
            torch.abs(x[:,:,:,:,1:]-x[:,:,:,:,:-1]).mean()) / 3.0


# ===========================================================================
# Dataset — with orientation-safe augmentation (NO horizontal flips)
# ===========================================================================

class SynthDS(Dataset):
    def __init__(
        self, data_dir, index_df, norm_stats, patch_size, n_patches,
        training=True, vertical_flip_prob=0.05, z_flip_prob=0.05,
        steps_per_epoch=None, min_mask_frac=0.05
    ):
        self.dir = Path(data_dir)
        self.ns = norm_stats
        self.ps = patch_size
        self.np = max(1, int(n_patches))
        self.training = training
        self.vertical_flip_prob = vertical_flip_prob
        self.z_flip_prob = z_flip_prob
        self.min_mask_frac = min_mask_frac
        self.samples = [sid for _,row in index_df.iterrows()
                        if (self.dir/(sid:=row["sample_id"])/"chi_gt.nii.gz").exists()]
        first = self._load(self.samples[0],"chi_gt.nii.gz")
        self.vs = first.shape
        full_len = len(self.samples) * self.np if training else len(self.samples)
        self.epoch_len = full_len if not steps_per_epoch or steps_per_epoch <= 0 else int(steps_per_epoch)
        print(f"SynthDS: {len(self.samples)} samples, vol={self.vs}, steps={self.epoch_len}")
    def _load(self,sid,fn):
        return np.asarray(nib.load(str(self.dir/sid/fn)).dataobj,dtype=np.float32)
    def _all(self,sid):
        return {k:self._load(sid,k+".nii.gz") for k in
                ["phi_fitted","mag_fitted","r2s_fitted","chi_gt","phi_local","roi_mask"]}
    def __len__(self):
        return self.epoch_len

    def __getitem__(self,idx):
        if self.training:
            sid = random.choice(self.samples)
        else:
            sid = self.samples[idx % len(self.samples)]
        d = self._all(sid)
        px,py,pz = self.ps
        if self.training:
            sx=sy=sz=0
            for _ in range(24):
                sx=random.randint(0,max(0,self.vs[0]-px))
                sy=random.randint(0,max(0,self.vs[1]-py))
                sz=random.randint(0,max(0,self.vs[2]-pz))
                mask_crop = d["roi_mask"][sx:sx+px,sy:sy+py,sz:sz+pz]
                if float(mask_crop.mean()) >= self.min_mask_frac:
                    break
        else:
            sx=max(0,(self.vs[0]-px)//2)
            sy=max(0,(self.vs[1]-py)//2)
            sz=max(0,(self.vs[2]-pz)//2)
        def c(a): return a[sx:sx+px,sy:sy+py,sz:sz+pz].copy()
        phi_p, mag_p, r2s_p = c(d["phi_fitted"]),c(d["mag_fitted"]),c(d["r2s_fitted"])
        chi_p, phl_p, msk_p = c(d["chi_gt"]),c(d["phi_local"]),c(d["roi_mask"])

        if self.training:
            # VERTICAL flip only (AP direction — safe, preserves L-R)
            if random.random() < self.vertical_flip_prob:
                phi_p = np.flip(phi_p, axis=1).copy()
                mag_p = np.flip(mag_p, axis=1).copy()
                r2s_p = np.flip(r2s_p, axis=1).copy()
                chi_p = np.flip(chi_p, axis=1).copy()
                phl_p = np.flip(phl_p, axis=1).copy()
                msk_p = np.flip(msk_p, axis=1).copy()
            # Z flip (through-plane — safe)
            if random.random() < self.z_flip_prob:
                phi_p = np.flip(phi_p, axis=2).copy()
                mag_p = np.flip(mag_p, axis=2).copy()
                r2s_p = np.flip(r2s_p, axis=2).copy()
                chi_p = np.flip(chi_p, axis=2).copy()
                phl_p = np.flip(phl_p, axis=2).copy()
                msk_p = np.flip(msk_p, axis=2).copy()
            # Input perturbation: ±5% scale + light noise
            phi_p *= 1.0 + random.uniform(-0.05, 0.05)
            phi_p += np.random.randn(*phi_p.shape).astype(np.float32) * 0.03
            mag_p *= 1.0 + random.uniform(-0.05, 0.05)
            mag_p += np.random.randn(*mag_p.shape).astype(np.float32) * 0.01
            r2s_p *= 1.0 + random.uniform(-0.05, 0.05)
            r2s_p += np.random.randn(*r2s_p.shape).astype(np.float32) * 3.0

        ns=self.ns
        phi_n=(phi_p-ns["phi_mean"])/max(ns["phi_std"],1e-8)
        mag_n=(mag_p-ns["mag_mean"])/max(ns["mag_std"],1e-8)
        r2s_n=(r2s_p-ns["r2s_mean"])/max(ns["r2s_std"],1e-8)
        x=np.stack([phi_n,mag_n,r2s_n],axis=0).astype(np.float32)
        return {"input":torch.from_numpy(x),"chi_gt":torch.from_numpy(chi_p[np.newaxis,...]),
                "phi_local":torch.from_numpy(phl_p[np.newaxis,...]),"mask":torch.from_numpy(msk_p[np.newaxis,...])}


# ===========================================================================
# Metrics & EMA
# ===========================================================================

def psnr(pred,target,mask=None):
    if mask is not None: pred,target=pred*mask,target*mask
    mse=F.mse_loss(pred,target)
    return 20*torch.log10(target.max()/torch.sqrt(mse+1e-10)).item() if mse>1e-10 else 999.0

def nrmse(pred,target,mask=None):
    if mask is not None: pred,target=pred*mask,target*mask
    rmse=torch.sqrt(F.mse_loss(pred,target)+1e-10)
    rng=target.max()-target.min()
    return (rmse/max(rng,1e-10)*100).item()

class EMA:
    def __init__(self,model,decay=0.999):
        self.model=model;self.decay=decay
        self.shadow={n:p.data.clone() for n,p in model.named_parameters()}
        self.backup={}
    def update(self):
        for n,p in self.model.named_parameters():
            if p.requires_grad: self.shadow[n].mul_(self.decay).add_(p.data,alpha=1-self.decay)
    def apply(self):
        self.backup={}
        for n,p in self.model.named_parameters():
            if n in self.shadow:
                self.backup[n]=p.data.clone()
                p.data.copy_(self.shadow[n])
    def restore(self):
        for n,p in self.model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup={}


def state_for_save(model, ema=None):
    if ema is None:
        return model.state_dict()
    current = model.state_dict()
    state = {}
    for k, v in current.items():
        state[k] = ema.shadow[k].detach().cpu().clone() if k in ema.shadow else v.detach().cpu().clone()
    return state


# ===========================================================================
# Main
# ===========================================================================

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir,exist_ok=True)
    print(f"Device: {device}")
    print(f"ShallowResUNet depth=2, base_features={args.base_features}")

    # Normalisation stats
    sp = Path(args.data_root)/"stats.json"
    ns = json.load(open(sp)) if sp.exists() else {}
    if ns:
        print(f"Loaded stats: φ_std={ns.get('phi_std',0):.3f} "
              f"mag_mean={ns.get('mag_mean',0):.0f} r2s_mean={ns.get('r2s_mean',0):.0f}")

    # Index
    idx = pd.read_csv(Path(args.data_root)/"index.csv")
    all_ids = sorted(idx["sample_id"].unique())
    n_val = max(1,int(len(all_ids)*args.val_split))
    val_ids = set(random.Random(42).sample(all_ids,n_val))
    tr_idx = idx[~idx["sample_id"].isin(val_ids)]
    vl_idx = idx[idx["sample_id"].isin(val_ids)]
    print(f"Train: {len(tr_idx['sample_id'].unique())}, Val: {len(vl_idx['sample_id'].unique())}")

    data_dir = Path(args.data_root)/"data"
    tr_ds = SynthDS(
        data_dir, tr_idx, ns, tuple(args.patch_size), args.patches_per_volume,
        True, args.vertical_flip_prob, args.z_flip_prob,
        steps_per_epoch=args.steps_per_epoch,
        min_mask_frac=args.min_mask_frac
    )
    vl_ds = SynthDS(
        data_dir, vl_idx, ns, tuple(args.patch_size), args.patches_per_volume, False,
        steps_per_epoch=args.val_steps
    )
    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    tr_ld = DataLoader(tr_ds,args.batch_size,True,drop_last=True,**loader_kwargs)
    vl_ld = DataLoader(vl_ds,args.batch_size,False,**loader_kwargs)

    # Model
    pv = tuple(args.patch_size)
    model = ShallowResUNet(3,1,args.base_features).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    ema = EMA(model,args.ema_decay) if args.use_ema else None
    dipole = DipoleKernel(pv,tuple(args.voxel_size)).to(device).eval()

    # Optimiser
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr_min)
    scaler = GradScaler(enabled=args.use_amp and device.type=="cuda")

    # Resume
    start = 0
    if args.resume:
        ck=torch.load(args.resume,map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ema and "ema" in ck: ema.shadow=ck["ema"]
        start=ck["epoch"]+1
        print(f"Resumed from epoch {start}")

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir,"logs"))
    json.dump(vars(args),open(os.path.join(args.output_dir,"config.json"),"w"),indent=2,default=str)

    best_psnr = -999.0
    gstep = start*len(tr_ld)

    for epoch in range(start,args.epochs):
        model.train()
        el = defaultdict(float)
        pbar = tqdm(tr_ld,desc=f"E {epoch+1}/{args.epochs}")

        for batch in pbar:
            x=batch["input"].to(device,non_blocking=True)
            c=batch["chi_gt"].to(device,non_blocking=True)
            p=batch["phi_local"].to(device,non_blocking=True)
            m=batch["mask"].to(device,non_blocking=True)

            opt.zero_grad()
            with autocast(enabled=args.use_amp):
                cp=model(x)
                l1=huber(cp*m,c*m,args.huber_delta)
                l2=F.mse_loss(dipole(cp)*m,p*m)
                lt=tv3d(cp*m)
                loss=args.lambda_l1*l1+args.lambda_physics*l2+args.lambda_smooth*lt

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt);scaler.update()
            if ema: ema.update()

            el["l1"]+=l1.item();el["phys"]+=l2.item();el["tv"]+=lt.item()
            if gstep%20==0:
                pbar.set_postfix({"hub":f"{l1.item():.4f}","phys":f"{l2.item():.4f}","lr":f"{opt.param_groups[0]['lr']:.1e}"})
            if gstep%50==0:
                writer.add_scalar("train/huber",l1.item(),gstep)
                writer.add_scalar("train/physics",l2.item(),gstep)
                writer.add_scalar("train/lr",opt.param_groups[0]["lr"],gstep)
            gstep+=1

        sched.step()

        # Validation
        model.eval()
        if ema: ema.apply()
        vm = defaultdict(float)
        nb=0
        with torch.no_grad():
            for batch in vl_ld:
                x=batch["input"].to(device,non_blocking=True)
                c=batch["chi_gt"].to(device,non_blocking=True)
                m=batch["mask"].to(device,non_blocking=True)
                with autocast(enabled=args.use_amp):
                    cp=model(x)
                vm["psnr"]+=psnr(cp,c,m);vm["nrmse"]+=nrmse(cp,c,m)
                nb+=1
        n=max(1,nb)
        for k in vm: vm[k]/=n
        print(f"  Val PSNR: {vm['psnr']:.1f}dB  NRMSE: {vm['nrmse']:.2f}%")
        for k,v in vm.items(): writer.add_scalar(f"val/{k}",v,epoch)

        if ema:
            ema.restore()

        if vm["psnr"]>best_psnr:
            best_psnr=vm["psnr"]
            torch.save({"epoch":epoch,"model":state_for_save(model, ema),"optimizer":opt.state_dict(),"ema":ema.shadow if ema else None,"args":vars(args),"norm_stats":ns},os.path.join(args.output_dir,"best.pt"))
            print(f"  Best ({best_psnr:.1f}dB)")

        if (epoch+1)%args.save_every==0:
            torch.save({"epoch":epoch,"model":state_for_save(model, ema),"optimizer":opt.state_dict(),"ema":ema.shadow if ema else None,"args":vars(args),"norm_stats":ns},os.path.join(args.output_dir,f"epoch{epoch+1:03d}.pt"))

    torch.save({"model":state_for_save(model, ema),"args":vars(args),"norm_stats":ns},os.path.join(args.output_dir,"final.pt"))
    print(f"\nDone. Best PSNR: {best_psnr:.1f}dB")
    writer.close()


if __name__=="__main__":
    main()
