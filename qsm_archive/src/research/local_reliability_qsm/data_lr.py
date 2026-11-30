"""Training-only four-view intervention pairs, with per-patient held-out development crops."""
import json
from functools import lru_cache

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.nn import functional as F

from model_lr import BASE, digest

SOURCE = BASE / "fieldmag_dualrl_20261117"
V2_PATIENTS = BASE / "fieldmag_eval_v2_20261117/patient_selection.json"


@lru_cache(maxsize=24)
def source_data(file, expected):
    path = SOURCE / file
    if digest(path) != expected:
        raise ValueError(f"Changed training crop: {file}")
    with np.load(path, allow_pickle=False) as src:
        d = {k: src[k].copy() for k in src.files}
    mask = d["mask"].astype(bool)
    ref = d["reference"].astype(bool) & mask
    safe = mask & ~ndi.binary_dilation(ref, iterations=2)
    safe[[0, -1], :, :] = False
    safe[:, [0, -1], :] = False
    safe[:, :, [0, -1]] = False
    dist = ndi.distance_transform_edt(safe, sampling=d["spacing"])
    d.update(mask=mask, reference=ref, safe=safe, dist=dist,
             centers=np.argwhere(dist >= max(2., dist.max() * .48)))
    return d


@lru_cache(maxsize=3)
def forward_kernel(shape, spacing, b0, device):
    # Real FFT of a real dipole response, with Nyquist cross terms symmetrized.
    k = list(torch.meshgrid(*[torch.fft.fftfreq(n, d=s, device=device)
                              for n, s in zip(shape[:2], spacing[:2])],
                            torch.fft.rfftfreq(shape[2], d=spacing[2], device=device), indexing="ij"))
    if shape[2] % 2 == 0:
        k[2] = torch.where(k[2] == k[2].max(), -k[2], k[2])
    b = np.array(b0) / np.linalg.norm(b0)
    norm = sum(v.square() for v in k)
    dot = sum(float(a) * v for a, v in zip(b, k))
    nyq = sum(float(a) * torch.where(torch.isclose(v, v.new_tensor(-.5 / s)), v, 0.)
              for a, v, s, n in zip(b, k, spacing, shape) if n % 2 == 0)
    return torch.where(norm > 0, 1/3 - (nyq**2 + (dot - nyq)**2)/norm.clamp_min(1e-20), 0.)


def forward3(x, spacing, b0):
    shape = x.shape[-3:]
    z = F.pad(x, [v for n in reversed(shape) for v in (n, n)])
    k = forward_kernel(tuple(z.shape[-3:]), tuple(map(float, spacing)),
                       tuple(map(float, b0)), str(x.device))
    out = torch.fft.irfftn(torch.fft.rfftn(z, dim=(-3, -2, -1)) * k,
                          s=z.shape[-3:], dim=(-3, -2, -1))
    return out[(...,) + tuple(slice(n, 2*n) for n in shape)]


def lesion(d, rng):
    shape = d["mask"].shape
    center = d["centers"][rng.integers(len(d["centers"]))]
    radius = min(rng.choice([5., 8., 12., 17.]), .8*d["dist"][tuple(center)])
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    x, y, z = [(u - c)*s/max(1., radius) for u, c, s in zip(grid, center, d["spacing"])]
    kind = int(rng.integers(3))
    rho = x*x + (y/.8)**2 + (z/1.1)**2
    if kind == 1:
        rho = np.minimum(rho, ((x-.65)/.8)**2 + y*y + z*z)
    elif kind == 2:
        rho = ((x - .4*np.sin(2*z))/.55)**2 + (y/.55)**2 + (z/1.5)**2
    unit = (np.clip(3*(1-rho), 0, 1)*d["safe"]).astype("float32")
    amp = float(rng.choice([-.12, -.06, -.03, -.015, .015, .03, .06, .12]))
    return amp * unit, unit >= .5, amp


def phantom(d, rng):
    shape = d["mask"].shape
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    chi = np.zeros(shape, np.float32)
    for _ in range(9):
        center = rng.uniform(.25, .75, 3) * np.array(shape)
        axes = rng.uniform(.04, .19, 3) * np.array(shape)
        r = sum(((v-c)/a)**2 for v, c, a in zip(grid, center, axes))
        chi += rng.uniform(-.22, .28)*np.clip((1-r)*4, 0, 1)
    return (chi - chi[d["reference"]].mean()) * d["mask"]


def noise_pair(d, mag, rng, profile):
    mask = d["mask"]
    scale = np.ones(mask.shape, np.float32)
    if profile == "magnitude":
        scale = 1 / np.sqrt(np.maximum(0., mag) + .08)
    elif profile == "regional":
        grid = np.ogrid[tuple(slice(0, n) for n in mask.shape)]
        center = d["centers"][rng.integers(len(d["centers"]))]
        spread = rng.uniform(5, 14, 3)
        r = sum(((v-c)/a)**2 for v, c, a in zip(grid, center, spread))
        scale += 3*np.exp(-r/2).astype("float32")
    rms = float(rng.choice([0., .003, .007, .01, .015, .025], p=[.12,.12,.16,.32,.16,.12]))
    scale = (rms * scale / np.sqrt(np.mean(scale[mask]**2))).astype("float32")
    smooth = bool(rng.integers(2))
    def realization():
        z = rng.standard_normal(mask.shape, dtype=np.float32)
        if smooth:
            z = .2*z + .8*ndi.gaussian_filter(z, 1.2)
        return (z / max(np.sqrt(np.mean(z[mask]**2)), 1e-7)) * scale * mask
    return realization(), realization(), scale, rms


class Pairs:
    def __init__(self, split="train", device="cuda"):
        self.device = device
        self.split = split
        manifest_path = SOURCE/"data_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        held = {r["patient_key"] for r in json.loads(V2_PATIENTS.read_text())["selected"]}
        real = [r for r in manifest["records"] if r["kind"] == "real"]
        train = {r["patient"] for r in real if r["split"] == "train"}
        dev = {r["patient"] for r in real if r["split"] == "validation"}
        if len(train) != 8 or len(dev) != 4 or train & dev or held & (train | dev):
            raise ValueError("Unexpected patient overlap or source split counts")
        self.rows = {kind: [r for r in manifest["records"] if r["split"] == split
                           and r["kind"] == kind] for kind in ("real", "procedural")}
        self.provenance = dict(source_sha256=digest(manifest_path), v2_exclusion_sha256=digest(V2_PATIENTS),
                               train_patients=len(train), validation_patients=len(dev),
                               excluded_v2_patients=len(held))

    def get(self, seed, step):
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, int(self.split == "validation"), 431192]))
        kind = ("phantom", "irregular", "real_geometry", "real")[step % 4]
        rows = self.rows["procedural" if kind in ("phantom", "irregular") else "real"]
        row = rows[rng.integers(len(rows))]
        d = source_data(row["file"], row["sha256"])
        mask, ref, mag = d["mask"], d["reference"], d["magnitude"].astype("float32").copy()
        delta, core, amp = lesion(d, rng)
        if kind == "phantom":
            chi = phantom(d, rng)
        elif kind == "irregular":
            chi = d["chi"]
        elif kind == "real_geometry":
            guide = mag if rng.random() < .5 else ndi.gaussian_filter(
                rng.standard_normal(mask.shape, dtype=np.float32), 3.)
            bins = np.digitize(guide, np.quantile(guide[mask], [.2,.4,.6,.8]))
            chi = ndi.gaussian_filter(np.array([-.12,-.04,.03,.12,.25],np.float32)[bins], .6)
            chi = (chi-chi[ref].mean())*mask
        else:
            chi = None
        # Magnitude-only edge with unchanged susceptibility and unchanged field, shared across views.
        if rng.random() < .2:
            fake, _, a = lesion(d, rng)
            mag = np.clip(mag + float(rng.uniform(.1,.45))*fake/a, 0, 2)
        profile = str(rng.choice(["stationary", "magnitude", "regional"]))
        n1, n2, sigma, rms = noise_pair(d, mag, rng, profile)

        def tensor(a):
            return torch.as_tensor(np.ascontiguousarray(a), device=self.device, dtype=torch.float32)[None,None]
        m, dm = tensor(mask), tensor(delta)
        if chi is None:
            field = tensor(d["field"]) * m
            df = forward3(dm, d["spacing"], d["b0"]) * m
            truth = None
        else:
            base_chi = tensor(chi)
            values = forward3(torch.cat([base_chi, dm]), d["spacing"], d["b0"]) * m
            field, df = values.split(1)
            truth = torch.cat([base_chi, base_chi+dm, base_chi, base_chi+dm])
        a, b = field + tensor(n1), field + tensor(n2)
        return dict(fields=torch.cat([a, a+df, b, b+df]), mag=tensor(mag).expand(4,-1,-1,-1,-1),
                    mask=m, reference=tensor(ref), core=tensor(core), delta=dm, truth=truth,
                    scale=tensor(sigma), rms=rms, spacing=d["spacing"], b0=d["b0"], kind=kind,
                    amplitude=amp, profile=profile)
