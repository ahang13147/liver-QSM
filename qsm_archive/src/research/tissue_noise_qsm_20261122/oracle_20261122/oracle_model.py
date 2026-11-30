"""Fixed-S02 interventions on the two auxiliary maps entering susceptibility reconstruction."""
import hashlib
import importlib.util
import json
from pathlib import Path
from threading import Lock

import numpy as np
import torch


MODEL_SHA256 = "68eadf0108f4f5007bef27f658efae2384ea11a43a6b26a284cbb9c962d1997b"
S02_SHA256 = "ea6b0316dd139b7dc0dcfde59ed3ebcb61b43d2d43a9a5bf350c29a5b16c9a52"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_oracle(checkpoint, device="cuda", receipt=None):
    """Return predict(field, magnitude, mask, spacing, b0, *, tissue=None, sigma=None).

    Arrays follow S02's native voxel axes. Float maps and uniform scalar interventions
    are supported. A None map retains that particular observation's network estimate.
    Return the native chi (ppm), the occupancy used, and the field SD used (ppm).
    """
    path = Path(checkpoint).resolve()
    if receipt is None:
        receipt = next((parent / "verified.json" for parent in path.parents
                        if (parent / "verified.json").is_file()), None)
    if receipt is None:
        raise ValueError("Supply the verified.json belonging to the completed S02 run")
    record = json.loads(Path(receipt).read_text(encoding="utf-8-sig"))
    if record.get("checkpoint_sha256") != S02_SHA256 or sha256(path) != S02_SHA256:
        raise ValueError("The checkpoint and receipt must match the locked final S02 weights")

    source = Path(__file__).resolve().parent.parent / "signal_floor_control" / "scratch_model.py"
    if sha256(source) != MODEL_SHA256:
        raise ValueError("Unexpected frozen S02 model source")
    spec = importlib.util.spec_from_file_location("frozen_s02_oracle_backbone", source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (ck["architecture"], ck["arm"], ck["step"]) != (native.VERSION, "scratch", 12000):
        raise ValueError("Unexpected architecture, arm, or optimization step")
    model = native.TissueNoiseInversion(ck["widths"]).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False)
    forward_lock = Lock()

    def tensor(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32).copy(order="C"),
                               device=device)[None, None]

    def replacement(a, template, upper):
        arr = np.asarray(a, dtype=np.float32)
        if arr.shape != () and arr.shape != tuple(template.shape[-3:]):
            raise ValueError("Intervention must be scalar or match the complete input grid")
        if not np.isfinite(arr).all() or np.any(arr < 0) or (upper is not None and np.any(arr > upper)):
            raise ValueError("Invalid occupancy probability or field noise standard deviation")
        if arr.shape == ():
            return torch.full_like(template, float(arr))
        return tensor(arr)

    @torch.inference_mode()
    def predict(field, magnitude, mask, spacing, b0, *, tissue=None, sigma=None):
        f, g, m = (tensor(v) for v in (field, magnitude, mask))
        if f.ndim != 5 or f.shape != m.shape or f.shape != g.shape:
            raise ValueError("Expected three equally shaped 3D input volumes")
        replay = tissue is not None or sigma is not None
        # Capture the unchanged signed reconstruction pathway, including all four learned gates.
        signed = []
        with forward_lock:
            hook = (model.correction.register_forward_hook(
                lambda module, inputs, output: signed.append(output.float())) if replay else None)
            try:
                raw = model(f, g, m, spacing, b0, auxiliary=True)
            finally:
                if hook is not None:
                    hook.remove()
        occupancy = raw["tissue_logits"].sigmoid()
        sd = raw["sigma"]
        chi = raw["chi"]

        if replay:
            if len(signed) != 1:
                raise RuntimeError("Expected one correction output from the locked backbone")
            if tissue is not None:
                occupancy = replacement(tissue, occupancy, 1.0)
            if sigma is not None:
                sd = replacement(sigma, sd, None)
            # Re-evaluate exactly the native paths downstream of the two maps.
            # Sigma sets both Tikhonov mixture and data-fidelity weight. Occupancy gates
            # only the learned susceptibility residual; it does not erase nonlocal fields.
            f = f.float() * m
            op = native.NativeDipole(f, spacing, b0)
            fine, smooth = op.initial(f)
            rms = ((f.square() * m).sum(native.DIMS, keepdim=True) /
                   m.sum(native.DIMS, keepdim=True).clamp_min(1)).clamp_min(0).sqrt()
            scale = (.04 + 2 * rms).detach()
            mixed = f.is_cuda and torch.cuda.is_bf16_supported()
            with torch.autocast(device_type=f.device.type, dtype=torch.bfloat16, enabled=mixed):
                confidence = 1 / (1 + (sd / .018).square())
                base = confidence * fine + (1 - confidence) * smooth
                prior = (base + (.25 + .75 * occupancy) * scale * signed[0]) * m
            residual = (op.forward(prior) - f) * m
            chi = (prior - 1.5 * torch.sigmoid(model.dc_step) *
                   op.forward((.1 + .9 * confidence) * residual)) * m

        return {k: v[0, 0].cpu().numpy()
                for k, v in (("chi", chi), ("tissue", occupancy), ("sigma", sd))}

    return predict
