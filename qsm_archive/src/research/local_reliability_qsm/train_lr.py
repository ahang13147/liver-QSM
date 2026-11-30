"""Train paired, fixed-weight and learned-weight N00 ablations on identical four-view samples."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from data_lr import Pairs, SOURCE
from model_lr import ARMS, DIMS, PARENT_SHA, digest, load_model

N00_SHA = "60d11c0e27ab44a9f7f8105ee05c260de209690ea10b78807a7154cbda717813"


def atomic_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def save(path, value):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def mean_region(x, m):
    return (x * m).sum(DIMS) / m.sum(DIMS).clamp_min(1)


def refzero(x, ref):
    return x - mean_region(x, ref)[..., None, None, None]


def loss_terms(model, s):
    pred, sigma = model(s["fields"], s["mag"], s["mask"], s["spacing"], s["b0"], return_sigma=True)
    mask, core, ref = s["mask"], s["core"], s["reference"]
    p = refzero(pred, ref)
    response = p[[1,3]] - p[[0,2]]
    change = s["delta"]
    scale = max(abs(s["amplitude"]), .025)
    err = (response - change).abs()
    response_loss = (mean_region(err, core) + mean_region(err, mask)).mean() / scale
    drift = (p[[0,1]] - p[[2,3]]).abs()
    repeat_loss = (.75*mean_region(drift, mask) + .25*mean_region(drift, core)).mean() / .03
    zero = pred.new_zeros(())
    absolute = zero if s["truth"] is None else mean_region((pred - s["truth"]).abs(), mask).mean() / .1
    calibration = zero
    if sigma is not None and s["truth"] is not None and s["rms"] > 0:
        # Shape calibration uses the known corruption envelope in fully synthetic fields only.
        log_est = torch.log(sigma.clamp_min(.0001))
        log_known = torch.log(s["scale"].clamp_min(.0001))
        calibration = mean_region((refzero(log_est, mask) - refzero(log_known, mask)).abs(), mask).mean()
    loss = absolute + .8*response_loss + .30*repeat_loss + .08*calibration
    return loss, {"absolute": absolute, "response": response_loss, "repeat": repeat_loss, "sigma_shape": calibration}


@torch.no_grad()
def verify_n00(s, device):
    sys.path.insert(0, str(SOURCE))
    from qrl_models import load, restore_trainable
    ckfile = SOURCE/"runs/QSM-DUALRL-20261117-N00_s26111251/final.pt"
    if digest(ckfile) != N00_SHA:
        raise ValueError("Original N00 checkpoint digest mismatch")
    old = torch.load(ckfile, map_location="cpu", weights_only=False)
    assert old["identity"]["parent_checkpoint_sha256"] == PARENT_SHA and old["step"] == 0 and old["method"] == "parent"
    reference = load("N00", 26111251, device).eval()
    restore_trainable(reference, old["trainable"])
    reference.fixed.copy_(old["fixed"].to(device))
    sample = {**s, "fields": s["fields"][:1], "mag": s["mag"][:1]}
    expected = reference(sample)
    direct = load_model("baseline", device=device).eval()
    result = direct(sample["fields"], sample["mag"], sample["mask"], sample["spacing"], sample["b0"])
    error = float((result - expected).abs().max())
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)
    return dict(n00_sha256=N00_SHA, parent_sha256=PARENT_SHA, check="raw full 64-cube from held-out development data; identical field and magnitude", max_abs_ppm=error)


def run(args, out):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    data = Pairs("train", args.device)
    root = Path(__file__).parent
    identity = dict(arm=args.arm, seed=args.seed, steps=args.steps, lr=args.lr, parent_sha256=PARENT_SHA,
                    sources=data.provenance, code={s: digest(root/s) for s in ("model_lr.py","data_lr.py","train_lr.py")})
    if (out/"identity.json").exists() and json.loads((out/"identity.json").read_text()) != identity:
        raise ValueError("Existing run has a different data/implementation/budget identity")
    atomic_json(out/"identity.json", identity)
    if not (out/"n00_equivalence.json").exists():
        dev = Pairs("validation", args.device)
        probe = dev.get(args.seed, 3)
        atomic_json(out/"n00_equivalence.json", verify_n00(probe, args.device))
        del probe, dev
    model = load_model(args.arm, device=args.device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    first = 0
    prior_seconds = 0.
    resume = out/"resume.pt"
    if resume.exists():
        old = torch.load(resume, map_location=args.device, weights_only=False)
        if old["identity"] != identity:
            raise ValueError("Resume identity mismatch")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        first = old["step"]
        prior_seconds = old["seconds"]
    history = deque(maxlen=50)
    start = time.monotonic()
    def ck(step):
        return dict(model=model.state_dict(), arm=args.arm, step=step, parent_sha256=PARENT_SHA,
                    seed=args.seed, identity=identity)
    for step in range(first+1, args.steps+1):
        tick = time.monotonic()
        s = data.get(args.seed, step)
        opt.zero_grad(set_to_none=True)
        loss, parts = loss_terms(model, s)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        history.append(time.monotonic()-tick)
        seconds = prior_seconds + time.monotonic()-start
        if step == first+1 or step % 10 == 0 or step == args.steps:
            status = dict(state="training", arm=args.arm, step=step, total_steps=args.steps, seconds=seconds,
                          mean_step_seconds=float(np.mean(history)), remaining_seconds=float(np.mean(history))*(args.steps-step),
                          loss=float(loss.detach()), gradient_norm=float(norm), kind=s["kind"], noise=s["profile"],
                          loss_terms={k: float(v.detach()) for k,v in parts.items()},
                          utc=datetime.now(timezone.utc).isoformat())
            atomic_json(out/"status.json", status)
            print(json.dumps(status), flush=True)
        checkpoint = step % args.save_every == 0 or step == args.steps
        if checkpoint:
            state = ck(step)
            save(out/f"step_{step:06d}.pt", state)
            save(resume, {**state, "optimizer": opt.state_dict(), "seconds": seconds})
        # Geometry varies between crops; old N00 FFT caches otherwise grow across all native orientations.
        model.ops.clear_kernels()
    final = ck(args.steps)
    save(out/"final.pt", final)
    atomic_json(out/"status.json", dict(state="completed", arm=args.arm, step=args.steps, total_steps=args.steps,
                seconds=prior_seconds+time.monotonic()-start, final_sha256=digest(out/"final.pt")))


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=26111251)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"runs")
    args = p.parse_args()
    if min(args.steps, args.save_every) < 1 or args.lr <= 0:
        p.error("steps, save frequency, and learning rate must be positive")
    out = args.output/args.arm
    out.mkdir(parents=True, exist_ok=True)
    with (out/"train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args,out)
        except BaseException as e:
            atomic_json(out/"status.json", dict(state="failed", error=str(e), traceback=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
