"""
Conditional Flow Matching QSM - 条件训练脚本
================================================
与 Flow-QSM 原 train.py 的关键区别：
1. **条件输入**：模型输入 = concat(x_t, phi)（in_channels=2），phi_local 作为条件
   全程参与训练 → 模型直接学 p(chi | phi)，不再依赖推理时的后验梯度。
2. **target = noise - chi**（标准 flow matching 速度场；weighting 只乘 loss，不乘 target）。
3. **L1 损失**（默认）：抗均值回归、更锐利；可选 l2 / charbonnier。
4. 保留已修复的工程实践：确定性评估（固定种子）、validation 在 sync_gradients 内、
   milestone + best checkpoint、断点续训、bf16 混合精度、grad clip。

用法示例（服务器）：
  python train_cond.py \
    --data_root /qsm-workspace/qsm_phantom_linux/xqsm_training/dataset/data \
    --output_dir output/cfm_v1 \
    --mixed_precision bf16 --max_train_steps 30000 \
    --train_batch_size 1 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --lr_warmup_steps 500 --loss_type l1
"""
import argparse
import logging
import os
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from transformers import get_scheduler as get_lr_scheduler

from dataset_cond import build_datasets
from modules.config import load_model
from schedulers._utils import load_scheduler

logger = get_logger(__name__)


def get_args():
    p = argparse.ArgumentParser(description="Conditional Flow Matching QSM training")
    # 数据
    p.add_argument("--data_root", type=str, required=True,
                   help="包含 sample_*/chi_gt.nii + phi_local.nii 的数据目录")
    p.add_argument("--patch_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--norm_chi", type=float, default=2.0, help="chi 归一化除数（推理时乘回来）")
    p.add_argument("--norm_phi", type=float, default=1.0, help="phi 归一化除数")
    p.add_argument("--eval_fraction", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--blank_threshold", type=float, default=0.05)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    # 模型 / 调度器
    p.add_argument("--model_config", type=str, default="config/model_cond.json")
    p.add_argument("--scheduler_config", type=str, default="config/flow_scheduler.json")
    p.add_argument("--pretrained_checkpoint", type=str, default=None,
                   help="可选：从已有权重 warm start（conv_in 因通道数不同会自动跳过）")
    # 训练超参
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--max_train_steps", type=int, default=30000)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="constant")
    p.add_argument("--lr_warmup_steps", type=int, default=500)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam"])
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--loss_type", type=str, default="l1", choices=["l1", "l2", "charbonnier"])
    p.add_argument("--charbonnier_eps", type=float, default=1e-3)
    p.add_argument("--use_weighting", action="store_true", default=True,
                   help="损失乘 cosmap(sigma) 权重（默认开）")
    p.add_argument("--no_weighting", dest="use_weighting", action="store_false")
    # 评估与保存
    p.add_argument("--milestone_steps", type=int, default=2500)
    p.add_argument("--validation_steps", type=int, default=2500)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--logging_dir", type=str, default="logs")
    return p.parse_args()


def compute_loss(model_pred, target, weighting, loss_type, charbonnier_eps, use_weighting):
    diff = model_pred.float() - target.float()
    if loss_type == "l1":
        elem = diff.abs()
    elif loss_type == "l2":
        elem = diff ** 2
    else:  # charbonnier
        elem = torch.sqrt(diff ** 2 + charbonnier_eps ** 2)
    if use_weighting and weighting is not None:
        elem = elem * weighting.float()
    return elem.mean()


def evaluate(model, dataloader, scheduler, weight_dtype, device, loss_type, charbonnier_eps,
             use_weighting, max_batches):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)  # 确定性评估
    total, count = 0.0, 0
    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            if step >= max_batches:
                break
            chi = batch["chi"].to(device=device, dtype=weight_dtype)
            phi = batch["phi"].to(device=device, dtype=weight_dtype)
            pos = batch["pos"].to(device=device, dtype=weight_dtype)
            noise = torch.randn(chi.shape, generator=gen, device=device).to(weight_dtype)
            t = torch.randint(0, 1000, (chi.shape[0],), device=device, generator=gen).long()
            x_t, weighting = scheduler.q_sample(x_start=chi, noise=noise, t=t)
            model_input = torch.cat([x_t, phi], dim=1)
            pred = model(x=model_input, timesteps=t, position_labels=pos)
            target = noise - chi
            loss = compute_loss(pred, target, weighting, loss_type, charbonnier_eps, use_weighting)
            total += loss.item() * chi.shape[0]
            count += chi.shape[0]
    model.train()
    return total / max(count, 1)


def main(args):
    set_seed(args.seed)
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
    )
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                        datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # 模型 + 调度器
    model = load_model(args.model_config)
    scheduler = load_scheduler(args.scheduler_config)

    if args.pretrained_checkpoint:
        ckpt = torch.load(args.pretrained_checkpoint, map_location="cpu", weights_only=False)
        sd = ckpt["module"] if isinstance(ckpt, dict) and "module" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(f"Pretrained warm start: missing={len(missing)} (应包含 conv_in), unexpected={len(unexpected)}")
        logger.info(f"  missing e.g. {missing[:5]}")

    model.to(accelerator.device, dtype=weight_dtype)

    # 优化器
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=args.learning_rate,
                        betas=(args.adam_beta1, args.adam_beta2),
                        eps=args.adam_epsilon, weight_decay=args.adam_weight_decay)

    # 数据
    train_set, eval_set, n_pairs = build_datasets(
        data_root=args.data_root, patch_size=tuple(args.patch_size),
        norm_chi=args.norm_chi, norm_phi=args.norm_phi,
        eval_fraction=args.eval_fraction, seed=args.split_seed,
        blank_threshold=args.blank_threshold, mode="random",
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.train_batch_size, shuffle=True,
        num_workers=args.dataloader_num_workers, pin_memory=True)
    eval_loader = torch.utils.data.DataLoader(
        eval_set, batch_size=args.train_batch_size, shuffle=False,
        num_workers=args.dataloader_num_workers, pin_memory=True)

    lr_scheduler = get_lr_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes)
    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler)

    num_update_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_per_epoch)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("***** Running conditional flow matching training *****")
    logger.info(f"  data_root = {args.data_root} (共 {n_pairs} 配对)")
    logger.info(f"  train = {len(train_set.pairs)}  eval = {len(eval_set.pairs)}")
    logger.info(f"  Num trainable params = {total_params}")
    logger.info(f"  in_channels = 2 (x_t + phi 条件)  loss = {args.loss_type}  weighting = {args.use_weighting}")
    logger.info(f"  norm_chi = {args.norm_chi}  norm_phi = {args.norm_phi}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    best_val = float("inf")
    first_epoch = 0
    if args.resume_from_checkpoint:
        path = os.path.basename(args.resume_from_checkpoint.rstrip("/\\"))
        full = os.path.join(args.output_dir, path)
        if os.path.exists(full):
            accelerator.load_state(full)
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_per_epoch
            logger.info(f"Resumed from {full} (global_step={global_step})")

    progress = tqdm(range(global_step, args.max_train_steps), initial=global_step,
                    total=args.max_train_steps, desc="Steps",
                    disable=not accelerator.is_local_main_process)

    model.train()
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                chi = batch["chi"].to(dtype=weight_dtype)
                phi = batch["phi"].to(dtype=weight_dtype)
                pos = batch["pos"].to(dtype=weight_dtype)
                noise = torch.randn_like(chi)
                t = torch.randint(0, 1000, (chi.shape[0],), device=chi.device).long()
                x_t, weighting = scheduler.q_sample(x_start=chi, noise=noise, t=t)
                model_input = torch.cat([x_t, phi], dim=1)
                pred = model(x=model_input, timesteps=t, position_labels=pos)
                target = noise - chi
                loss = compute_loss(pred, target, weighting, args.loss_type,
                                    args.charbonnier_eps, args.use_weighting)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress.set_postfix(**logs)

            if accelerator.sync_gradients:
                progress.update(1)
                global_step += 1
                if accelerator.is_main_process:
                    save_interval = args.milestone_steps
                    if global_step % save_interval == 0:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved milestone checkpoint to {save_path}")

                    if global_step % args.validation_steps == 0 and global_step > 0:
                        val = evaluate(model, eval_loader, scheduler, weight_dtype,
                                       accelerator.device, args.loss_type,
                                       args.charbonnier_eps, args.use_weighting, args.eval_batches)
                        logger.info(f"Step {global_step} | Val {args.loss_type}: {val:.6f} | Best: {best_val:.6f}")
                        if val < best_val:
                            best_val = val
                            best_path = os.path.join(args.output_dir, "best_model.pt")
                            torch.save(accelerator.unwrap_model(model).state_dict(), best_path)
                            logger.info(f"  -> New best! saved to {best_path}")
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    # 训练结束：最终也存一份 last_model
    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(model).state_dict(),
                   os.path.join(args.output_dir, "last_model.pt"))
        logger.info(f"Training finished. best_val={best_val:.6f}")
    accelerator.end_training()


if __name__ == "__main__":
    main(get_args())
