"""
Drift-QSM 单步生成训练脚本（v5 原型）
=====================================
把 CondFlowQSM v4 的条件流匹配替换为**漂移模型（Drifting Models）**训练范式
（"Generative Modeling via Drifting"，He Kaiming 团队 2026）：

- **无 σ、无 scheduler、无 ODE**：网络单步直接从噪声/零初始图 + 条件 phi 输出 χ̂。
  模型第一通道的语义从 v4 的 x_t（加噪图）变为 z（新鲜高斯噪声，或全零确定性变体），
  通道数与 v4 完全一致 → **可从 v4 checkpoint warm start**（conv_in 结构不变）。
- **训练目标（固定点形式）**：
      target = sg( x̂ + V(x̂) )，  main_loss = L1(x̂, target)
  V 为反称漂移场（modules/drift.py）：GT chi 吸引 + 历史生成样本（memory bank）排斥。
- **物理损失直接作用在 x̂ 上**：x̂ 本身就是干净 χ 估计，v2.1 的锥区/偶极子前向/
  Sobel 边缘损失原样复用，不再需要 v3 的 σ 感知过滤（没有 σ 了）。
- **验证指标改为单步重建 L1**：val = L1(x̂, chi)（固定 z 种子，确定性），
  比漂移损失本身更直接反映重建质量；漂移诊断量（tau/attract/repel）随训练日志输出。

关键工程点
----------
1. **warmup**：漂移场是分布匹配，训练初期 x̂ 是垃圾、bank 是空的，
   纯吸引无平衡会崩（论文消融）。前 --drift_warmup_steps 个**优化步**用普通
   L1(x̂, chi) 回归（同时填充 bank），之后切换到漂移损失。默认 64 步，
   按 batch2×accum4 估算足以把 256 容量的 bank 填满两轮。
2. **memory bank**：历史生成样本 FIFO 队列（默认 256 条，fp16，约 134MB 显存），
   解决 3D batch 小（1~2）导致的负样本不足。bank 随 milestone checkpoint
   存为 drift_bank.pt，断点续训可恢复（没有则自动重新 warmup 一小段）。
3. **温度自适应**：τ = temp_scale × batch 内平均成对距离（detach），
   解决 64³ 高维距离集中问题；失衡时看日志里 attract_rms / repel_rms 量级。
4. 与 v4 的差异**只在训练目标与第一通道语义**：数据集、归一化（含 v4 自适应
   归一化三件套）、TKD 通道、EMA、z 边缘降权全部原样复用。

用法示例（服务器，与 v4 scripts/train.sh 对齐）：
  python train_drift.py \
    --data_root /qsm-workspace/qsm_phantom_linux/xqsm_training/dataset/data \
    --output_dir output/drift_v5 \
    --model_config config/model_cond_v3.json \
    --adaptive_norm --cond_noise_std 0.015 --z_margin 4 \
    --use_tkd_input --tkd_thresh 0.1 \
    --train_batch_size 2 --gradient_accumulation_steps 4 \
    --max_train_steps 30000 --learning_rate 1e-4 --lr_scheduler cosine \
    --edge_loss_weight 0.2 --cone_loss_weight 0.2 --physics_loss_weight 0.1 \
    --ema_decay 0.999 --mixed_precision bf16 \
    --bank_size 256 --drift_warmup_steps 64
"""
import argparse
import logging
import os
import math
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from transformers import get_scheduler as get_lr_scheduler

from dataset_cond import build_datasets
from modules.config import load_model
from modules.drift import DriftBank, compute_drift_field
# 复用 v4 的全部损失/工具实现（同目录 import，保持单一事实源）
from train_cond import (compute_loss, edge_loss_3d, build_dipole_kernel,
                        cone_streak_loss, dipole_forward_loss, tkd_prior, EMA)

logger = get_logger(__name__)


def get_args():
    p = argparse.ArgumentParser(description="Drift-QSM single-step training (v5 prototype)")
    # 数据（与 v4 完全一致）
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--patch_size", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--norm_chi", type=float, default=2.0)
    p.add_argument("--norm_phi", type=float, default=1.0)
    p.add_argument("--eval_fraction", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--blank_threshold", type=float, default=0.05)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    p.add_argument("--adaptive_norm", action="store_true")
    p.add_argument("--cond_noise_std", type=float, default=0.0)
    p.add_argument("--z_margin", type=int, default=0)
    # 模型
    p.add_argument("--model_config", type=str, default="config/model_cond_v3.json")
    p.add_argument("--pretrained_checkpoint", type=str, default=None,
                   help="可从 v4 flow matching checkpoint warm start（结构完全一致，"
                        "仅第一通道语义从 x_t 变为 z）")
    p.add_argument("--use_tkd_input", action="store_true")
    p.add_argument("--tkd_thresh", type=float, default=0.1)
    p.add_argument("--b0_dir", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    # 训练超参
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_train_steps", type=int, default=30000)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=500)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adam"])
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--loss_type", type=str, default="l1", choices=["l1", "l2", "charbonnier"])
    p.add_argument("--charbonnier_eps", type=float, default=1e-3)
    # 物理附加损失（直接作用在 x̂ 上，无 σ 过滤）
    p.add_argument("--edge_loss_weight", type=float, default=0.0)
    p.add_argument("--cone_loss_weight", type=float, default=0.0)
    p.add_argument("--cone_thresh", type=float, default=0.05)
    p.add_argument("--physics_loss_weight", type=float, default=0.0)
    # EMA
    p.add_argument("--ema_decay", type=float, default=0.0)
    # ---- 漂移模型专用 ----
    p.add_argument("--deterministic_z", action="store_true",
                   help="第一通道用全零而非高斯噪声（确定性重建变体；默认用噪声，贴合原论文）")
    p.add_argument("--drift_pool_size", type=int, default=16,
                   help="漂移场距离计算的下采样边长（默认 16³）")
    p.add_argument("--drift_temp_scale", type=float, default=1.0,
                   help="温度缩放：τ = 该值 × batch 内平均成对距离")
    p.add_argument("--repel_weight", type=float, default=1.0,
                   help="排斥项权重（1.0=标准反称场；训练不稳可降到 0.5~0.8）")
    p.add_argument("--pair_boost", type=float, default=1.0,
                   help="配对 GT 的吸引 logit 偏置（1.0=不加；配对重建可试 2~4）")
    p.add_argument("--bank_size", type=int, default=256,
                   help="memory bank 容量（历史生成样本负样本池；256 条约占 134MB 显存）")
    p.add_argument("--drift_warmup_steps", type=int, default=64,
                   help="前 N 个优化步用普通 L1 回归热身并填充 bank，之后切漂移损失")
    # 评估与保存
    p.add_argument("--milestone_steps", type=int, default=2500)
    p.add_argument("--validation_steps", type=int, default=2500)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--logging_dir", type=str, default="logs")
    return p.parse_args()


def build_model_input(z, phi, args, dipole_d, weight_dtype):
    """拼接模型输入：concat(z, phi[, tkd])。与 v4 同结构，第一通道语义为 z。"""
    if getattr(args, "use_tkd_input", False):
        tkd = tkd_prior(phi, dipole_d, args.phys_scale, args.tkd_thresh).to(weight_dtype)
        return torch.cat([z, phi, tkd], dim=1)
    return torch.cat([z, phi], dim=1)


def add_physics_losses(loss, x_hat, chi, phi, dipole_d, args):
    """v2.1 物理损失直接作用在单步输出 x̂ 上（它本身就是干净 χ 估计）。

    返回 (total_loss, parts)，parts 为未乘权重的分项标量（日志诊断用）。
    """
    parts = {}
    if args.edge_loss_weight > 0:
        l = edge_loss_3d(x_hat, chi)
        loss = loss + args.edge_loss_weight * l
        parts["edge"] = l.detach().float().item()
    if args.cone_loss_weight > 0:
        l = cone_streak_loss(x_hat, chi, dipole_d, args.cone_thresh)
        loss = loss + args.cone_loss_weight * l
        parts["cone"] = l.detach().float().item()
    if args.physics_loss_weight > 0:
        l = dipole_forward_loss(x_hat, phi, dipole_d, args.phys_scale)
        loss = loss + args.physics_loss_weight * l
        parts["physics"] = l.detach().float().item()
    return loss, parts


@torch.no_grad()
def evaluate(model, dataloader, weight_dtype, device, max_batches, args, dipole_d):
    """确定性验证：单步前向，val = L1(x̂, chi)（重建指标，比漂移损失更直接）。

    z 用固定种子的噪声（或全零），保证不同 step 的 val 可比。
    """
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)
    total, count = 0.0, 0
    for step, batch in enumerate(dataloader):
        if step >= max_batches:
            break
        chi = batch["chi"].to(device=device, dtype=weight_dtype)
        phi = batch["phi"].to(device=device, dtype=weight_dtype)
        pos = batch["pos"].to(device=device, dtype=weight_dtype)
        if args.deterministic_z:
            z = torch.zeros_like(chi)
        else:
            z = torch.randn(chi.shape, generator=gen, device=device).to(weight_dtype)
        mi = build_model_input(z, phi, args, dipole_d, weight_dtype)
        t0 = torch.zeros(chi.shape[0], dtype=torch.long, device=device)
        x_hat = model(x=mi, timesteps=t0, position_labels=pos)
        l = (x_hat.float() - chi.float()).abs().mean()
        total += l.item() * chi.shape[0]
        count += chi.shape[0]
    model.train()
    return total / max(count, 1)


def main(args):
    args.phys_scale = 1.0 if getattr(args, "adaptive_norm", False) else args.norm_chi / args.norm_phi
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

    # ---------- 模型（无 scheduler：漂移范式没有 σ 时间表） ----------
    model = load_model(args.model_config)
    if args.pretrained_checkpoint:
        ckpt = torch.load(args.pretrained_checkpoint, map_location="cpu", weights_only=False)
        sd = ckpt["module"] if isinstance(ckpt, dict) and "module" in ckpt else ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        logger.info(f"Warm start: missing={len(missing)} unexpected={len(unexpected)}")
    model.to(accelerator.device, dtype=weight_dtype)

    dipole_d = None
    if args.cone_loss_weight > 0 or args.physics_loss_weight > 0 or args.use_tkd_input:
        dipole_d = build_dipole_kernel(tuple(args.patch_size), accelerator.device, args.b0_dir)
        cone_frac = (dipole_d.abs() < args.cone_thresh).float().mean().item()
        logger.info(f"  dipole kernel built: 锥区占比={cone_frac:.1%}")

    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=args.learning_rate,
                        betas=(args.adam_beta1, args.adam_beta2),
                        eps=args.adam_epsilon, weight_decay=args.adam_weight_decay)

    train_set, eval_set, n_pairs = build_datasets(
        data_root=args.data_root, patch_size=tuple(args.patch_size),
        norm_chi=args.norm_chi, norm_phi=args.norm_phi,
        eval_fraction=args.eval_fraction, seed=args.split_seed,
        blank_threshold=args.blank_threshold, mode="random",
        adaptive_norm=args.adaptive_norm, cond_noise_std=args.cond_noise_std,
        z_margin=args.z_margin,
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

    ema = None
    if args.ema_decay > 0:
        ema = EMA(accelerator.unwrap_model(model), args.ema_decay)
        logger.info(f"  EMA enabled: decay={args.ema_decay}")

    # ---------- 漂移场 memory bank（排斥项负样本池） ----------
    bank = DriftBank(capacity=args.bank_size, pool_size=args.drift_pool_size,
                     device=accelerator.device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("***** Running Drift-QSM single-step training (v5) *****")
    logger.info(f"  data_root = {args.data_root} (共 {n_pairs} 配对)")
    logger.info(f"  train = {len(train_set.pairs)}  eval = {len(eval_set.pairs)}  params = {total_params}")
    logger.info(f"  deterministic_z={args.deterministic_z} bank={args.bank_size} "
                f"warmup={args.drift_warmup_steps} temp_scale={args.drift_temp_scale} "
                f"repel={args.repel_weight} pair_boost={args.pair_boost}")
    logger.info(f"  edge={args.edge_loss_weight} cone={args.cone_loss_weight} "
                f"physics={args.physics_loss_weight} ema={args.ema_decay}")

    # ---------- 断点续训（含 bank 恢复；无 bank 文件则自动短热身重填） ----------
    global_step = 0
    best_val = float("inf")
    first_epoch = 0
    resumed_past_warmup = False
    if args.resume_from_checkpoint:
        path = os.path.basename(args.resume_from_checkpoint.rstrip("/\\"))
        full = os.path.join(args.output_dir, path)
        if os.path.exists(full):
            accelerator.load_state(full)
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_per_epoch
            logger.info(f"Resumed from {full} (global_step={global_step})")
            if ema is not None:
                ema_path = os.path.join(full, "ema_state.pt")
                if os.path.exists(ema_path):
                    ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))
            bank_path = os.path.join(full, "drift_bank.pt")
            if os.path.exists(bank_path):
                bd = torch.load(bank_path, map_location=accelerator.device)
                bank.maps, bank.feats = bd["maps"], bd["feats"]
                logger.info(f"  Drift bank resumed: {len(bank)} 条")
            elif global_step >= args.drift_warmup_steps:
                # 续训点已过热身期但 bank 丢失：强制短热身重填，避免纯吸引崩溃
                resumed_past_warmup = True
                logger.warning("  bank 文件缺失，强制 32 步短热身重填 bank")

    warmup_steps = 32 if resumed_past_warmup else args.drift_warmup_steps
    progress = tqdm(range(global_step, args.max_train_steps), initial=global_step,
                    total=args.max_train_steps, desc="Steps",
                    disable=not accelerator.is_local_main_process)

    # ---------- 训练主循环 ----------
    model.train()
    drift_stats = {}
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                chi = batch["chi"].to(dtype=weight_dtype)
                phi = batch["phi"].to(dtype=weight_dtype)
                pos = batch["pos"].to(dtype=weight_dtype)
                zw = batch["zw"].float() if args.z_margin > 0 else None
                # 单步前向：z（噪声或全零）+ phi[, tkd] → x̂，t 恒为 0（无时间条件）
                if args.deterministic_z:
                    z = torch.zeros_like(chi)
                else:
                    z = torch.randn_like(chi)
                mi = build_model_input(z, phi, args, dipole_d, weight_dtype)
                t0 = torch.zeros(chi.shape[0], dtype=torch.long, device=chi.device)
                x_hat = model(x=mi, timesteps=t0, position_labels=pos)

                in_warmup = global_step < warmup_steps
                if in_warmup:
                    # 热身：普通 L1 回归（同时填充 bank），漂移场尚未可信
                    main_loss = compute_loss(x_hat, chi, None, args.loss_type,
                                             args.charbonnier_eps, use_weighting=False,
                                             voxel_w=zw)
                else:
                    # 漂移损失：target = sg(x̂ + V(x̂))，V 由 GT 吸引 − bank 排斥构成
                    bank_maps, bank_feats = bank.get(chi.device)
                    target, drift_stats = compute_drift_field(
                        x_hat.float().detach(), chi.float(),
                        bank_maps=bank_maps, bank_feats=bank_feats,
                        pool_size=args.drift_pool_size,
                        temp_scale=args.drift_temp_scale,
                        repel_weight=args.repel_weight,
                        pair_boost=args.pair_boost)
                    main_loss = compute_loss(x_hat, target, None, args.loss_type,
                                             args.charbonnier_eps, use_weighting=False,
                                             voxel_w=zw)
                # 物理损失：直接作用在单步输出 x̂ 上（v2.1 损失原样复用，无 σ 过滤）
                loss, parts = add_physics_losses(main_loss, x_hat, chi, phi, dipole_d, args)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                if ema is not None and accelerator.sync_gradients:
                    ema.update(accelerator.unwrap_model(model))
                # 当前 batch 的生成样本入 bank（detach；每个 micro-batch 都入）
                bank.push(x_hat.float())

            logs = {"loss": round(loss.detach().item(), 4),
                    "main": round(main_loss.detach().float().item(), 4),
                    "mode": "warm" if in_warmup else "drift",
                    "lr": lr_scheduler.get_last_lr()[0]}
            logs.update({k: round(v, 4) for k, v in parts.items()})
            if not in_warmup and drift_stats:
                logs.update({"tau": f"{drift_stats['tau']:.2e}",
                             "att": round(drift_stats["attract_rms"], 4),
                             "rep": round(drift_stats["repel_rms"], 4)})
            progress.set_postfix(**logs)

            if accelerator.sync_gradients:
                progress.update(1)
                global_step += 1
                if global_step == warmup_steps and accelerator.is_main_process:
                    logger.info(f"=== warmup 结束（bank {len(bank)} 条），切换到漂移损失 ===")
                if accelerator.is_main_process:
                    if global_step % args.milestone_steps == 0:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        if ema is not None:
                            torch.save(ema.state_dict(), os.path.join(save_path, "ema_state.pt"))
                        torch.save({"maps": bank.maps, "feats": bank.feats},
                                   os.path.join(save_path, "drift_bank.pt"))
                        logger.info(f"Saved milestone checkpoint to {save_path}")

                    if global_step % args.validation_steps == 0 and global_step > 0:
                        ema_backup = None
                        if ema is not None:
                            ema_backup = ema.copy_to(accelerator.unwrap_model(model))
                        val = evaluate(model, eval_loader, weight_dtype, accelerator.device,
                                       args.eval_batches, args, dipole_d)
                        if val < best_val:
                            best_val = val
                            torch.save(accelerator.unwrap_model(model).state_dict(),
                                       os.path.join(args.output_dir, "best_model.pt"))
                            logger.info(f"  -> New best! saved (val L1={best_val:.6f})")
                        if ema is not None:
                            ema.restore(accelerator.unwrap_model(model), ema_backup)
                        logger.info(f"Step {global_step} | Val L1: {val:.6f} | Best: {best_val:.6f}")
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(model).state_dict(),
                   os.path.join(args.output_dir, "last_model.pt"))
        logger.info(f"Training finished. best_val_L1={best_val:.6f}")
    accelerator.end_training()


if __name__ == "__main__":
    main(get_args())
