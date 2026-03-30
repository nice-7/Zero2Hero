import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import time
import traceback
import warnings
import torch
import torch.distributed as dist #支持多卡分布式训练
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler

warnings.filterwarnings('ignore')


def append_debug_log(message):
    if not is_main_process():
        return
    os.makedirs(os.path.dirname(args.debug_log_path), exist_ok=True)
    with open(args.debug_log_path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def gpu_memory_snapshot():
    if not torch.cuda.is_available() or "cuda" not in args.device:
        return {}
    device_index = torch.device(args.device).index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return {
        "gpu_allocated_mb": round(torch.cuda.memory_allocated(device_index) / 1024 / 1024, 2),
        "gpu_reserved_mb": round(torch.cuda.memory_reserved(device_index) / 1024 / 1024, 2),
        "gpu_max_allocated_mb": round(torch.cuda.max_memory_allocated(device_index) / 1024 / 1024, 2),
    }


def update_debug_state(**kwargs):
    if not is_main_process():
        return
    state = {
        "time": time.strftime('%Y-%m-%d %H:%M:%S'),
        "pid": os.getpid(),
        "device": args.device,
        "data_path": args.data_path,
    }
    state.update(kwargs)
    state.update(gpu_memory_snapshot())
    os.makedirs(os.path.dirname(args.debug_state_path), exist_ok=True)
    with open(args.debug_state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def maybe_update_heartbeat(epoch, step, iters, loss=None):
    if step == 1 or step % args.heartbeat_interval == 0 or step == iters - 1:
        payload = {
            "status": "heartbeat",
            "epoch": epoch + 1,
            "step": step,
            "total_iters": iters,
        }
        if loss is not None:
            payload["loss"] = round(loss, 6)
        update_debug_state(**payload)


def preflight_dataset_check(train_ds):
    append_debug_log("preflight dataset check start")
    start = time.time()
    sample_input_ids, sample_labels = train_ds[0]
    elapsed = time.time() - start
    append_debug_log(
        f"preflight dataset check ok sample_len={len(sample_input_ids)} "
        f"label_len={len(sample_labels)} elapsed_sec={elapsed:.3f}"
    )
    update_debug_state(
        status="dataset_preflight_ok",
        epoch=0,
        step=0,
        total_iters=0,
        sample_len=len(sample_input_ids),
        sample_elapsed_sec=round(elapsed, 3),
    )


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    append_debug_log(f"train_epoch start epoch={epoch + 1} total_iters={iters} start_step={start_step}")
    update_debug_state(status="epoch_started", epoch=epoch + 1, step=start_step, total_iters=iters)
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        try:
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)
            lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            with autocast_ctx:
                res = model(input_ids, labels=labels)
                loss = res.loss + res.aux_loss
                loss = loss / args.accumulation_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            if step % args.log_interval == 0 or step == iters - 1:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps
                current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
                current_logits_loss = current_loss - current_aux_loss
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
                Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
                append_debug_log(
                    f"progress epoch={epoch + 1} step={step}/{iters} loss={current_loss:.4f} "
                    f"logits_loss={current_logits_loss:.4f} aux_loss={current_aux_loss:.4f} lr={current_lr:.8f}"
                )
                update_debug_state(
                    status="running",
                    epoch=epoch + 1,
                    step=step,
                    total_iters=iters,
                    loss=round(current_loss, 6),
                    logits_loss=round(current_logits_loss, 6),
                    aux_loss=round(current_aux_loss, 6),
                    learning_rate=current_lr,
                    elapsed_sec=round(spend_time, 2),
                    eta_min=float(eta_min),
                )
                if wandb:
                    wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})
                maybe_update_heartbeat(epoch, step, iters, current_loss)
            else:
                maybe_update_heartbeat(epoch, step, iters)

            if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
                model.eval()
                moe_suffix = '_moe' if lm_config.use_moe else ''
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                state_dict = raw_model.state_dict()
                torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
                lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints')
                append_debug_log(f"checkpoint saved epoch={epoch + 1} step={step}")
                update_debug_state(status="checkpoint_saved", epoch=epoch + 1, step=step, total_iters=iters)
                model.train()
                del state_dict

            del input_ids, labels, res, loss
        except Exception as e:
            append_debug_log(f"exception at epoch={epoch + 1} step={step}: {repr(e)}")
            append_debug_log(traceback.format_exc())
            update_debug_state(status="failed", epoch=epoch + 1, step=step, total_iters=iters, error=repr(e))
            raise
    append_debug_log(f"train_epoch finished epoch={epoch + 1}")
    update_debug_state(status="epoch_finished", epoch=epoch + 1, step=iters, total_iters=iters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default=os.path.join(PROJECT_ROOT, "out"), help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数（建议1轮zero或2-6轮充分训练）")
    parser.add_argument("--batch_size", type=int, default=48, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default=os.path.join(PROJECT_ROOT, "dataset", "pretrain_t2t_mini_ids.jsonl"), help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--debug_log_path", type=str, default=os.path.join(PROJECT_ROOT, "logs", "pretrain_debug.log"), help="训练排查日志路径")
    parser.add_argument("--debug_state_path", type=str, default=os.path.join(PROJECT_ROOT, "logs", "pretrain_debug_state.json"), help="训练最新状态路径")
    parser.add_argument("--heartbeat_interval", type=int, default=50, help="每隔多少步刷新一次调试状态")
    parser.add_argument("--debug_dataloader_sync", default=0, type=int, choices=[0, 1], help="是否切换到单进程DataLoader排查worker问题")
    parser.add_argument("--dataloader_timeout", type=int, default=120, help="DataLoader等待单个batch的超时时间（秒）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.debug_log_path), exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='checkpoints') if args.from_resume==1 else None
    append_debug_log(f"process started pid={os.getpid()} device={args.device} data_path={args.data_path}")
    update_debug_state(status="started", epoch=0, step=0, total_iters=0)
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    preflight_dataset_check(train_ds)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    dataloader_workers = 0 if args.debug_dataloader_sync == 1 else args.num_workers
    append_debug_log(
        f"dataset ready samples={len(train_ds)} batch_size={args.batch_size} "
        f"num_workers={dataloader_workers} accumulation_steps={args.accumulation_steps} "
        f"debug_dataloader_sync={args.debug_dataloader_sync}"
    )
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
        append_debug_log(f"resume loaded epoch={start_epoch} step={start_step}")
    
    # ========== 7. DDP包模型 ==========
    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        pin_memory = "cuda" in args.device
        timeout = 0 if dataloader_workers == 0 else args.dataloader_timeout
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=dataloader_workers,
            pin_memory=pin_memory,
            timeout=timeout,
        )
        append_debug_log(
            f"epoch={epoch + 1} loader_len={len(loader)} skip={skip} "
            f"num_workers={dataloader_workers} pin_memory={pin_memory} timeout={timeout}"
        )
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized(): dist.destroy_process_group()
