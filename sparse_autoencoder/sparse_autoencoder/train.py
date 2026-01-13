import os
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sparse_autoencoder.kernels import *
from torch.distributed import ReduceOp
import numpy as np
from perf_timing import SectionTimer, GPUTimer  
from perf_timing import RUN_STATE 
from time import perf_counter
from perf_timing import perf_flag
from perf_timing import SectionTimer, GPUTimer, EpochAgg, RUN_STATE
RANK = int(os.environ.get("RANK", "0"))
import glob
import wandb
from datetime import datetime
import os, json, re
import shutil
from collections import deque

def log_dead_latents(ae, cfg, step: int, epoch: int, logger=None, tag_prefix="stats"):

    with torch.no_grad():
        m = (ae.stats_last_nonzero > ae.dead_steps_threshold)
        dead_count = int(m.sum().item())
        total = int(ae.n_dirs_local)
        dead_frac = dead_count / max(1, total)

        print0(f"[dead] step {step} epoch {epoch+1}: count={dead_count} frac={dead_frac:.4f}", flush=True)
        if logger is not None:
            logger.logkv(f"{tag_prefix}/dead_count", dead_count)
            logger.logkv(f"{tag_prefix}/dead_frac", dead_frac)

        if getattr(cfg, "wandb_project", None):
            wandb.log({
                f"{tag_prefix}/dead_count": dead_count,
                f"{tag_prefix}/dead_frac": dead_frac,
            }, step=step)

        HIST_EVERY = int(getattr(cfg, "dead_hist_every_steps", 0))
        if HIST_EVERY and (step % HIST_EVERY == 0):
            last_nz = ae.stats_last_nonzero.clone().to(torch.float32).cpu().numpy()
            if getattr(cfg, "wandb_project", None):
                wandb.log({f"{tag_prefix}/last_nonzero_hist": wandb.Histogram(last_nz)}, step=step)


def run_eval_block(ae, cfg, global_step, epoch, device, bs_eval, mse_scale):
    def _eval_one(tag_name, path):
        try:
            loss = eval_loss_on_npy(ae, path, bs_eval, device)
            print0(f"[eval] epoch {epoch+1} step {global_step} {tag_name}={loss:.6f}", flush=True)
            if getattr(cfg, "wandb_project", None):
                wandb.log({f"test/{tag_name}": float(loss)*float(mse_scale),
                           "epoch": epoch + 1,
                           "global_step": global_step}, step=global_step)
        except FileNotFoundError as e:
            print0(f"[eval] skipped {tag_name} (missing file): {e}", flush=True)
        except Exception as e:
            print0(f"[eval] error {tag_name}: {repr(e)}", flush=True)

    if cfg.test_files_map:
        for tag, path in sorted(cfg.test_files_map.items()):
            _eval_one(tag, path)

    if getattr(cfg, "test_allt_path", None):
        _eval_one("allT", cfg.test_allt_path)

def make_loss_fn(cfg, mse_scale):
    def _loss(ae, x, recons, info, logger):
        mse_term = mse_scale * F.mse_loss(recons, x)
        mse_term = logger.logkv("loss/mse", mse_term)

        aux_term = 0.0
        aux_inds = info.get("auxk_inds")
        aux_vals = info.get("auxk_vals")
        if (aux_inds is not None) and (aux_vals is not None) and cfg.use_aux:
            aux_rec = ae.decode_sparse(aux_inds, aux_vals)
            resid_target = x - recons.detach() + ae.pre_bias.detach()
            aux_term = cfg.auxk_coef * normalized_mse(aux_rec, resid_target)
            aux_term = logger.logkv("loss/aux", aux_term)
        else:
            aux_term = logger.logkv("loss/aux", 0.0)

        total = mse_term + aux_term
        logger.logkv("loss/total", total)
        return total
    return _loss



def normalized_mse(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return F.mse_loss(x, y) / (y.pow(2).mean() + eps)




@dataclass
class Comm:
    group: torch.distributed.ProcessGroup

    def all_reduce(self, x, op=ReduceOp.SUM, async_op=False):
        return dist.all_reduce(x, op=op, group=self.group, async_op=async_op)

    def all_gather(self, out_tensor: torch.Tensor, src_tensor: torch.Tensor, async_op=False):
        return dist.all_gather_into_tensor(out_tensor, src_tensor, group=self.group, async_op=async_op)

    def broadcast(self, x, src, async_op=False):
        return dist.broadcast(x, src, group=self.group, async_op=async_op)

    def barrier(self):
        return dist.barrier(group=self.group)

    def size(self):
        return self.group.size()


@dataclass
class ShardingComms:
    n_replicas: int
    n_op_shards: int
    dp_rank: int
    sh_rank: int
    dp_comm: Comm | None
    sh_comm: Comm | None
    _rank: int

    def sh_allreduce_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sh_comm is None:
            return x

        class AllreduceForward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input):
                assert self.sh_comm is not None
                self.sh_comm.all_reduce(input, async_op=True)
                return input

            @staticmethod
            def backward(ctx, grad_output):
                return grad_output

        return AllreduceForward.apply(x)  # type: ignore

    def sh_allreduce_backward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sh_comm is None:
            return x

        class AllreduceBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, input):
                return input

            @staticmethod
            def backward(ctx, grad_output):
                grad_output = grad_output.clone()
                assert self.sh_comm is not None
                self.sh_comm.all_reduce(grad_output, async_op=True)
                return grad_output

        return AllreduceBackward.apply(x)  # type: ignore

    def init_broadcast_(self, autoencoder):
        if self.dp_comm is not None:
            for p in autoencoder.parameters():
                self.dp_comm.broadcast(
                    maybe_transpose(p.data),
                    replica_shard_to_rank(
                        replica_idx=0,
                        shard_idx=self.sh_rank,
                        n_op_shards=self.n_op_shards,
                    ),
                )
        
        if self.sh_comm is not None:
            # pre_bias is the same across all shards
            self.sh_comm.broadcast(
                autoencoder.pre_bias.data,
                replica_shard_to_rank(
                    replica_idx=self.dp_rank,
                    shard_idx=0,
                    n_op_shards=self.n_op_shards,
                ),
            )

    def dp_allreduce_(self, autoencoder) -> None:
        if self.dp_comm is None:
            return

        for param in autoencoder.parameters():
            if param.grad is not None:
                self.dp_comm.all_reduce(maybe_transpose(param.grad), op=ReduceOp.AVG, async_op=True)

        # make sure statistics for dead neurons are correct
        self.dp_comm.all_reduce(  # type: ignore
            autoencoder.stats_last_nonzero, op=ReduceOp.MIN, async_op=True
        )

    def sh_allreduce_scale(self, scaler):
        if self.sh_comm is None:
            return

        if hasattr(scaler, "_scale") and scaler._scale is not None:
            self.sh_comm.all_reduce(scaler._scale, op=ReduceOp.MIN, async_op=True)
            self.sh_comm.all_reduce(scaler._growth_tracker, op=ReduceOp.MIN, async_op=True)

    def _sh_comm_op(self, x, op):
        if isinstance(x, (float, int)):
            x = torch.tensor(x, device="cuda")

        if not x.is_cuda:
            x = x.cuda()

        if self.sh_comm is None:
            return x

        out = x.clone()
        self.sh_comm.all_reduce(x, op=op, async_op=True)
        return out

    def sh_sum(self, x: torch.Tensor) -> torch.Tensor:
        return self._sh_comm_op(x, ReduceOp.SUM)

    def all_broadcast(self, x: torch.Tensor) -> torch.Tensor:
        if self.dp_comm is not None:
            self.dp_comm.broadcast(
                x,
                replica_shard_to_rank(
                    replica_idx=0,
                    shard_idx=self.sh_rank,
                    n_op_shards=self.n_op_shards,
                ),
            )

        if self.sh_comm is not None:
            self.sh_comm.broadcast(
                x,
                replica_shard_to_rank(
                    replica_idx=self.dp_rank,
                    shard_idx=0,
                    n_op_shards=self.n_op_shards,
                ),
            )

        return x


def make_torch_comms(n_op_shards=4, n_replicas=2):
    if "RANK" not in os.environ:
        assert n_op_shards == 1
        assert n_replicas == 1
        return TRIVIAL_COMMS

    rank = int(os.environ.get("RANK"))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank % 8)

    print(f"{rank=}, {world_size=}")
    dist.init_process_group("nccl")

    my_op_shard_idx = rank % n_op_shards
    my_replica_idx = rank // n_op_shards

    shard_rank_lists = [list(range(i, i + n_op_shards)) for i in range(0, world_size, n_op_shards)]

    shard_groups = [dist.new_group(shard_rank_list) for shard_rank_list in shard_rank_lists]

    my_shard_group = shard_groups[my_replica_idx]

    replica_rank_lists = [
        list(range(i, n_op_shards * n_replicas, n_op_shards)) for i in range(n_op_shards)
    ]

    replica_groups = [dist.new_group(replica_rank_list) for replica_rank_list in replica_rank_lists]

    my_replica_group = replica_groups[my_op_shard_idx]

    torch.distributed.all_reduce(torch.ones(1).cuda())
    torch.cuda.synchronize()

    dp_comm = Comm(group=my_replica_group)
    sh_comm = Comm(group=my_shard_group)

    return ShardingComms(
        n_replicas=n_replicas,
        n_op_shards=n_op_shards,
        dp_comm=dp_comm,
        sh_comm=sh_comm,
        dp_rank=my_replica_idx,
        sh_rank=my_op_shard_idx,
        _rank=rank,
    )


def replica_shard_to_rank(replica_idx, shard_idx, n_op_shards):
    return replica_idx * n_op_shards + shard_idx


TRIVIAL_COMMS = ShardingComms(
    n_replicas=1,
    n_op_shards=1,
    dp_rank=0,
    sh_rank=0,
    dp_comm=None,
    sh_comm=None,
    _rank=0,
)


def sharded_topk(x, k, sh_comm, capacity_factor=None):
    batch = x.shape[0]

    if sh_comm is None:
        k_in = min(int(k * (capacity_factor or 1)), k) if capacity_factor is not None else k
    else:
        if capacity_factor is not None:
            k_in = min(int(k * capacity_factor // sh_comm.size()), k)
        else:
            k_in = k

    topk = torch.topk(x, k=k_in, dim=-1)
    inds = topk.indices
    vals = topk.values

    if sh_comm is None:
        return inds, vals

    all_vals = torch.empty(sh_comm.size(), batch, k_in, dtype=vals.dtype, device=vals.device)
    sh_comm.all_gather(all_vals, vals, async_op=True)

    all_vals = all_vals.permute(1, 0, 2)  # put shard dim next to k
    all_vals = all_vals.reshape(batch, -1)  # flatten shard into k

    all_topk = torch.topk(all_vals, k=k, dim=-1)
    global_topk = all_topk.values

    dummy_vals = torch.zeros_like(vals)
    dummy_inds = torch.zeros_like(inds)

    my_inds = torch.where(vals >= global_topk[:, [-1]], inds, dummy_inds)
    my_vals = torch.where(vals >= global_topk[:, [-1]], vals, dummy_vals)

    return my_inds, my_vals


## autoencoder


class FastAutoencoder(nn.Module):
    """
    Top-K Autoencoder with sparse kernels. Implements:

        latents = relu(topk(encoder(x - pre_bias) + latent_bias))
        recons = decoder(latents) + pre_bias
    """

    def __init__(
        self,
        n_dirs_local: int,
        d_model: int,
        k: int,
        auxk: int | None,
        dead_steps_threshold: int,
        comms: ShardingComms | None = None,
    ):
        super().__init__()
        self.n_dirs_local = n_dirs_local
        self.d_model = d_model
        self.k = k
        self.auxk = auxk
        self.comms = comms if comms is not None else TRIVIAL_COMMS
        self.dead_steps_threshold = dead_steps_threshold

        self.encoder = nn.Linear(d_model, n_dirs_local, bias=False)
        self.decoder = nn.Linear(n_dirs_local, d_model, bias=False)

        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(n_dirs_local))

        self.stats_last_nonzero: torch.Tensor
        self.register_buffer("stats_last_nonzero", torch.zeros(n_dirs_local, dtype=torch.long))

        def auxk_mask_fn(x):
            dead_mask = self.stats_last_nonzero > dead_steps_threshold
            x.data *= dead_mask  # inplace to save memory
            return x

        self.auxk_mask_fn = auxk_mask_fn

        ## initialization

        # "tied" init
        self.decoder.weight.data = self.encoder.weight.data.T.clone()

        # store decoder in column major layout for kernel
        self.decoder.weight.data = self.decoder.weight.data.T.contiguous().T

        unit_norm_decoder_(self)

    @property
    def n_dirs(self):
        return self.n_dirs_local * self.comms.n_op_shards
    
    def forward(self, x):
        class EncWrapper(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, pre_bias, weight, latent_bias):
                x = x - pre_bias
                latents_pre_act = F.linear(x, weight, latent_bias)

                inds, vals = sharded_topk(
                    latents_pre_act,
                    k=self.k,
                    sh_comm=self.comms.sh_comm,
                    capacity_factor=4,
                )

                ## set num nonzero stat ##
                tmp = torch.zeros_like(self.stats_last_nonzero)
                tmp.scatter_add_(
                    0,
                    inds.reshape(-1),
                    (vals > 1e-3).to(tmp.dtype).reshape(-1),
                )
                self.stats_last_nonzero *= 1 - tmp.clamp(max=1)
                self.stats_last_nonzero += 1
                ## end stats ##

                ## auxk
                if self.auxk is not None:  # for auxk
                    # IMPORTANT: has to go after stats update!
                    # WARN: auxk_mask_fn can mutate latents_pre_act!
                    auxk_inds, auxk_vals = sharded_topk(
                        self.auxk_mask_fn(latents_pre_act),
                        k=self.auxk,
                        sh_comm=self.comms.sh_comm,
                        capacity_factor=2,
                    )
                    ctx.save_for_backward(x, weight, inds, auxk_inds)
                else:
                    ctx.save_for_backward(x, weight, inds)
                    auxk_inds = None
                    auxk_vals = None

                ## end auxk

                return (
                    inds,
                    vals,
                    auxk_inds,
                    auxk_vals,
                )

            @staticmethod
            def backward(ctx, _, grad_vals, __, grad_auxk_vals):
                # encoder backwards
                if self.auxk is not None:
                    x, weight, inds, auxk_inds = ctx.saved_tensors

                    all_inds = torch.cat((inds, auxk_inds), dim=-1)
                    all_grad_vals = torch.cat((grad_vals, grad_auxk_vals), dim=-1)
                else:
                    x, weight, inds = ctx.saved_tensors

                    all_inds = inds
                    all_grad_vals = grad_vals

                grad_sum = torch.zeros(self.n_dirs_local, dtype=torch.float32, device=grad_vals.device)
                grad_sum.scatter_add_(
                    -1, all_inds.flatten(), all_grad_vals.flatten().to(torch.float32)
                )

                return (
                    None,
                    # pre_bias grad optimization - can reduce before mat-vec multiply
                    -(grad_sum @ weight),
                    triton_sparse_transpose_dense_matmul(all_inds, all_grad_vals, x, N=self.n_dirs_local),
                    grad_sum,
                )

        pre_bias = self.comms.sh_allreduce_backward(self.pre_bias)

        # encoder
        inds, vals, auxk_inds, auxk_vals = EncWrapper.apply(
            x, pre_bias, self.encoder.weight, self.latent_bias
        )

        vals = torch.relu(vals)
        if auxk_vals is not None:
            auxk_vals = torch.relu(auxk_vals)

        recons = self.decode_sparse(inds, vals)

        return recons, {
            "auxk_inds": auxk_inds,
            "auxk_vals": auxk_vals,
        }

    def decode_sparse(self, inds, vals):
        recons = TritonDecoderAutograd.apply(inds, vals, self.decoder.weight)
        recons = self.comms.sh_allreduce_forward(recons)

        return recons + self.pre_bias


def unit_norm_decoder_(autoencoder: FastAutoencoder) -> None:
    """
    Unit normalize the decoder weights of an autoencoder.
    """
    autoencoder.decoder.weight.data /= autoencoder.decoder.weight.data.norm(dim=0)


def unit_norm_decoder_grad_adjustment_(autoencoder) -> None:
    """project out gradient information parallel to the dictionary vectors - assumes that the decoder is already unit normed"""

    assert autoencoder.decoder.weight.grad is not None

    triton_add_mul_(
        autoencoder.decoder.weight.grad,
        torch.einsum("bn,bn->n", autoencoder.decoder.weight.data, autoencoder.decoder.weight.grad),
        autoencoder.decoder.weight.data,
        c=-1,
    )


def maybe_transpose(x):
    return x.T if not x.is_contiguous() and x.T.is_contiguous() else x


def sharded_grad_norm(autoencoder, comms, exclude=None):
    if exclude is None:
        exclude = []
    total_sq_norm = torch.zeros((), device="cuda", dtype=torch.float32)
    exclude = set(exclude)

    total_num_params = 0
    for param in autoencoder.parameters():
        if param in exclude:
            continue
        if param.grad is not None:
            sq_norm = ((param.grad).float() ** 2).sum()
            if param is autoencoder.pre_bias:
                total_sq_norm += sq_norm  # pre_bias is the same across all shards
            else:
                total_sq_norm += comms.sh_sum(sq_norm)

            param_shards = comms.n_op_shards if param is autoencoder.pre_bias else 1
            total_num_params += param.numel() * param_shards

    return total_sq_norm.sqrt()


def print0(*a, **k):
    if RANK == 0:
        print(*a, **k)




class Logger:
    def __init__(self, **kws):
        self.vals = {}
        self.enabled = (RANK == 0) and not kws.pop("dummy", False)
        if self.enabled:
            if "save_dir" in kws and "dir" not in kws:
                kws["dir"] = kws.pop("save_dir")
            wandb.init(**kws)
    @property
    def kvs(self):
        return self.vals
    def logkv(self, k, v):
        if self.enabled:
            self.vals[k] = v.detach() if isinstance(v, torch.Tensor) else v
        return v

    def dumpkvs(self):
        if self.enabled and self.vals:
            wandb.log(self.vals)
            self.vals = {}

def training_loop_epochs_(
    ae,
    loss_fn,                  
    lr,
    comms,
    epochs,
    steps_per_epoch,
    cfg,
    eps,
    clip_grad,
    ema_multiplier,
    logger,
    checkpoint_every_steps=5000,
    mse_scale=1.0,
):
    if logger is None:
        logger = Logger(dummy=True)

    scaler = torch.cuda.amp.GradScaler()
    autocast_ctx_manager = torch.cuda.amp.autocast()
    opt = torch.optim.Adam(ae.parameters(), lr=lr, eps=eps, fused=True)
    ema = EmaModel(ae, ema_multiplier=ema_multiplier) if ema_multiplier is not None else None

    
    global_step = 0
    bs_local = cfg.bs // cfg.n_replicas
    shards = cfg.shards_glob
    # --- rolling windows for 100-step averages ---
    ROLL_WIN = 100
    # --- eval cadence (half-epoch default) ---
    HALF_EPOCH_STEPS = max(1, steps_per_epoch // 2)
    EVAL_EVERY_STEPS = int(getattr(cfg, "eval_every_steps", 0)) or HALF_EPOCH_STEPS
    if not getattr(cfg, "do_eval", True):
        EVAL_EVERY_STEPS = 0  # completely disable eval in the middle of an epoch
    print0(f"[cfg] steps_per_epoch={steps_per_epoch} | eval_every_steps={EVAL_EVERY_STEPS}", flush=True)
    loss_win, loss_sum = deque(maxlen=ROLL_WIN), 0.0
    recons_win, recons_sum = deque(maxlen=ROLL_WIN), 0.0
    for epoch in range(epochs):
        epoch_agg = EpochAgg()
        epoch_wall_start = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_iter = npy_shards_batch_iter(
            cfg._train_npy_files,
            bs=bs_local,
            device=torch.device("cuda"),
            dtype=torch.float16,
        )
    #--- Early eval at step 0 (before training steps) ---
        if getattr(cfg, "do_eval", True):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            nrep = int(getattr(cfg, "n_replicas", 1))
            bs_eval = max(1024, int(cfg.bs) // max(1, nrep))
            print0(f"[eval] early eval @ epoch {epoch+1}, step 0", flush=True)
            run_eval_block(ae, cfg, global_step=0, epoch=epoch, device=device, bs_eval=bs_eval, mse_scale=mse_scale)
        for step in range(steps_per_epoch):
            with SectionTimer(sync_gpu=False) as _t_io:
                flat_acts_train_batch = next(train_iter)
            io_ms = _t_io.dt
            if RUN_STATE.first_batch_ready_ms is None:
                RUN_STATE.mark_first_batch_ready()

            # --- Forward + Loss timing (GPU) ---
            with GPUTimer() as _t_fwd:
                with autocast_ctx_manager:
                    recons, info = ae(flat_acts_train_batch)
                    loss = loss_fn(ae, flat_acts_train_batch, recons, info, logger)

                    loss_val = float(loss.item())

                    if len(loss_win) == ROLL_WIN:
                        loss_sum -= loss_win[0]
                    loss_win.append(loss_val)
                    loss_sum += loss_val
                    loss_avg100 = loss_sum / len(loss_win)

                    recons_val = logger.kvs.get("train_recons", None)
                    recons_avg100 = None
                    if recons_val is not None:
                        recons_val = float(recons_val)
                        if len(recons_win) == ROLL_WIN:
                            recons_sum -= recons_win[0]
                        recons_win.append(recons_val)
                        recons_sum += recons_val
                        recons_avg100 = recons_sum / len(recons_win)

                    if (RANK == 0) and getattr(cfg, "wandb_project", None):  
                        log_dict = {
                            "train_loss": loss_val,
                            "train_loss_avg100": loss_avg100,
                            "epoch": epoch + 1, 
                            "step": global_step,
                        }
                        if recons_avg100 is not None:
                            log_dict["train_recons_avg100"] = recons_avg100

                        total_term = logger.kvs.get("loss/total", None)
                        mse_term   = logger.kvs.get("loss/mse", None)
                        aux_term   = logger.kvs.get("loss/aux", None)
                        if total_term is not None:
                            log_dict["loss/total"] = float(total_term)
                        if mse_term is not None:
                            log_dict["loss/mse"] = float(mse_term)
                        if aux_term is not None:
                            log_dict["loss/aux"] = float(aux_term)

                        wandb.log(log_dict, step=global_step)


            fwd_ms = _t_fwd.elapsed_ms()

            print(f" step={step} loss={float(loss):.6f}", flush=True)
            print0(f"epoch={epoch} step={step} loss={loss.item():.6f}")
            logger.logkv("loss_scale", scaler.get_scale())
            logger.logkv("epoch", epoch + 1)  
            logger.logkv("step", global_step)

            loss = scaler.scale(loss)                       
            with GPUTimer() as _t_bwd:
                loss.backward()
            bwd_ms = _t_bwd.elapsed_ms()
            recons_val = logger.kvs.get("train_recons", None)
            recons_avg100 = None
            if recons_val is not None:
                recons_val = float(recons_val)
                if len(recons_win) == ROLL_WIN:
                    recons_sum -= recons_win[0]
                recons_win.append(recons_val)
                recons_sum += recons_val
                recons_avg100 = recons_sum / len(recons_win)
            # --- countdown to next eval (for visibility) ---
                        # --- countdown to next eval (for visibility) ---
            if EVAL_EVERY_STEPS > 0:
                steps_since_eval = (step + 1) % EVAL_EVERY_STEPS
                steps_to_next_eval = (EVAL_EVERY_STEPS - steps_since_eval) % EVAL_EVERY_STEPS
                logger.logkv("eval/steps_to_next", steps_to_next_eval)
                if getattr(cfg, "wandb_project", None) and RANK == 0:
                    wandb.log({"eval/steps_to_next": steps_to_next_eval, "step": global_step, "epoch": epoch+1}, step=global_step)
                # --- block-average (every 450 steps) for eval/steps_to_next ---
                BLOCK = int(getattr(cfg, "eval_every_steps", 450))  # half-epoch default
                if "blk_sum" not in RUN_STATE.__dict__:
                    RUN_STATE.blk_sum = 0.0
                    RUN_STATE.blk_cnt = 0
                    RUN_STATE.blk_idx = -1

                curr_blk_idx = global_step // BLOCK
                if curr_blk_idx != RUN_STATE.blk_idx:
                    RUN_STATE.blk_sum = 0.0
                    RUN_STATE.blk_cnt = 0
                    RUN_STATE.blk_idx = curr_blk_idx

                RUN_STATE.blk_sum += float(steps_to_next_eval)
                RUN_STATE.blk_cnt += 1

                if ((global_step + 1) % BLOCK) == 0:
                    avg450 = RUN_STATE.blk_sum / max(1, RUN_STATE.blk_cnt)
                    if (RANK == 0) and getattr(cfg, "wandb_project", None):
                        wandb.log({
                            "eval/steps_to_next_avg450": avg450,
                            "epoch": epoch + 1,
                            "step": global_step
                        }, step=global_step)

            # --- mid-epoch eval trigger: every EVAL_EVERY_STEPS ---
            if EVAL_EVERY_STEPS > 0 and (step + 1) % EVAL_EVERY_STEPS == 0:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                nrep = int(getattr(cfg, "n_replicas", 1))
                bs_eval = max(1024, int(cfg.bs) // max(1, nrep))
                print0(f"[eval] mid-epoch eval @ epoch {epoch+1}, step {step+1}/{steps_per_epoch}", flush=True)
                run_eval_block(ae, cfg, global_step, epoch, device, bs_eval, mse_scale)





            
            log_dict = {
                "train_loss": loss_val,
                "train_loss_avg100": loss_avg100,
                "epoch": epoch + 1,
                "step": global_step,
            }
            if recons_avg100 is not None:
                log_dict["train_recons_avg100"] = recons_avg100

            if getattr(cfg, "wandb_project", None):
                wandb.log(log_dict, step=global_step)
            # --- Comm/Normalization timing ---
            with SectionTimer(sync_gpu=True) as _t_comm:
                # normalization hooks
                unit_norm_decoder_(ae)
                unit_norm_decoder_grad_adjustment_(ae)
                # mark first normalization milestone (once)
                if RUN_STATE.first_normalization_ms is None:
                    RUN_STATE.mark_first_normalization()
                # distributed comms / scaler sync
                comms.dp_allreduce_(ae)
                comms.sh_allreduce_scale(scaler)
            comm_ms = _t_comm.dt  # milliseconds

            # --- Optimizer step timing ---
            with SectionTimer(sync_gpu=True) as _t_opt:
                scaler.unscale_(opt)
                if clip_grad is not None:
                    grad_norm = sharded_grad_norm(ae, comms)
                    logger.logkv("grad_norm", grad_norm)
                    grads = [x.grad for x in ae.parameters() if x.grad is not None]
                    torch._foreach_mul_(grads, clip_grad / torch.clamp(grad_norm, min=clip_grad))
                if ema is not None:
                    ema.step()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            opt_ms = _t_opt.dt  # milliseconds
            # --- Step totals, memory, throughput, milestone ---
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # if you also time checkpoint writing separately as ckpt_ms, add it here
            step_total_ms = io_ms + fwd_ms + bwd_ms + comm_ms + opt_ms

            max_mem_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
            # --- Epoch aggregation (per step) ---
            



            # derive batch sizes
            try:
                local_bs = flat_acts_train_batch.shape[0]
            except Exception:
                local_bs = cfg.bs  # fallback if shape unavailable

            if torch.distributed.is_available() and torch.distributed.is_initialized():
                world_size = torch.distributed.get_world_size()
            else:
                world_size = 1
            if RUN_STATE.first_step_done_ms is None:
                RUN_STATE.mark_first_step_done()
            global_bs = local_bs * world_size
            samples_per_sec_step = global_bs / max(1e-6, (step_total_ms / 1000.0))
            epoch_agg.steps += 1
            epoch_agg.samples += int(global_bs)
            epoch_agg.sum_io_ms += io_ms
            epoch_agg.sum_forward_ms += fwd_ms
            epoch_agg.sum_loss_ms += 0.0         # keep 0.0 unless you timed pure loss separately
            epoch_agg.sum_backward_ms += bwd_ms
            epoch_agg.sum_comm_ms += comm_ms
            epoch_agg.sum_opt_ms += opt_ms
            # if you measured checkpoint timing separately as ckpt_ms, add it here:
            # epoch_agg.sum_ckpt_ms += ckpt_ms
            epoch_agg.sum_step_total_ms += step_total_ms
            epoch_agg.max_mem_mb = max(epoch_agg.max_mem_mb, max_mem_mb)
            global_step += 1
            # --- dead-latents logging (every N steps) ---
            DEAD_EVERY = int(getattr(cfg, "dead_log_every_steps", 100))
            if DEAD_EVERY == 0 or (global_step % DEAD_EVERY == 0):
                log_dead_latents(ae, cfg, step=global_step, epoch=epoch, logger=logger, tag_prefix="stats")

            EVAL_EVERY_STEPS = int(getattr(cfg, "eval_every_steps", 0))
            if not getattr(cfg, "do_eval", True):
                EVAL_EVERY_STEPS = 0

            if EVAL_EVERY_STEPS > 0 and (global_step % EVAL_EVERY_STEPS == 0):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                nrep = int(getattr(cfg, "n_replicas", 1))
                bs_eval = max(1024, int(cfg.bs) // max(1, nrep))
                print0(f"[eval] starting mid-epoch eval at step {global_step} (epoch {epoch+1})", flush=True)
                run_eval_block(ae, cfg, global_step, epoch, device, bs_eval, mse_scale)

    # === EVAL at epoch end ===
        if getattr(cfg, "do_eval", True):
            ee = int(getattr(cfg, "eval_every_epochs", 1))
            do_eval_now = ((epoch + 1) % max(1, ee) == 0)
            if do_eval_now:
                print0(f"[eval] starting epoch-end eval: epoch {epoch+1}", flush=True)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                nrep = int(getattr(cfg, "n_replicas", 1))
                bs_eval = max(1024, int(cfg.bs) // max(1, nrep))
                run_eval_block(ae, cfg, global_step, epoch, device, bs_eval, mse_scale)

    
                # === Epoch summary ===
        epoch_wall_ms = (perf_counter() - epoch_wall_start) * 1000.0
        avg = lambda s: (s / max(1, epoch_agg.steps))
        total = max(1e-6, epoch_agg.sum_step_total_ms)
        pct = lambda s: (100.0 * s / total)
        samples_per_sec_epoch = (epoch_agg.samples / (epoch_wall_ms / 1000.0)) if epoch_wall_ms > 0 else 0.0
        # --- dead-latents summary at epoch end ---
        log_dead_latents(ae, cfg, step=global_step, epoch=epoch, logger=logger, tag_prefix="stats_epoch")

        epoch_report = {
            "epoch": epoch + 1,
            "epoch_time_ms": epoch_wall_ms,
            "epoch_steps": epoch_agg.steps,
            "epoch_samples": epoch_agg.samples,
            "samples_per_sec_epoch": samples_per_sec_epoch,

            "avg/io_ms": avg(epoch_agg.sum_io_ms),
            "avg/forward_ms": avg(epoch_agg.sum_forward_ms),
            "avg/loss_ms": avg(epoch_agg.sum_loss_ms),        #
            "avg/backward_ms": avg(epoch_agg.sum_backward_ms),
            "avg/comm_ms": avg(epoch_agg.sum_comm_ms),
            "avg/opt_ms": avg(epoch_agg.sum_opt_ms),
            "avg/ckpt_ms": avg(epoch_agg.sum_ckpt_ms),
            "avg/step_total_ms": avg(epoch_agg.sum_step_total_ms),

            "pct/io": pct(epoch_agg.sum_io_ms),
            "pct/forward": pct(epoch_agg.sum_forward_ms),
            "pct/loss": pct(epoch_agg.sum_loss_ms),
            "pct/backward": pct(epoch_agg.sum_backward_ms),
            "pct/comm": pct(epoch_agg.sum_comm_ms),
            "pct/opt": pct(epoch_agg.sum_opt_ms),
            "pct/ckpt": pct(epoch_agg.sum_ckpt_ms),

            "memory/max_mb_epoch": epoch_agg.max_mem_mb,
        }

        # Console summary (concise)
        print0(
            f"[Epoch {epoch+1}] "
            f"time={epoch_wall_ms/1000.0:.1f}s  "
            f"steps={epoch_agg.steps}  samples={epoch_agg.samples}  "
            f"avg_step={epoch_report['avg/step_total_ms']:.1f}ms  "
            f"throughput={samples_per_sec_epoch:.1f} samp/s  "
            f"max_mem={epoch_agg.max_mem_mb:.0f}MB"
        )

        # W&B logging (optional)
        if RANK == 0 and cfg.wandb_project:
            wandb.log({**{f"epoch/{k}": v for k, v in epoch_report.items()}, "epoch": epoch + 1})

            logger.dumpkvs()

        if RANK == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(
                {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "state_dict": ae.state_dict(),
                    "cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__.keys()},
                },
                f"checkpoints/sae_epoch_{epoch+1:03d}.pt",
            )
        ckpt_payload = {
            "epoch": epoch + 1,
            "state_dict": ae.state_dict(),
            "cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__.keys()},
        }

        ckpt_path = os.path.join(cfg.save_dir, "checkpoints", f"sae_epoch_{epoch+1:03d}.pt")
        torch.save(ckpt_payload, ckpt_path)
        latest_path = os.path.join(cfg.save_dir, "checkpoints", "latest.pt")
        try:
            if os.path.islink(latest_path) or os.path.exists(latest_path):
                os.remove(latest_path)
            os.symlink(os.path.basename(ckpt_path), latest_path)
        except Exception:
            shutil.copy2(ckpt_path, latest_path)

    RUN_STATE.finalize_total_train()
    if RANK == 0 and perf_flag(cfg, "perf_run_summary", True):
        print(
            "[RUN SUMMARY] "
            f"startup→first_batch={RUN_STATE.first_batch_ready_ms or 0:.0f} ms, "
            f"startup→first_step={RUN_STATE.first_step_done_ms or 0:.0f} ms, "
            f"first_normalization={RUN_STATE.first_normalization_ms or 0:.0f} ms, "
            f"total_train={RUN_STATE.total_train_ms:.0f} ms"
        )
        if cfg.wandb_project:
            wandb.log({
                "run/startup_to_first_batch_ms": RUN_STATE.first_batch_ready_ms or 0.0,
                "run/startup_to_first_step_ms": RUN_STATE.first_step_done_ms or 0.0,
                "run/first_normalization_ms": RUN_STATE.first_normalization_ms or 0.0,
                "run/total_train_ms": RUN_STATE.total_train_ms,
            })
        




def init_from_data_(ae, stats_acts_sample, comms):
    from geom_median.torch import compute_geometric_median

    ae.pre_bias.data = (
        compute_geometric_median(stats_acts_sample[:32768].float().cpu()).median.cuda().float()
    )
    comms.all_broadcast(ae.pre_bias.data)

    # encoder initialization (note: in our ablations we couldn't find clear evidence that this is beneficial, this is just to ensure exact match with internal codebase)
    d_model = ae.d_model
    with torch.no_grad():
        x = torch.randn(256, d_model).cuda().to(stats_acts_sample.dtype)
        x /= x.norm(dim=-1, keepdim=True)
        x += ae.pre_bias.data
        comms.all_broadcast(x)
        recons, _ = ae(x)
        recons_norm = (recons - ae.pre_bias.data).norm(dim=-1).mean()

        ae.encoder.weight.data /= recons_norm.item()
        print0("x norm", x.norm(dim=-1).mean().item())
        print0("out norm", (ae(x)[0] - ae.pre_bias.data).norm(dim=-1).mean().item())


from contextlib import contextmanager


@contextmanager
def temporary_weight_swap(model: torch.nn.Module, new_weights: list[torch.Tensor]):
    for _p, new_p in zip(model.parameters(), new_weights, strict=True):
        assert _p.shape == new_p.shape
        _p.data, new_p.data = new_p.data, _p.data

    yield

    for _p, new_p in zip(model.parameters(), new_weights, strict=True):
        assert _p.shape == new_p.shape
        _p.data, new_p.data = new_p.data, _p.data


class EmaModel:
    def __init__(self, model, ema_multiplier):
        self.model = model
        self.ema_multiplier = ema_multiplier
        self.ema_weights = [torch.zeros_like(x, requires_grad=False) for x in model.parameters()]
        self.ema_steps = 0

    def step(self):
        torch._foreach_lerp_(
            self.ema_weights,
            list(self.model.parameters()),
            1 - self.ema_multiplier,
        )
        self.ema_steps += 1

    # context manager for setting the autoencoder weights to the EMA weights
    @contextmanager
    def use_ema_weights(self):
        assert self.ema_steps > 0

        # apply bias correction
        bias_correction = 1 - self.ema_multiplier**self.ema_steps
        ema_weights_bias_corrected = torch._foreach_div(self.ema_weights, bias_correction)

        with torch.no_grad():
            with temporary_weight_swap(self.model, ema_weights_bias_corrected):
                yield



def npy_take_sample(path: str, n: int, dtype=torch.float16, l2_normalize: bool = False):
    arr = open_memmap_shard(path, d_model=4096, dtype=np.float16, mode="r")
    n = min(n, arr.shape[0])
    x_np = np.array(arr[:n])             
    x = torch.from_numpy(x_np).to(dtype).cuda()
    if l2_normalize:
        x = x / (x.norm(p=2, dim=-1, keepdim=True) + 1e-12)
    return x

@dataclass
class Config:
    n_op_shards: int = 1
    n_replicas: int = 1          
    n_dirs: int = 16384
    bs: int = 16384
    d_model: int = 4096
    use_aux: bool = True
    k: int = 128
    auxk: int = 128
    lr: float = 3e-4
    eps: float = 6.25e-10
    clip_grad: float | None = None
    auxk_coef: float = 1 / 32
    dead_toks_threshold: int = 1_000_000
    ema_multiplier: float | None = None
    epochs: int = 8
 # --- Eval / Test ---
    eval_every_epochs: int = 1
    eval_every_steps: int = 200
    do_eval: bool = True
    test_files_map: dict = None               

    dead_log_every_steps: int = 80
    dead_hist_every_steps: int = 1000

    # --- Group & paths ---
    group: int = 10
    base_group_root: str = "/mnt/new_groups/azencot_group/LTX-video"
    base_ckpt_root: str = "/home/gilio/sparse_autoencoder/group"

    shards_glob: str = ""             
    test_allt_path: str = ""          
    test_tlast_path: str = ""
    test_tfirst_path: str = ""
    tokens_glob: str = ""             

    # --- W&B / saving ---
    wandb_project: str | None = "ltx-sae"
    wandb_name: str | None = None
    save_root: str | None = None      
    save_dir: str | None = None

# ---------- NPY shards: listing, d_model inference, batch iterator ----------

def npy_list_from_glob(glob_pat: str) -> list[str]:
    files = sorted(glob.glob(glob_pat))
    if not files:
        raise FileNotFoundError(f"No NPY shards match pattern: {glob_pat}")
    return files
def open_memmap_shard(path: str, d_model: int = 4096, dtype=np.float16, mode: str = "r"):
    """
    Open a .npy shard as a memmap by skipping the NPY header.

    Assumes the array is stored as [N, d_model] with the given dtype.
    """

    bytes_per_el = np.dtype(dtype).itemsize
    row_bytes = bytes_per_el * d_model  # 2 * 4096 = 8192 for float16 & d_model=4096
    size_bytes = os.path.getsize(path)

    header_bytes = size_bytes % row_bytes

    if header_bytes == 0:
        n_rows = size_bytes // row_bytes
        offset = 0
    else:
        data_bytes = size_bytes - header_bytes
        if data_bytes < 0 or data_bytes % row_bytes != 0:
            raise ValueError(
                f"File size of {path} ({size_bytes} bytes) is not compatible with "
                f"d_model={d_model}, dtype={dtype}. "
                f"Computed header_bytes={header_bytes}, data_bytes={data_bytes}, "
                f"row_bytes={row_bytes}."
            )
        n_rows = data_bytes // row_bytes
        offset = header_bytes

    arr = np.memmap(path, dtype=dtype, mode=mode, offset=offset, shape=(n_rows, d_model))
    return arr


def infer_d_model_from_npy(shard_path: str) -> int:
    arr = open_memmap_shard(shard_path, d_model=4096, dtype=np.float16, mode="r")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array in {shard_path}, got shape {arr.shape}")
    return int(arr.shape[1])

def compute_steps_per_epoch_npy(shard_paths: list[str], bs: int) -> int:
    steps = 0
    for p in shard_paths:
        arr = open_memmap_shard(p, d_model=4096, dtype=np.float16, mode="r")
        n = arr.shape[0]        
        steps += n // bs  
    return steps

def npy_shards_batch_iter(shard_paths: list[str], bs: int, device: torch.device, dtype=torch.float16):
    for p in shard_paths:
        arr = open_memmap_shard(p, d_model=4096, dtype=np.float16, mode="r")  # [N, D]
        N, D = arr.shape
        full_steps = N // bs
        if full_steps == 0:
            continue
        for i in range(full_steps):
            start = i * bs
            end   = start + bs
            batch = torch.from_numpy(np.array(arr[start:end]))  
            if dtype is not None and batch.dtype != dtype:
                batch = batch.to(dtype)
            yield batch.to(device, non_blocking=True)
def npy_batch_iter_single(path: str, bs: int, device: torch.device, dtype=torch.float16):
    arr = open_memmap_shard(path, d_model=4096, dtype=np.float16, mode="r")  # [N, D]
    N, D = arr.shape
    full_steps = N // bs
    for i in range(full_steps):
        s = i * bs
        e = s + bs
        x_np = np.array(arr[s:e])  
        x = torch.from_numpy(x_np)
        if dtype is not None and x.dtype != dtype:
            x = x.to(dtype)
        yield x.to(device, non_blocking=True)

@torch.no_grad()
def eval_loss_on_npy(model: torch.nn.Module, shard_path: str, bs: int, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    mse = torch.nn.MSELoss(reduction="mean")

    for x in npy_batch_iter_single(shard_path, bs, device, dtype=torch.float16):
        out = model(x)
        if isinstance(out, dict) and "loss" in out:
            loss = out["loss"]
        elif isinstance(out, tuple) and len(out) >= 1:
            y = out[0]
            loss = mse(y, x)
        elif torch.is_tensor(out):
            y = out
            loss = mse(y, x)
        else:
            raise RuntimeError("Unsupported model forward return type for eval.")
        b = x.shape[0]
        total += float(loss) * b
        n += b

    model.train()
    return total / max(1, n)


def main():
     # --- config & comms ---
    print("Starting main...", flush=True)
    cfg = Config()
    group_folder_name = f"group_{cfg.group:02d}_shard"
    group_dir = os.path.join(cfg.base_group_root, group_folder_name, "shard")

    if not cfg.shards_glob:
        cfg.shards_glob = os.path.join(group_dir, "train_*.data.fp16.npy")
        
    if not cfg.tokens_glob:
        cfg.tokens_glob = group_dir
    
    print(f"[Info] Looking for shards in: {cfg.shards_glob}")
    # --------------------------------------
    # --------------------------------------

    cfg.test_files_map = {}
    test_dir = os.path.join(cfg.base_group_root, group_folder_name, "shard_test")
    
    if not os.path.exists(test_dir):
        print0(f"[Warn] shard_test dir not found at {test_dir}, looking in standard shard dir...")
        test_dir = group_dir
    else:
        print0(f"[Info] Found dedicated test dir: {test_dir}")

    test_pattern = os.path.join(test_dir, "test_t*.data.fp16.npy")
    found_tests = sorted(glob.glob(test_pattern))
    
    for fpath in found_tests:
        fname = os.path.basename(fpath)
        parts = fname.split(".")
        if parts[0].startswith("test_"):
            tag_name = parts[0].replace("test_", "") 
            cfg.test_files_map[tag_name] = fpath
    allt_path = os.path.join(test_dir, "test_allT.data.fp16.npy")
    if os.path.exists(allt_path):
        cfg.test_allt_path = allt_path
        
    print0(f"[eval] Auto-discovered test files: {list(cfg.test_files_map.keys())}")
    # -------------------------------------------------------
    # -------------------------------------------------------


    if not getattr(cfg, "save_root", None):
        cfg.save_root = os.path.join(cfg.base_ckpt_root, f"group{cfg.group:02d}")

    if getattr(cfg, "wandb_name", None) in (None, ""):
        d_model = getattr(cfg, "d_model", "d")
        k = getattr(cfg, "k", "k")
        group_name_short = f"group{cfg.group:02d}"
        cfg.wandb_name = f"sae_d{d_model}_k{k}_new_{group_name_short}"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pname = (cfg.wandb_project or "run")
    safe = lambda s: re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s))
    run_dir_name = f"{safe(pname)}__{safe(cfg.wandb_name)}__{ts}"

    if getattr(cfg, "save_dir", None) in (None, ""):
        cfg.save_dir = os.path.join(cfg.save_root, run_dir_name)

    ckpt_dir  = os.path.join(cfg.save_dir, "checkpoints")
    plots_dir = os.path.join(cfg.save_dir, "plots")
    logs_dir  = os.path.join(cfg.save_dir, "logs")
    os.makedirs(ckpt_dir,  exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir,  exist_ok=True)
    with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
        json.dump({k: getattr(cfg, k) for k in cfg.__dataclass_fields__.keys()}, f, indent=2)
    comms = make_torch_comms(n_op_shards=cfg.n_op_shards, n_replicas=cfg.n_replicas)
    RUN_STATE.mark_run_start()

    # === Stage 2: use physical NPY shards (sequential, memmap) ===
    train_npy_files = npy_list_from_glob(cfg.shards_glob)
    print0(f"[data] found {len(train_npy_files)} train shards.")

    bs_local = cfg.bs // cfg.n_replicas

    cfg.d_model = infer_d_model_from_npy(train_npy_files[0])

    cfg.steps_per_epoch = compute_steps_per_epoch_npy(train_npy_files, bs_local)
    print0(f"[auto] steps_per_epoch = {cfg.steps_per_epoch} (bs_local={bs_local})")

    cfg._train_npy_files = train_npy_files

    stats_acts_sample = npy_take_sample(
        train_npy_files[0],
        n=32768,
        dtype=torch.float16,
        l2_normalize=False,
    )

    n_dirs_local = cfg.n_dirs // cfg.n_op_shards
    
    
    ae = FastAutoencoder(
        n_dirs_local=n_dirs_local,
        d_model=cfg.d_model,
        k=cfg.k,
        auxk=cfg.auxk,
        dead_steps_threshold=cfg.dead_toks_threshold // cfg.bs,
        comms=comms,
    )
    ae.cuda()
    init_from_data_(ae, stats_acts_sample, comms)
    # IMPORTANT: make sure all DP ranks have the same params
    comms.init_broadcast_(ae)

    mse_scale = (
        1 / ((stats_acts_sample.float().mean(dim=0) - stats_acts_sample.float()) ** 2).mean()
    )
    comms.all_broadcast(mse_scale)
    mse_scale = mse_scale.item()

    logger = Logger(
        save_dir=cfg.save_dir,
        project=cfg.wandb_project,
        name=cfg.wandb_name,
        dummy=cfg.wandb_project is None,
    )
    loss_fn = make_loss_fn(cfg, mse_scale)
    training_loop_epochs_(
    ae,
    loss_fn,
    lr=cfg.lr,
    comms=comms,
    epochs=cfg.epochs,
    steps_per_epoch=cfg.steps_per_epoch,
    cfg=cfg,
    eps=cfg.eps,
    clip_grad=cfg.clip_grad,
    ema_multiplier=cfg.ema_multiplier,
    logger=logger,
    checkpoint_every_steps=5000,
    mse_scale=mse_scale,
    )

if __name__ == "__main__":
    main()