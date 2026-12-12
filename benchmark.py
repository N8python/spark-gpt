"""Short fixed-weight CUDA comparison against a reference copy of train.py.

Uses one packed byte-cache window per rank and a nonzero readout so all layers
see gradients. Includes the real optimizer and collectives at zero learning
rate by default. No scheduler, validation, logging service, or checkpoints.
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import train


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="baseline train.py")
    p.add_argument("--data", type=Path, default=Path("lang_data/fineweb_1b.bytes"))
    p.add_argument("--tokens", type=int, default=49152, help="positions per rank")
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--experts", type=int, default=0)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--intermediate", type=int, help="expert width, defaults to 1536 / K")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--no-optimizer", action="store_true", help="time only forward and backward")
    p.add_argument("--forward-reference", action="store_true",
                   help="compare only the reference NLL if its optimizer or gradients do not fit")
    p.add_argument("--gpu-snapshots", action="store_true",
                   help="keep reference gradients on the GPU to avoid CPU copies")
    p.add_argument("--fp8", action="store_true", help="also compare the opt-in FP8 MLP to BF16")
    args = p.parse_args()
    if min(args.tokens, args.layers, args.top_k, args.repeats) < 1:
        p.error("tokens, layers, top-k and repeats must be positive")
    if args.experts and args.experts < args.top_k:
        p.error("top-k cannot exceed the number of experts")
    if args.intermediate is None:
        if args.experts and 1536 % args.top_k:
            p.error("set --intermediate explicitly for this top-k")
        args.intermediate = 1536 // args.top_k
    if args.intermediate < 1:
        p.error("expert width must be positive")
    return args


def gradient_stats(reference, model):
    # Aggregate FP32 dot products per tensor and FP64 totals, keeping the
    # temporary error tensor to one parameter. Report the body separately
    # so the vocabulary readout cannot hide errors in the blocks.
    totals = torch.zeros(2, 4, dtype=torch.float64, device="cuda")
    for name, p in model.named_parameters():
        g = reference[name].cuda().flatten()
        h = p.grad.flatten()
        totals[int("lm_head" in name or "embed" in name)] += torch.stack(
            (g.dot(g), h.dot(h), g.dot(h), (g - h).square().sum()))
    out = {}
    for key, (gg, hh, gh, err) in zip(("body", "all"), (totals[0], totals.sum(0))):
        a, b, c, d = (x.item() for x in (gg, hh, gh, err))
        out[key] = dict(relative_l2=math.sqrt(d / a), cosine=c / math.sqrt(a * b))
    return out


def cuda_model(mod, cfg):
    # Packed expert parameters are uninitialized until the muP reset or
    # load_state_dict below. Skip copying gigabytes of empty CPU storage.
    model = mod.ByteLM(cfg)
    for bank in model.modules():
        if isinstance(bank, mod.Experts):
            for name in ("gate_up_proj", "down_proj"):
                param = getattr(bank, name)
                setattr(bank, name, torch.nn.Parameter(torch.empty_like(param, device="cuda")))
    return model.cuda()


def compare(args, rank, world):
    print(f"Rank {rank}/{world} loading fixed inputs from {args.data}", flush=True)
    spec = importlib.util.spec_from_file_location("reference_train", args.reference)
    if spec is None or spec.loader is None:
        raise ValueError("--reference must point to a Python source file")
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    docs = base.load_documents(args.data, target_tokens=10_000_000)[0]
    batches = base.build_whole_document_batches(docs.pair_bounds, args.tokens)
    if len(batches) < world:
        raise ValueError("Benchmark needs at least one packed window per rank")
    batch = batches[rank]
    max_len = int(np.diff(docs.pair_bounds).max())
    ids, tgt, pos, cu = (torch.from_numpy(v).cuda() for v in
                         base.materialize_packed_batch(docs, batch, args.tokens, max_len))
    torch._dynamo.mark_dynamic(cu, 0)
    count = torch.tensor(batch.real_tokens, device="cuda")
    if world > 1:
        dist.all_reduce(count)
    tokens = count.item()
    config = dict(num_hidden_layers=args.layers, num_experts=args.experts,
                  num_experts_per_tok=args.top_k, moe_intermediate_size=args.intermediate)

    def initialize(mod):
        # The same seed and reference initializer reproduce every weight.
        # Holding a full extra FP32 model throughout the timed step costs
        # another 18 GiB at 256 experts with width 768.
        torch.manual_seed(9824)
        model = cuda_model(mod, mod.ModelConfig(**config))
        base.apply_mup_init(model, base_dim=256, emb_std=.02, hidden_std=.02)
        with torch.no_grad():
            model.lm_head.weight.normal_(0, .02)
        return model

    reference = {}
    if args.forward_reference:
        print(f"Checking reference NLL without optimizer or gradients on rank {rank}", flush=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            initial = initialize(base)
            ref_nll = initial(ids, pos, cu, max_len, targets=tgt, output_router_logits=False)
            del initial
        if world > 1:
            dist.all_reduce(ref_nll)
        print(f"Reference NLL {ref_nll.item() / tokens:.7f}", flush=True)
        torch.cuda.empty_cache()

    def trial(label, mod, fp8):
        mod.FP8_MLP = fp8
        print(f"Setting up {label} on rank {rank}", flush=True)
        raw = initialize(mod)
        cfg = raw.config
        mod.enable_triton_gemm_autotune()
        model = raw
        if world == 2 and not args.no_optimizer and hasattr(mod, "_wrap_ddp"):
            model = mod._wrap_ddp(raw, shard_muon=True, normuon=False, momentum=.95)
        elif world > 1:
            model = torch.nn.parallel.DistributedDataParallel(
                raw, device_ids=[torch.cuda.current_device()], broadcast_buffers=False,
                gradient_as_bucket_view=True)
        model = torch.compile(model, dynamic=False)
        if not args.no_optimizer:
            opt, _ = mod.build_optimizer(model, argparse.Namespace(
                mup_base_dim=256, model_dim=cfg.hidden_size, muon_lr=0., adamw_lr=0.,
                router_lr=0., muon_momentum=.95, weight_decay=.01, normuon=False,
                normuon_beta2=.95, shard_muon=True, polar_express=False, adamw_beta2=None),
                tokens_per_step=args.tokens * world)

        def run(mark=None):
            (raw if args.no_optimizer else opt).zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                result = model(ids, pos, cu, max_len, targets=tgt,
                               output_router_logits=bool(args.experts))
            nll = result[0] if args.experts else result
            loss = nll * (world / tokens)
            if args.experts:
                aux, _ = mod.global_load_balancing_loss(
                    result[1], result[2], tgt != mod.LOSS_IGNORE_INDEX,
                    num_experts=args.experts, top_k=args.top_k)
                loss = loss + cfg.router_aux_loss_coef * aux
            loss.backward()
            if mark is not None:
                mark.record()
            if not args.no_optimizer:
                opt.step()
            if fp8:
                mod.fp8_update_scales(raw)
            return nll.detach()

        print(f"{label} compiling and warming up on rank {rank}", flush=True)
        for i in range(3):
            nll = run()
            print(f"{label} warmup {i + 1}/3  local NLL {nll.item() / batch.real_tokens:.7f}",
                  flush=True)
        if fp8:
            seeded = torch.stack([m.fp8_seeded for m in raw.modules()
                                  if isinstance(m, (mod.MLP, mod.Experts))])
            if not seeded.all().item():
                raise RuntimeError("FP8 unsupported or scales unseeded for this comparison")
        print(f"{label} timing {args.repeats} fixed-weight iterations", flush=True)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * args.repeats + 1)]
        for i in range(args.repeats):
            events[2 * i].record()
            nll = run(events[2 * i + 1])
        events[-1].record()
        torch.cuda.synchronize()
        # Exclude the benchmark-only snapshots from the model's peak.
        observer = sum(t.nbytes for t in reference.values() if t.is_cuda)
        peak = (torch.cuda.max_memory_allocated() - observer) / 2**30
        times = torch.tensor([[a.elapsed_time(c), a.elapsed_time(b), b.elapsed_time(c)]
                              for a, b, c in zip(events[::2], events[1::2], events[2::2])],
                             device="cuda")
        if world > 1:
            dist.all_reduce(nll)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
        # No work below this point contributes to the timed interval.
        print(f"{label} checking fixed weights on rank {rank}", flush=True)
        if args.forward_reference:
            (raw if args.no_optimizer else opt).zero_grad(set_to_none=True)
        del run, model
        if not args.no_optimizer:
            del opt
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        weights = initialize(base).state_dict()
        for name, p in raw.named_parameters():
            if not torch.equal(p, weights[name]):
                raise RuntimeError(f"{label} changed the fixed weights of {name}")
        del weights
        for name, p in raw.named_parameters():
            if hasattr(p, "_expert_view"):
                # Reconstruct the gradient mean outside the timed region.
                # The ownership and nonzero updates are tested separately.
                view = p._expert_view
                if not args.forward_reference:
                    p.grad = view.grad.float().mul(.5)
                    dist.all_reduce(p.grad)
                if not torch.equal(p.to(view.dtype), view):
                    raise RuntimeError(f"{label} has a stale compute copy of {name}")
        if rank == 0:
            times = times.cpu().numpy()
            duration, body, update = np.median(times, axis=0).tolist()
            total = sum(p.numel() for p in raw.parameters())
            expert = sum(p.numel() for p in raw.parameters() if p.ndim == 3)
            active = total - expert + expert * args.top_k // max(1, args.experts)
            metrics = dict(variant=label, ranks=world, positions=args.tokens * world,
                           real_tokens=tokens, parameters=total, active_parameters=active,
                           **config, optimizer=not args.no_optimizer, nll=nll.item() / tokens,
                           step_ms=duration, forward_backward_ms=body, update_ms=update,
                           samples_ms=times[:, 0].tolist(), tokens_per_second=tokens * 1000 / duration,
                           peak_allocated_gib_rank0=peak,
                           expert_exchange=any(hasattr(p, "_expert_view") for p in raw.parameters()))
            if args.forward_reference:
                metrics["reference_nll"] = ref_nll.item() / tokens
            elif reference:
                metrics["gradients"] = gradient_stats(reference, raw)
            else:
                reference.update({k: p.grad.detach() if args.gpu_snapshots else p.grad.cpu()
                                  for k, p in raw.named_parameters()})
            print("RESULT", json.dumps(metrics, allow_nan=False), flush=True)

    variants = [("bf16", train, False)]
    if not args.forward_reference:
        variants.insert(0, ("reference", base, False))
    if args.fp8:
        variants.append(("fp8-mlp", train, True))
    for variant in variants:
        trial(*variant)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    args = arguments()
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        compare(args, dist.get_rank() if world > 1 else 0, world)
    finally:
        if world > 1:
            dist.destroy_process_group()
