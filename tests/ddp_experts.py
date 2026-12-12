"""Two-GPU numerical check for sharded expert training.

From the repository root, run with torchrun on two ranks, including
PYTHONPATH=. when running this file under tests/. No dataset needed.
"""
import argparse
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

import train


def optimizer(model):
    args = argparse.Namespace(
        mup_base_dim=256, model_dim=256, muon_lr=.004, adamw_lr=.002,
        router_lr=None, muon_momentum=.95, weight_decay=.01, normuon=False,
        normuon_beta2=.95, shard_muon=True, polar_express=False, adamw_beta2=None,
    )
    return train.build_optimizer(model, args, tokens_per_step=98304)[0]


def check(fp8):
    train.FP8_MLP = fp8
    dtype = torch.float32 if fp8 else torch.bfloat16
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    config = train.ModelConfig(num_hidden_layers=4, hidden_size=256, num_attention_heads=2,
                               num_key_value_heads=1, num_experts=128, moe_intermediate_size=256)
    # Four pairs of banks exceed the gradient prefetch budget with either
    # dtype, so both the rolling exchanges and the final drain run.
    # Different initial weights verify that the FP32 masters are still
    # synchronized by DDP before taking BF16 copies.
    torch.manual_seed(417 + rank)
    raw = train._place_new_model(train.ByteLM(config), torch.device("cuda"))
    train.apply_mup_init(raw, base_dim=256, emb_std=.02, hidden_std=.02)
    ddp = train._wrap_ddp(raw, shard_muon=True, normuon=False, momentum=.95)
    ref = train.ByteLM(config).cuda()
    ref.load_state_dict(raw.state_dict(), strict=True)
    opt = optimizer(ddp)
    control = optimizer(ref)
    pairs = [(p, q) for p, q in zip(raw.parameters(), ref.parameters()) if p.ndim == 3]
    assert len(pairs) == len(opt._expert_views) == 8
    torch.manual_seed(832)
    for i in range(3):
        if i == 1:
            # Read the same on-disk state the trainer consumes on resume.
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "resume.pt"
                torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict()}, path)
                for p, _ in pairs:
                    p.zero_()
                    p._expert_view.detach().zero_()
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                raw.load_state_dict(checkpoint["model"], strict=True)
                restored = optimizer(ddp)
                restored.load_state_dict(checkpoint["optimizer"])
                opt = restored
                del checkpoint
        opt.zero_grad(set_to_none=True)
        control.zero_grad(set_to_none=True)
        for p, q in pairs:
            assert p._expert_view.grad is None
            assert torch.equal(p._expert_view, q.to(dtype))
            local = torch.randn_like(p, dtype=dtype) * .001
            peer = torch.randn_like(local) * .001
            local[:8].zero_()
            peer[-8:].zero_()
            if i == 1:
                local.zero_()
            p._expert_view.grad = peer if rank else local
            q.grad = (local.float() + peer.float()) * .5
        for current in (opt, control):
            current.param_groups[0]["lr"] = .004 / (1 + i)
            # Even NS counts leave the result in the staging buffer.
            current.param_groups[0]["ns_steps"] = 4 if i == 2 else 5
            current.step()
        for p, q in pairs:
            assert torch.equal(p, q)
            assert torch.equal(p._expert_view, q.to(dtype))
            assert opt.state[p].keys() == control.state[q].keys()
            if "v" in control.state[q]:
                assert torch.equal(opt.state[p]["v"], control.state[q]["v"])
            other = p.detach().clone()
            dist.broadcast(other, src=0)
            assert torch.equal(p, other)
        print(f"Rank {rank} {dtype} update {i + 1}/3 matched weights, views and velocity exactly", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        check(False)
        check(True)
    finally:
        dist.destroy_process_group()
