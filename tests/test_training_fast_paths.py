"""Numerical checks for the GB10 training fast paths."""
import unittest

import torch
import torch.nn.functional as F

import train


@unittest.skipUnless(train.triton is not None and torch.cuda.is_available(), "CUDA + Triton")
class TrainingFastPathsTest(unittest.TestCase):
    def test_direct_expert_allocation_preserves_mup_and_buffers(self):
        cfg = train.ModelConfig(hidden_size=128, num_attention_heads=2,
                                num_key_value_heads=1, head_dim=64, num_experts=8,
                                moe_intermediate_size=96, num_hidden_layers=2,
                                mlp_only_layers=(0,))

        def initialized(direct):
            torch.manual_seed(722)
            model = train.ByteLM(cfg)
            model = train._place_new_model(model, torch.device("cuda")) if direct else model.cuda()
            train.apply_mup_init(model, base_dim=256, emb_std=.02, hidden_std=.02)
            return {**dict(model.named_parameters()), **dict(model.named_buffers())}

        old, new = initialized(False), initialized(True)
        self.assertEqual(old.keys(), new.keys())
        for name, expected in old.items():
            with self.subTest(name=name):
                torch.testing.assert_close(new[name], expected, atol=0, rtol=0)

    def test_symmetric_muon_products_are_bit_exact(self):
        # Include an odd number of tiles, a non-contiguous input, and the
        # 64-column tail allowed by _bmm_epilogue_supported.
        torch.manual_seed(58)
        for rows, cols in [(96, 512), (128, 192), (192, 512), (384, 576), (512, 1536), (1024, 1024)]:
            for tall in (True, False):
                with self.subTest(rows=rows, cols=cols, tall=tall):
                    shape = (2, cols, rows) if tall else (2, rows, cols)
                    u = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
                    x = u.mT if tall else u
                    gram = torch.empty((2, rows, rows), dtype=x.dtype, device=x.device)
                    train._bmm_epilogue(x, x.mT, gram, symmetric=True)
                    torch.testing.assert_close(gram, x @ x.mT, atol=0, rtol=0)
                    poly = torch.empty_like(gram)
                    ref = torch.empty_like(gram)
                    opts = dict(C=gram, alpha=2.0315, beta=-4.775)
                    train._bmm_epilogue(gram, gram, ref, **opts)
                    train._bmm_epilogue(gram, gram, poly, symmetric=True, **opts)
                    torch.testing.assert_close(poly, ref, atol=0, rtol=0)
                    # Check that every final update tile gets written.
                    out = torch.full_like(x, torch.nan)
                    train._bmm_epilogue(poly, x, out)
                    torch.testing.assert_close(out, poly @ x, atol=0, rtol=0)

    def test_chunked_muon_rows_and_parameter_pointer_offsets(self):
        # Long enough to cross the 8 MiB group boundary with a partial tail.
        torch.manual_seed(72)
        for rows, cols, steps in [(192, 512, 4), (512, 96, 5)]:
            with self.subTest(rows=rows, steps=steps):
                batch = 69
                raw = torch.randn((batch, rows, cols), device="cuda", dtype=torch.bfloat16)
                cfg = dict(steps=steps, polar_express=steps == 5)
                parts = [train._newtonschulz5_batched(x.clone(), row_sq=True, **cfg)
                         for x in raw.split(8)]
                expected, norms = (torch.cat(t) for t in zip(*parts))
                ortho, sq = train._newtonschulz5_batched(raw.clone(), row_sq=True, **cfg)
                torch.testing.assert_close(ortho, expected, atol=0, rtol=0)
                torch.testing.assert_close(sq, norms, atol=0, rtol=0)

                params = torch.randn_like(raw, dtype=torch.float32)
                ref = params.clone().add_(expected.float(), alpha=-0.004)
                ptrs = (torch.arange(batch, device="cuda", dtype=torch.int64)
                        * params.stride(0) * params.element_size() + params.data_ptr())
                for write_out in (True, False):
                    if not write_out:
                        params.zero_()
                        ref = torch.zeros_like(params).add_(expected.float(), alpha=-0.004)
                    result = train._newtonschulz5_batched(
                        raw.clone(), update=(ptrs, -0.004, (cols, 1)), write_out=write_out, **cfg)
                    torch.testing.assert_close(params, ref, atol=0, rtol=0)
                    if write_out:
                        torch.testing.assert_close(result, expected, atol=0, rtol=0)
                        self.assertTrue(result.is_contiguous())
                    else:
                        self.assertIsNone(result)

    def test_fused_down_projection_against_separate_and_fp32(self):
        torch.manual_seed(121)
        for dim, inter in [(256, 768), (384, 1152), (512, 1536), (768, 2304),
                           (1024, 3072), (1536, 4608), (512, 640)]:
            with self.subTest(dim=dim, inter=inter):
                rows = 384 if dim == 512 and inter == 1536 else 320
                h = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
                scale = torch.rand(dim, device="cuda") + 0.5
                gate_up = torch.randn(2 * inter, dim, device="cuda") * dim ** -0.5
                down = torch.randn(dim, inter, device="cuda") * inter ** -0.5
                # Non-contiguous incoming gradients and projection weights.
                probe = torch.randn(dim, rows, device="cuda", dtype=h.dtype).t()
                down = down.t().contiguous().t()

                def run(mode):
                    params = [v.detach().requires_grad_() for v in
                              (h.float() if mode == "fp32" else h, scale, gate_up, down)]
                    x, gain, gu, wd = params
                    if mode == "fp32":
                        z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
                        g, u = F.linear(z * gain, gu).chunk(2, -1)
                        y = x + F.linear(F.silu(g) * u, wd)
                    elif mode == "old":
                        z = train._NormSwiGLU.apply(x, gain, gu, 1e-6)
                        y = x + F.linear(z, wd.bfloat16())
                    else:
                        y = train._NormSwiGLU.apply(x, gain, gu, 1e-6, wd)
                    return (y.detach(), *torch.autograd.grad(y, params, probe.to(y.dtype)))

                old, new, ref = (run(mode) for mode in ("old", "new", "fp32"))
                torch.testing.assert_close(new[0], old[0], rtol=0, atol=0)
                for label, a, b, r in zip(("output", "input", "gain", "gate_up", "down"),
                                          old, new, ref):
                    old_err = (a.float() - r).norm() / r.norm()
                    new_err = (b.float() - r).norm() / r.norm()
                    delta = (a.float() - b.float()).norm() / a.float().norm()
                    self.assertLess(delta.item(), 0.004, label)
                    self.assertLess(new_err.item(), old_err.item() + 0.0002, label)

    def test_routed_experts_with_skew_and_empty_experts(self):
        torch.manual_seed(27)
        # Adjacent empty experts, entirely unused first/last experts, one hot
        # expert, non-power-of-two counts and partial tiles on both axes.
        for dim, inter, experts, k in [(512, 192, 13, 1), (512, 768, 8, 2), (256, 192, 17, 8), (256, 96, 19, 8),
                                       (384, 128, 9, 4), (128, 64, 7, 2), (768, 96, 17, 4)]:
            with self.subTest(dim=dim, inter=inter, experts=experts):
                n = 1031
                cfg = train.ModelConfig(hidden_size=dim, num_experts=experts,
                                        num_experts_per_tok=k, moe_intermediate_size=inter)
                layer = train.Experts(cfg).cuda()
                with torch.no_grad():
                    layer.gate_up_proj.normal_(std=dim ** -0.5)
                    layer.down_proj.normal_(std=inter ** -0.5)
                scores = torch.randn(n, experts, device="cuda")
                scores[:, (0, 2, 3, -1)] = -torch.inf
                scores[:, 1] += 12
                values, ids = scores.topk(k)
                weights = values.softmax(1).bfloat16().requires_grad_()
                x = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                probe = torch.randn(dim, n, device="cuda", dtype=x.dtype).t()
                params = (x, weights, layer.gate_up_proj, layer.down_proj)
                y = layer(x, ids, weights)
                actual = torch.autograd.grad(y, params, probe)
                with torch.no_grad():
                    torch.testing.assert_close(layer(x, ids, weights), y, atol=0, rtol=0)

                # Materialize the original sorted buffers as a bf16 reference.
                chosen, perm = ids.flatten().sort()
                token = perm // k
                inverse = perm.argsort()
                counts = torch.bincount(chosen, minlength=experts)
                offsets = counts.cumsum(0, dtype=torch.int32)
                rows = train._GatherTopK.apply(x, token, inverse, k)
                h = train._FusedSwiGLU.apply(rows, layer.gate_up_proj.bfloat16(), offsets)
                out = train._GroupedLinear.apply(h, layer.down_proj.bfloat16(), offsets)
                y0 = train._CombineTopK.apply(out, weights.flatten()[perm], inverse, token, k)
                old = torch.autograd.grad(y0, params, probe)
                torch.testing.assert_close(y, y0, atol=0, rtol=0)
                torch.testing.assert_close(actual[-1], old[-1], atol=0, rtol=0)
                for a, b in zip(actual, old):
                    self.assertLess(((a.float() - b.float()).norm() / b.float().norm()).item(), 0.005)
                for grad in actual[-2:]:
                    self.assertEqual(grad[counts == 0].count_nonzero().item(), 0)

    def test_expert_schedule_covers_every_tile_once(self):
        # Non-power-of-two banks, empty experts and a hot expert. Each
        # active tile must appear once and padding entries must be inert.
        for bm, group in [(64, 16), (128, 32), (64, 37)]:
            sizes = [0, 1, 64, 63, 129, 0, 0, 7177, 1026] * 4 + [0]
            offs = torch.tensor(sizes, device="cuda").cumsum(0, dtype=torch.int32)
            tokens = torch.cat([torch.arange(n, device="cuda", dtype=torch.int32) for n in sizes])
            plan = train._expert_schedule(offs, tokens, bm, group).tolist()
            expected, start = [], 0
            for e, count in enumerate(sizes):
                expected.extend([e, start + j, count - j] for j in range(0, count, bm))
                start += count
            self.assertEqual(sorted(row for row in plan if row[2] > 0), expected)

    def test_high_k_scatter_matches_ordered_fp32_reduction(self):
        torch.manual_seed(130)
        d, inter, experts, k, n = 512, 96, 128, 16, 4099
        scores = torch.randn(n, experts, device="cuda")
        scores[:, (0, 2, -1)] = -torch.inf
        scores[:, 1] += 5
        prob, ids = scores.topk(k)
        ids, perm = ids.flatten().sort(stable=True)
        tokens = (perm // k).int()
        p = prob.softmax(1).flatten()[perm].bfloat16()
        offsets = torch.bincount(ids, minlength=experts).cumsum(0, dtype=torch.int32)
        inverse = perm.argsort()
        scatter = train._expert_schedule(offsets, tokens, 64, experts)
        for transpose in (True, False):
            shape = (experts, 2 * inter, d) if transpose else (experts, d, inter)
            w = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            x = torch.randn(n * k, 2 * inter if transpose else inter,
                            device="cuda", dtype=torch.bfloat16)
            y = train._routed_sum_gemm(x, w, offsets, tokens, k, scatter, None if transpose else p)
            rows = train._grouped_gemm(x, w, offsets, transpose_w=transpose).float()
            if not transpose:
                rows *= p.float()[:, None]
            ref = train._sum_topk_rows(rows, inverse, k).bfloat16()
            self.assertLess(((y.float() - ref).norm() / ref.float().norm()).item(), 0.0001)

    def test_router_stats_reference_including_padded_lanes(self):
        torch.manual_seed(991)
        # Ragged batches, uneven top-k, ties, multiple layers and no valid rows.
        for e, k in [(8, 1), (17, 3), (32, 4), (64, 8), (96, 7), (512, 16)]:
            n = 537
            xs = tuple(torch.randn(n, e, device="cuda", dtype=torch.bfloat16).requires_grad_()
                       for _ in range(2))
            chosen = tuple(x.detach().topk(k, -1).indices for x in xs)
            for valid in (torch.rand(n, device="cuda") > 0.23,
                          torch.zeros(n, device="cuda", dtype=torch.bool)):
                with self.subTest(experts=e, top_k=k, rows=valid.count_nonzero().item()):
                    for x, ids in zip(xs, chosen):
                        local = train._LocalRouterStats.apply(x, ids, valid)
                        counts = torch.bincount(ids[valid].flatten(), minlength=e)
                        torch.testing.assert_close(local[:e], counts.float(), atol=0, rtol=0)

                    def measure(mask):
                        loss, stats = train.global_load_balancing_loss(
                            xs, chosen, mask, num_experts=e, top_k=k)
                        return loss, stats, torch.autograd.grad(loss, xs)

                    # The float mask takes the unfused PyTorch path.
                    loss, stats, grads = measure(valid)
                    ref, ref_stats, ref_grads = measure(valid.float())
                    torch.testing.assert_close(loss, ref)
                    for key, value in stats.items():
                        torch.testing.assert_close(value, ref_stats[key])
                    for g, g0 in zip(grads, ref_grads):
                        self.assertEqual(g[~valid].count_nonzero().item(), 0)
                        delta = (g.float() - g0.float()).norm()
                        self.assertLessEqual(delta.item(), 0.002 * g0.float().norm().item())

    def test_validation_skips_backward_stores_without_changing_logits(self):
        torch.manual_seed(347)
        config = train.ModelConfig(num_hidden_layers=1)
        model = train.ByteLM(config).cuda().eval()
        cu = torch.tensor([0, 111, 320], device="cuda", dtype=torch.int32)
        pos = torch.cat([torch.arange(111), torch.arange(209)]).cuda()
        ids = torch.randint(0, config.vocab_size, (320,), device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            expected = model(ids, pos, cu, 256).detach()
            with torch.no_grad():
                actual = model(ids, pos, cu, 256)
        self.assertGreater(actual.abs().max().item(), 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class ValidationWindowsTest(unittest.TestCase):
    def test_single_rank_preserves_padding_and_document_metadata(self):
        import numpy as np
        ids = np.arange(7)
        tgt = np.array([1, 2, 3, 4, 5, -100, -100])
        pos = np.array([0, 1, 2, 0, 1, 0, 1])
        cu = np.array([0, 3, 5, 7], dtype=np.int32)
        batch = (ids, tgt, pos, cu, 5)
        local, count, tokens, nbytes = train._stage_validation([batch], 9, "cpu", 0, 1, 7)
        self.assertEqual((count, tokens, nbytes), (1, 5, 9))
        self.assertEqual(local[0][0], 0)
        for tensor, expected in zip(local[0][1], batch[:-1]):
            torch.testing.assert_close(tensor, torch.from_numpy(expected))
        empty = train._stage_validation([], 0, "cpu", 0, 1, 7)
        self.assertEqual(empty, ([], 0, 0, 0))
