import math
import time
from types import MethodType

import numpy as np
import torch

from .lookup_space import SEED
from .protocol import BYTE_LIMIT, PROFILES, ROOT, baseline, digest
from .trainer import build_model, evaluate, export, training_device


def schedule(step, total, span, cfg):
    if step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    tail = min(1.0, (1 - step / total) / span)
    if cfg["curve"] == "power":
        tail = tail ** 1.2
    elif cfg["curve"] == "cosine":
        tail = 0.5 - 0.5 * math.cos(math.pi * tail)
    return max(cfg["floor"], tail)


def muon_step(opt, group):
    params = group["params"]
    p = params[0]
    g = torch.stack([v.grad for v in params])
    state = opt.state[p]
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(g)
    buf = state["momentum_buffer"]
    mu = group["momentum"]
    buf.lerp_(g, 1 - mu)
    g.lerp_(buf, mu)
    if opt.family == "muon_row":
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    x = g.bfloat16()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    coefs = type(opt)._step_muon.__globals__["polar_express_coeffs"]
    if opt.family == "muon_ns":
        coefs = [(3.4445, -4.775, 2.0315)] * 5
    for a, b, c in coefs:
        if p.size(0) > p.size(1):
            z = x.mT @ x
            x = a * x + x @ (b * z + c * (z @ z))
        else:
            z = x @ x.mT
            x = a * x + (b * z + c * (z @ z)) @ x
    w = torch.stack(params)
    lr = x.new_tensor(group["lr"] * max(1., p.size(0) / p.size(1)) ** 0.5)
    wd = x.new_tensor(group["weight_decay"])
    w.sub_(lr * x + lr * wd * w * ((x * w) >= 0))
    torch._foreach_copy_(params, list(w.unbind(0)))


def optimizer(model, cfg):
    opt = model.setup_optimizer(embedding_lr=cfg["embed_lr"], unembedding_lr=cfg["head_lr"],
                                adam_betas=(cfg["aux_beta1"], 0.95), matrix_lr=cfg["matrix_lr"],
                                weight_decay=cfg["weight_decay"])
    opt.family = cfg["optimizer"]
    for group in opt.param_groups:
        matrix = group["kind"] == "muon"
        group["matrix"] = matrix
        group["wd0"] = cfg["weight_decay"] if matrix else cfg["aux_wd"]
        if matrix and opt.family == "adamw":
            group.update(kind="adamw", betas=(cfg["matrix_beta1"], 0.95), eps=1e-10)
    if opt.family in ("muon_row", "muon_polar", "muon_ns"):
        opt._step_muon = MethodType(muon_step, opt)
    return opt


def batches(ids, profile, device):
    spec = PROFILES[profile]
    length = baseline(profile)["context"]
    count = spec["batch_tokens"] // spec["micro_tokens"]
    batch = spec["micro_tokens"] // length
    gen = torch.Generator().manual_seed(SEED + 1)
    starts = torch.randint(len(ids) - length, (spec["steps"], count, batch, 1), generator=gen)
    positions = starts.to(device) + torch.arange(length + 1, device=device)
    return ids.to(device)[positions].long(), digest(starts.numpy().tobytes())


class Engine:
    def __init__(self, profile, data, use_graph=True):
        self.profile = profile
        self.data = data
        self.device = training_device(profile)
        self.gpu = self.device.type == "cuda"
        torch.manual_seed(SEED)
        self.model = build_model(baseline(profile), profile, self.device)
        self.params = list(self.model.parameters())
        self.initial = [p.detach().clone() for p in self.params]
        size = baseline(profile)["vocab_size"]
        ids = torch.from_numpy(np.load(data / f"train-{size}.npy").astype(np.int32))
        self.data_batches, self.stream_hash = batches(ids, profile, self.device)
        self.static = self.data_batches[0, 0].clone()
        self.graph = None
        if self.gpu and use_graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model.zero_grad(set_to_none=False)
                    self.microstep()
                self.model.zero_grad(set_to_none=False)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.microstep()
            self.graph = graph
            self.model.zero_grad(set_to_none=False)
            graph.replay()
            graph.replay()
            captured = [p.grad.detach().float().clone() for p in self.params]
            graph_loss = self.loss
            self.model.zero_grad(set_to_none=False)
            self.microstep()
            self.microstep()
            diff = sum((p.grad.float()-v).square().sum() for p,v in zip(self.params,captured))
            scale = sum(v.square().sum() for v in captured)
            if not (scale.item()>0 and (diff/scale).item()<0.001 and torch.allclose(graph_loss,self.loss,rtol=1e-4)):
                raise RuntimeError("Graph failed two-microbatch accumulation check")
            self.loss = graph_loss
            self.model.zero_grad(set_to_none=False)
            torch.cuda.synchronize()

    def microstep(self):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
            loss = self.model(self.static[:, :-1], self.static[:, 1:].contiguous()) / self.data_batches.size(1)
        loss.backward()
        self.loss = loss.detach()

    def run(self, cfg, path):
        torch.manual_seed(SEED)
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.initial)
        self.model.zero_grad(set_to_none=False)
        opt = optimizer(self.model, cfg)
        total = self.data_batches.size(0)
        ema = None
        if self.gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        norm_clipped = torch.zeros((), dtype=torch.int32, device=self.device)
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        try:
            for step in range(total):
                progress = step / total
                matrix_factor = schedule(step, total, cfg["warmdown"], cfg)
                aux_factor = schedule(step, total, cfg["aux_warmdown"], cfg)
                for group in opt.param_groups:
                    group["lr"] = group["initial_lr"] * (matrix_factor if group["matrix"] else aux_factor)
                    if group["kind"] == "muon":
                        group["momentum"] = cfg["momentum_start"] + (cfg["momentum_end"] - cfg["momentum_start"]) * min(step / 300, 1)
                    group["weight_decay"] = group["wd0"] * (1 - progress if cfg["wd_curve"] == "linear" else 1.0)
                for batch in self.data_batches[step].unbind(0):
                    self.static.copy_(batch)
                    if self.graph is None:
                        self.microstep()
                    else:
                        self.graph.replay()
                    finite.logical_and_(torch.isfinite(self.loss))
                if cfg["clip"]:
                    norm = torch.nn.utils.clip_grad_norm_(self.params, cfg["clip"])
                    norm_clipped.add_(norm > cfg["clip"])
                opt.step()
                self.model.zero_grad(set_to_none=False)
                if cfg["ema"] and step >= max(0, total - 150):
                    with torch.no_grad():
                        if ema is None:
                            ema = [p.detach().float().clone() for p in self.params]
                        else:
                            torch._foreach_lerp_(ema, [p.detach().float() for p in self.params], 1 - cfg["ema"])
                if (step + 1) % 50 == 0 and not finite.item():
                    raise FloatingPointError(f"non-finite loss by step {step + 1}")
        finally:
            if "_step_muon" in vars(opt):
                del opt._step_muon
        if not finite.item():
            raise FloatingPointError("non-finite loss")
        if ema is not None:
            with torch.no_grad():
                for p, avg in zip(self.params, ema):
                    p.lerp_(avg.to(p.dtype), 0.5)
        if self.gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        del opt
        result = dict(steps=total, tokens=total * PROFILES[self.profile]["batch_tokens"],
                      training_seconds=elapsed, clipped_steps=norm_clipped.item(), stream_sha256=self.stream_hash)
        result.update(export(self.model, cfg, self.profile, self.data, path))
        extra = len((ROOT / "lookup.py").read_bytes().replace(b"\r\n", b"\n"))
        for k in ("code_bytes", "artifact_bytes"):
            result[k] += extra
        if result["artifact_bytes"] > BYTE_LIMIT:
            return dict(result, status="oversize")
        result["val_bpb"] = evaluate(path, result["model_sha256"], self.data, "dev", self.device)
        if self.gpu:
            result["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        return dict(result, status="ok", elapsed_seconds=time.perf_counter() - start)
