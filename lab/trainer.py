import io
import math
import time
from types import MethodType
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corpus import encoder
from . import sharing
from .protocol import BYTE_LIMIT, PROFILES, ROOT, digest, read, source
from .settings import CONFIG_FILES


@lru_cache(maxsize=16)
def causal_window(length, window, device):
    pos = torch.arange(length, device=device)
    distance = pos[:, None] - pos[None, :]
    return (distance >= 0) & (distance <= window)


class Attention:
    @staticmethod
    def flash_attn_func(q, k, v, causal, window_size):
        window = window_size[0]
        mask = None
        if 0 <= window < q.size(1) - 1:
            mask = causal_window(q.size(1), window, q.device)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask, is_causal=causal and mask is None, enable_gqa=q.size(2) != k.size(2))
        return out.transpose(1, 2)


@lru_cache(maxsize=1)
def upstream_gpt():
    # Import just the pinned declarations. Importing train.py normally starts a CUDA run.
    text = source("train.py").decode()
    body = text[text.index("@dataclass"):text.index("# Hyperparameters (edit these directly")]
    body = body.replace("@torch.compile(dynamic=False, fullgraph=True)\n", "")
    scope = dict(dataclass=dataclass, torch=torch, nn=nn, F=F, math=math, fa3=Attention, __name__=__name__)
    exec(compile(body, "autoresearch/train.py", "exec"), scope)
    return scope["GPT"], scope["GPTConfig"]


class AlternateMLP(nn.Module):
    def __init__(self, original, activation, expansion=4):
        super().__init__()
        self.activation = activation
        width = original.c_fc.in_features
        if expansion == 4:
            self.c_fc = original.c_fc
            self.c_proj = original.c_proj
        else:
            self.c_fc = nn.Linear(width, width * expansion, bias=False)
            self.c_proj = nn.Linear(width * expansion, width, bias=False)
            bound = math.sqrt(3 / width)
            nn.init.uniform_(self.c_fc.weight, -bound, bound)
            nn.init.zeros_(self.c_proj.weight)
        if activation == "swiglu":
            self.gate = nn.Linear(width, width * expansion, bias=False)

    def forward(self, x):
        h = self.c_fc(x)
        if self.activation == "swiglu":
            h = F.silu(self.gate(x)) * h
        elif self.activation == "relu2":
            h = F.relu(h).square()
        else:
            h = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}[self.activation](h)
        return self.c_proj(h)


def gated_attention(self, x, ve, cos_sin, window_size):
    b, t, _ = x.shape
    q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
    k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim)
    v = self.c_v(x).view_as(k)
    g = self.ve_gate(x[..., :self.ve_gate_channels])
    if self.variant == "output":
        v = v + ve.view_as(v)
    else:
        z = 1 + F.silu(g) if self.variant == "silu" else 2 * torch.sigmoid(g)
        z = z.view_as(v) if self.variant == "channel" else z.unsqueeze(-1)
        v = v + z * ve.view_as(v)
    upstream = type(self).forward.__globals__
    rope, norm = upstream["apply_rotary_emb"], upstream["norm"]
    q, k = norm(rope(q, *cos_sin)), norm(rope(k, *cos_sin))
    y = Attention.flash_attn_func(q, k, v, causal=True, window_size=window_size)
    if self.variant == "output":
        y = y * (2 * torch.sigmoid(g)).unsqueeze(-1)
    return self.c_proj(y.contiguous().view(b, t, -1))


def configure_gate(attn, variant, device):
    if attn.ve_gate is None or variant in ("constant", "learned"):
        return
    dims = {"shared": 1, "silu": attn.n_kv_head, "output": attn.n_head,
            "channel": attn.n_kv_head * attn.head_dim}
    with torch.random.fork_rng(devices=[]):
        attn.ve_gate = nn.Linear(attn.ve_gate_channels, dims[variant], bias=False).to(device)
    nn.init.zeros_(attn.ve_gate.weight)
    attn.variant = variant
    attn.forward = MethodType(gated_attention, attn)


class ConstantGate(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads

    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], self.heads))


def build_model(config, profile, device):
    gpt, config_type = upstream_gpt()
    unique = config["unique_layers"]
    layers = unique * config["repeats"]
    spec = config_type(sequence_len=config["context"], vocab_size=config["vocab_size"],
                       n_head=4, n_kv_head=config["kv_heads"], n_layer=layers,
                       n_embd=PROFILES[profile]["width"], window_pattern=config["window_pattern"])
    with torch.device(device):
        model = gpt(spec)
    model.init_weights()
    for block in model.transformer.h:
        if config["mlp"] != "relu2" or config.get("expansion", 4) != 4:
            block.mlp = AlternateMLP(block.mlp, config["mlp"], config.get("expansion", 4)).to(device)
        if config["value_gate"] == "constant" and block.attn.ve_gate is not None:
            block.attn.ve_gate = ConstantGate(config["kv_heads"])
        configure_gate(block.attn, config["value_gate"], device)
    sharing.tie_modules(model, sharing.DEFAULTS | config)
    if device.type == "cpu":
        model.float()
    return model


def optimizer_for(model, config):
    opt = model.setup_optimizer(embedding_lr=0.6, matrix_lr=0.04 * config["matrix_lr_scale"],
                                weight_decay=config["weight_decay"])
    if config["optimizer"] == "adamw":
        for group in opt.param_groups:
            if group["kind"] == "muon":
                group.update(kind="adamw", betas=(0.8, 0.95), eps=1e-10,
                             initial_lr=0.001 * config["matrix_lr_scale"])
    return opt


def fit(model, config, profile, train_ids, device, seed):
    spec = PROFILES[profile]
    context = config["context"]
    steps = spec["steps"]
    if steps <= 0 or spec["batch_tokens"] % spec["micro_tokens"] or spec["micro_tokens"] % context:
        raise ValueError("Training requires positive steps and whole microbatches and sequences")
    accumulation = spec["batch_tokens"] // spec["micro_tokens"]
    batch = spec["micro_tokens"] // context
    opt = optimizer_for(model, config)
    generator = torch.Generator().manual_seed(seed + 1)
    offsets = torch.arange(context + 1)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(steps):
        progress = step / steps
        factor = min(1.0, (1 - progress) / config["warmdown"])
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * factor
            if group["kind"] == "muon":
                group["momentum"] = 0.85 + 0.1 * min(step / 300, 1)
            if group["weight_decay"] > 0:
                group["weight_decay"] = config["weight_decay"] * (1 - progress)
        for _ in range(accumulation):
            starts = torch.randint(len(train_ids) - context, (batch, 1), generator=generator)
            chunk = train_ids[starts + offsets].to(device, dtype=torch.long)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
                loss = model(chunk[:, :-1], chunk[:, 1:].contiguous()) / accumulation
            loss.backward()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss")
        opt.step()
        model.zero_grad(set_to_none=True)
    if gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {"steps": steps, "training_seconds": elapsed, "tokens": steps * spec["batch_tokens"]}


@torch.no_grad()
def export(model, config, profile, data, path):
    quantized = {}
    for name, param in model.named_parameters():
        value = param.float().cpu()
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite trained parameter")
        scale = value.abs().max().item() / 127 or 1.0
        quantized[name] = (torch.round(value / scale).clamp(-127, 127).to(torch.int8), scale)
    bpe = read(data / "bpe.json")
    bpe["merges"] = bpe["merges"][:config["vocab_size"] - 1]
    payload = dict(config=config, profile=profile, bpe=bpe, weights=quantized)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    artifact = zlib.compress(buffer.getvalue(), level=9)
    path.write_bytes(artifact)
    code_bytes = len(source("train.py")) + len(source("prepare.py"))
    for file in [ROOT / "research.py", *sorted((ROOT / "lab").glob("*.py")), *CONFIG_FILES]:
        code_bytes += len(file.read_bytes().replace(b"\r\n", b"\n"))
    return {"model_sha256": digest(artifact), "model_bytes": len(artifact), "code_bytes": code_bytes,
            "artifact_bytes": len(artifact) + code_bytes, "parameters": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def evaluate(path, expected_hash, data, split, device):
    artifact = path.read_bytes()
    if digest(artifact) != expected_hash:
        raise ValueError("Corrupted model artifact")
    payload = torch.load(io.BytesIO(zlib.decompress(artifact)), map_location="cpu", weights_only=True)
    model = build_model(payload["config"], payload["profile"], device)
    params = dict(model.named_parameters())
    if params.keys() != payload["weights"].keys():
        raise ValueError("Model parameter mismatch")
    for name, (q, scale) in payload["weights"].items():
        params[name].copy_(q.float() * scale)
    model.eval()
    raw = (data / (split + ".txt")).read_bytes()
    enc = encoder(**payload["bpe"])
    target = enc.encode_ordinary(raw.decode())
    if enc.decode_bytes(target) != raw:
        raise ValueError("Tokenizer round trip failed")
    ids = torch.tensor([payload["config"]["vocab_size"] - 1, *target], device=device)
    window = PROFILES[payload["profile"]]["eval_context"]
    total = 0.0
    for pos in range(0, len(target), window):
        chunk = ids[pos:pos+window+1].unsqueeze(0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            total += model(chunk[:, :-1], chunk[:, 1:], reduction="sum").item()
    bpb = total / (math.log(2) * len(raw))
    if not math.isfinite(bpb):
        raise FloatingPointError("Non-finite evaluation")
    return bpb


def training_device(profile):
    if profile == "smoke":
        torch.set_num_threads(1)
        return torch.device("cpu")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Team runs require one visible BF16 CUDA GPU")
    return torch.device("cuda")


def train(config, profile, data, seed, path):
    device = training_device(profile)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_ids = torch.from_numpy(np.load(data / f"train-{config['vocab_size']}.npy").astype(np.int32))
    model = build_model(config, profile, device)
    metrics = fit(model, config, profile, train_ids, device, seed)
    metrics.update(export(model, config, profile, data, path))
    del model
    if metrics["artifact_bytes"] > BYTE_LIMIT:
        return dict(metrics, status="oversize")
    metrics["val_bpb"] = evaluate(path, metrics["model_sha256"], data, "dev", device)
    if device.type == "cuda":
        metrics["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return dict(metrics, status="ok")
