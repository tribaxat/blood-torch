"""Optional independent PyTorch comparator for a BloodTorch .bin fixture."""
import argparse
import csv
import hashlib
from pathlib import Path
import statistics
import struct
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x):
    positions = torch.arange(x.shape[-2], device=x.device)[:, None]
    frequencies = 10000 ** (torch.arange(0, 32, 2, device=x.device) / 32)
    angle = positions / frequencies
    left, right = x[..., ::2], x[..., 1::2]
    return torch.stack((left * angle.cos() - right * angle.sin(),
                        left * angle.sin() + right * angle.cos()), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.n1 = nn.LayerNorm(w)
        self.n2 = nn.LayerNorm(w)
        self.qkv = nn.Linear(w, 3 * w)
        self.out = nn.Linear(w, w)
        self.ff = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, w // 32, 32).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(self.n2(x))


class GPT(nn.Module):
    def __init__(self, depth, width):
        super().__init__()
        self.tokens = nn.Embedding(257, width)
        self.layers = nn.Sequential(*(Block(width) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(self.layers(self.tokens(x))) @ self.tokens.weight.T


def train(raw, graph_mode):
    magic, depth, width = struct.unpack_from("<4sii", raw)
    if magic != b"BT01" or depth not in (2, 4, 6) or width != depth * 32:
        raise ValueError("unexpected model header")
    model = GPT(depth, width)
    flat = torch.frombuffer(raw, dtype=torch.float32, offset=12)
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            end = offset + param.numel()
            param.copy_(flat[offset:end].view_as(param))
            offset = end
    batches = flat[offset:].view(525, 4098).unbind()
    model.cuda()
    options = dict(fused=True, capturable=True) if graph_mode else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95),
                                  weight_decay=0.05, **options)
    packet = torch.empty(4098, device="cuda")

    def step():
        optimizer.zero_grad(set_to_none=True)
        x, y = packet[:4096].long().view(2, 16, 128)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss

    timings = []
    for i, row in enumerate(batches, 1):
        if i > 25 and (i - 26) % 100 == 0:
            start = time.perf_counter()
        packet.copy_(row)
        if graph_mode and i == 11:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                loss = step()
        if graph_mode and i >= 11:
            graph.replay()
        else:
            loss = step()
        val = loss.item()
        if i == 1:
            initial = val
        if i > 25 and (i - 25) % 100 == 0:
            timings.append((time.perf_counter() - start) * 10)
    if optimizer.state[next(model.parameters())]["step"].item() != 525 or not val < initial:
        raise RuntimeError("training check failed")
    return offset, initial, val, statistics.median(timings), *timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print(torch.__version__, torch.cuda.get_device_name(0), file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["FixtureSHA256", "Round", "Mode", "Parameters", "FirstLoss", "LastLoss",
                     "MedianMs", "Ms125", "Ms225", "Ms325", "Ms425", "Ms525"])
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in args.fixtures:
            raw = bytearray(path.read_bytes())
            digest = hashlib.sha256(raw).hexdigest().upper()
            for r in range(1, args.rounds + 1):
                for mode in ([False, True] if r % 2 else [True, False]):
                    result = train(raw, mode)
                    writer.writerow([digest, r, "graph-fused" if mode else "eager", *result])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
