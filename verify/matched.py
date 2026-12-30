"""Optional CUDA comparison. Run once per mode from a clean process."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time

root = Path(__file__).resolve().parents[1]
args = argparse.ArgumentParser()
args.add_argument("mode", choices=("worker", "worker-cuda", "graph", "eager"))
args.add_argument("size", choices=("small", "8x320"))
args.add_argument("seed", type=int)
args.add_argument("directory", type=Path)
args = args.parse_args()
start_process = time.perf_counter()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
base = args.directory / f"{args.size}-{args.seed}"
base.mkdir(parents=True, exist_ok=True)
rows = 16 if args.size == "small" else 4
depth, width = (2, 64) if rows == 16 else (8, 320)
seed = args.seed
text = ("The red kite is over the hill. Mia picks it up and walks home. " * 64).encode()
held = ("Mia walks over the hill. The red kite is home. " * 4)[:127]
valid = [256, *held.encode(), 256]
train = [256, *text]
draw = seed
packets = []
for step in range(32):
    packet = []
    for _ in range(rows):
        draw = draw * 48271 % 2147483647
        offset = draw % (len(train) - 129)
        packet.extend(train[offset:offset + 129])
    packets.append(packet)
raw = b"".join(struct.pack(f"<{len(p)}H", *p) for p in packets)
gpu_score = args.mode == "worker-cuda"
checkpoint = base / ("initial-cuda.bt" if gpu_score else "initial.bt")
worker = None


def request(message):
    if isinstance(message, dict):
        message = json.dumps(message, separators=(",", ":"))
    worker.stdin.write(message + "\n")
    worker.stdin.flush()
    reply = json.loads(worker.stdout.readline())
    if "error" in reply:
        raise RuntimeError(reply)
    return reply


def used_mib():
    return int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], text=True).strip())


before = used_mib()
if args.mode in ("worker", "worker-cuda"):
    cuda = Path(os.getenv("BLOODTORCH_CUDA", root / ".tools/cu13"))
    env = os.environ.copy()
    env["PATH"] = f"{cuda}/bin/x86_64;{cuda}/bin;" + env["PATH"]
    worker = subprocess.Popen([root / "runs/bloodtorch-cuda.exe"], env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    info = request(dict(docs=[], size=args.size, seed=seed, rows=rows))
    request(dict(op="save", path=str(checkpoint.resolve()), versioned=True))
    wire = [json.dumps(dict(op="step", rate=0.002, windows=p, profile=True), separators=(",", ":")) for p in packets]

    def update(i):
        global compute_ms
        reply = request(wire[i])
        if reply["step"] != i + 1 or reply["targets"] != rows * 128:
            raise ValueError("wrong optimizer step or target count")
        compute_ms += reply["compute_ms"]
        return reply["loss"]

    def score():
        reply = request(dict(op="score", docs=[held], cuda=gpu_score))
        if (reply.get("backend") == "cuda") != gpu_score:
            raise ValueError("unexpected scoring backend")
        return reply["bits"]

    version = info["device"]
else:
    import torch
    from torch.nn import functional as F
    from python_gpu import GPT

    version = torch.__version__
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    model = GPT(depth, width)
    source = bytearray(checkpoint.read_bytes())
    header = struct.unpack_from("<4s9IQ", source)
    if header[:4] != (b"BT03", depth, width, 4 if rows != 16 else 0):
        raise ValueError("unexpected BT03 shape")
    if rows != 16 and struct.unpack_from("<I", source, 48)[0] != rows:
        raise ValueError("unexpected BT03 rows")
    weights = torch.frombuffer(source, dtype=torch.float32, offset=52 if rows != 16 else 48)
    offset = 0
    with torch.no_grad():
        for param in model.parameters():
            end = offset + param.numel()
            param.copy_(weights[offset:end].view_as(param))
            offset = end
    if offset != weights.numel():
        raise ValueError("weight count mismatch")
    model.cuda()
    graph_mode = args.mode == "graph"
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, betas=(0.9, 0.95),
                            weight_decay=0.05, fused=True, capturable=graph_mode)
    host = torch.tensor(packets, dtype=torch.long).view(32, rows, 129)
    batch = torch.empty((rows, 129), device="cuda", dtype=torch.long)
    eval_ids = torch.tensor(valid, device="cuda", dtype=torch.long)

    def gradient_step():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss

    begin = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    def update(i):
        global graph, captured, compute_ms
        batch.copy_(host[i])
        if graph_mode and i == 5:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = gradient_step()
        begin.record(stream)
        if graph_mode and i >= 5:
            graph.replay()
            result = captured
        else:
            result = gradient_step()
        end_event.record(stream)
        val = result.item()
        compute_ms += begin.elapsed_time(end_event)
        return val

    @torch.no_grad()
    def score():
        logits = model(eval_ids[:-1].view(1, -1))[0]
        return F.cross_entropy(logits, eval_ids[1:], reduction="sum").item() / (127 * math.log(2))

records = []
elapsed = 0.0
hit = None
try:
    start = time.perf_counter()
    initial = score()
    initial_ms = 1000 * (time.perf_counter() - start)
    for window in range(8):
        compute_ms = 0.0
        start = time.perf_counter()
        for j in range(4):
            loss = update(window * 4 + j)
            if not math.isfinite(loss):
                raise ValueError("nonfinite update")
            if window == j == 0:
                first = loss
        train_ms = 1000 * (time.perf_counter() - start)
        bits = score()
        elapsed += 1000 * (time.perf_counter() - start)
        if not math.isfinite(bits):
            raise ValueError("nonfinite validation")
        if hit is None and bits <= 4.0:
            hit = elapsed
        records.append(dict(through=(window + 1) * 4, train_ms=train_ms, compute_ms=compute_ms, eval_inclusive_ms=elapsed,
                            last_loss=loss, bits_per_byte=bits, delta_mib=used_mib() - before))
    if not worker and opt.state[next(model.parameters())]["step"].item() != 32:
        raise ValueError("wrong AdamW counter")
finally:
    if worker:
        worker.stdin.write("quit\n")
        worker.stdin.flush()
        if worker.wait(timeout=30):
            raise RuntimeError("worker exit failed")
report = dict(size=args.size, seed=seed, mode=args.mode, version=version, rows=rows,
              initial_bits=initial, initial_score_ms=initial_ms, first_loss=first, time_to_4_bits_ms=hit,
              process_ms=1000 * (time.perf_counter() - start_process),
              checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              batch_sha256=hashlib.sha256(raw).hexdigest(), validation_sha256=hashlib.sha256(held.encode()).hexdigest(),
              windows=records)
(base / f"{args.mode}.json").write_text(json.dumps(report, indent=2) + "\n")
print(args.size, seed, args.mode, first, bits, hit)
