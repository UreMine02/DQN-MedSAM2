"""Check whether NCCL works over GPU peer-to-peer on this node, before a long run.

Prints the `export` line to use on stdout and the measurements on stderr:

    eval "$(python scripts/p2p_probe.py)"

Each transport gets a fresh set of processes that run the operation training hangs on (a
1-element all_gather) and then DDP-sized all_reduces, checking the values: broken P2P can
also return wrong data. A transport that has not finished within --timeout is killed.
"""
import argparse
import os
import socket
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

TRANSPORTS = [  # first one that works wins
    ("P2P", {}),
    ("P2P without CUMEM", {"NCCL_CUMEM_ENABLE": "0"}),
    ("host memory (P2P off)", {"NCCL_P2P_DISABLE": "1"}),
]


def worker(rank, world_size, port, env, backend, mb, iters, queue):
    os.dup2(2, 1)  # NCCL logs to stdout, which the caller evals
    os.environ.update(env, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(backend, rank=rank, world_size=world_size)

    gathered = [torch.zeros(1, device=device) for _ in range(world_size)]
    dist.all_gather(gathered, torch.full((1,), float(rank), device=device))
    ok = [int(t.item()) for t in gathered] == list(range(world_size))

    x = torch.empty(mb * 2**20 // 4, device=device)
    expected = world_size * (world_size + 1) / 2
    seconds = 0.0
    for i in range(iters + 1):
        x.fill_(rank + 1.0)
        x[0].item()
        start = time.time()
        dist.all_reduce(x)
        x[0].item()  # waits for the GPU
        if i:  # the first one includes setup
            seconds += time.time() - start
        ok = ok and bool((x == expected).all())
    queue.put((ok, seconds / iters))
    queue.close()
    queue.join_thread()
    os._exit(0)  # tearing down a sick communicator can hang too


def probe(env, world_size, args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=worker, args=(r, world_size, port, env, args.backend, args.mb, args.iters, queue))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    deadline = time.time() + args.timeout
    try:
        while any(p.is_alive() for p in procs):
            if any(p.exitcode not in (None, 0) for p in procs):
                return "a rank crashed", None
            if time.time() > deadline:
                return f"HUNG (killed after {args.timeout}s)", None
            time.sleep(0.2)
        if any(p.exitcode != 0 for p in procs):
            return "a rank crashed", None
        results = [queue.get(timeout=10) for _ in procs]
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join()
    if not all(ok for ok, _ in results):
        return "WRONG DATA", None
    return "ok", max(t for _, t in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timeout", type=int, default=90, help="seconds before a transport counts as hung")
    parser.add_argument("--mb", type=int, default=50, help="all_reduce size; SAM2's gradients are ~47 MB")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--all", action="store_true", help="measure every transport instead of stopping at the first that works")
    parser.add_argument("--backend", default="nccl", help="gloo runs the probe's own logic on CPU")
    parser.add_argument("--world_size", type=int, default=0, help="default: every visible GPU")
    args = parser.parse_args()

    world_size = args.world_size or torch.cuda.device_count()
    if world_size < 2:
        print("p2p_probe: fewer than 2 GPUs, nothing to check", file=sys.stderr)
        return 0

    chosen = None
    for name, env in TRANSPORTS:
        # An exported NCCL_* setting would otherwise leak into every transport.
        for key in ("NCCL_P2P_DISABLE", "NCCL_CUMEM_ENABLE"):
            os.environ.pop(key, None)
        status, seconds = probe(env, world_size, args)
        timing = "" if seconds is None else f", {args.mb} MB all_reduce {seconds * 1e3:.1f} ms"
        print(f"p2p_probe: {name}: {status}{timing}", file=sys.stderr, flush=True)
        if status == "ok" and chosen is None:
            chosen = env
            if not args.all:
                break
    if chosen is None:
        print("p2p_probe: no transport works on this node", file=sys.stderr)
        return 1
    print("unset NCCL_P2P_DISABLE NCCL_CUMEM_ENABLE")
    for key, value in chosen.items():
        print(f"export {key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
