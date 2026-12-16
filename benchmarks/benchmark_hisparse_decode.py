# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node FP8 HiSparse comparison. Run unchanged from each checkout.

Use a separate process per build. The warm-up primes the prefix cache, so
request_wall_ms is a warm-prefix measurement, not a cold prefill result.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path


def measure(engine, prompts, sampling, repeat, skip):
    ids = [f"round-{repeat}-{i}" for i in range(len(prompts))]
    tokens = {rid: [] for rid in ids}
    done = set()
    first_ms = {}
    cached = {}
    steps = []
    start = time.perf_counter_ns()
    for rid, prompt in zip(ids, prompts):
        engine.add_request(rid, prompt, sampling)
    while engine.has_unfinished_requests():
        full = not done and all(tokens.values())
        t = time.perf_counter_ns()
        outputs = engine.step()
        end = time.perf_counter_ns()
        emitted = 0
        for out in outputs:
            rid = out.request_id
            current = list(out.outputs[0].token_ids)
            if current and not tokens[rid]:
                first_ms[rid] = (end - start) * 1e-6
                cached[rid] = out.num_cached_tokens
            emitted += len(current) - len(tokens[rid])
            tokens[rid] = current
            if out.finished:
                done.add(rid)
        if full and not done:
            if {out.request_id for out in outputs} != set(ids) or emitted < len(ids):
                raise RuntimeError("Interrupted full-batch decode")
            if skip:
                skip -= 1
            else:
                steps.append({"ms": (end - t) * 1e-6, "tokens": emitted})
    if not steps or len(done) != len(ids) or any(len(row) != sampling.max_tokens for row in tokens.values()):
        raise RuntimeError("No stable window or incomplete request")
    return dict(
        token_ids=list(tokens.values()),
        request_wall_ms=(end - start) * 1e-6,
        steps=steps,
        ttft_ms=list(first_ms.values()),
        cached_tokens=list(cached.values()),
    )


def summary(runs):
    steps = [s for r in runs for s in r["steps"]]
    elapsed = sorted(s["ms"] for s in steps)
    tokens = sum(s["tokens"] for s in steps)
    batch = len(runs[0]["token_ids"])
    total = sum(len(row) for r in runs for row in r["token_ids"])
    return {
        "steps": len(steps),
        "tokens": tokens,
        "step_p50_ms": statistics.median(elapsed),
        "step_p95_ms": elapsed[math.ceil(0.95 * len(steps)) - 1],
        "tpot_ms": sum(elapsed) * batch / tokens,
        "decode_tps": 1000 * tokens / sum(elapsed),
        "warm_request_tps": 1000 * total / sum(r["request_wall_ms"] for r in runs),
    }


def read_hisparse_counters(worker=None):
    """Sample on-device counters outside the timing window, before engine shutdown.

    The connector periodically flushes these counters. They show activity
    since the last flush, not all bytes copied over a long benchmark.
    """
    import torch
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    torch.npu.synchronize()
    connector = get_kv_transfer_group().connector_worker
    counters = {}
    # Core 0.35 binds names to leaders once at cache registration.
    # Following layers share their group's statistics.
    for name, handle in connector._group_leaders:
        runtime = handle.runtime
        group = runtime.index_group
        hits, misses = group.swap_stats.cpu().tolist()
        plan = getattr(runtime.cache_ops.workspace, "ordered", None)
        counters[name] = {
            "draft": handle.draft_layer,
            "hits": hits,
            "misses": misses,
            "host_to_device_bytes": misses * group.stats_row_bytes,
            "ordered_totals": None if plan is None else plan.totals[:-1].cpu().tolist(),
        }
    layers = {}
    if worker is not None:
        for name, layer in worker.vllm_config.compilation_config.static_forward_context.items():
            if "indexer" not in name:
                continue
            kv = getattr(layer, "kv_cache", None)
            tensors = (kv,) if isinstance(kv, torch.Tensor) else kv
            if isinstance(tensors, (tuple, list)):
                layers[name] = [(str(t.dtype), list(t.shape)) for t in tensors if isinstance(t, torch.Tensor)]
    return {"counters": counters, "indexer_cache": layers}


def run(args):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    rng = random.Random(args.seed)
    ids = [rng.choices(range(256, 32000), k=args.input_len) for _ in range(args.batch)]
    prompts = [TokensPrompt(prompt_token_ids=row) for row in ids]
    params = dict(temperature=0, ignore_eos=True, detokenize=False, output_kind=RequestOutputKind.CUMULATIVE)
    width = args.mtp + 1
    options = dict(
        model=str(args.model.resolve()),
        seed=args.seed,
        tensor_parallel_size=args.tp,
        distributed_executor_backend="mp" if args.tp > 1 else "uni",
        quantization="ascend",
        block_size=128,
        kv_cache_dtype="fp8",
        attention_config={
            "indexer_kv_dtype": "fp8",
            "hisparse_config": {"eager_host_mirror": True, "device_buffer_size": max(4096, width * 2048)},
        },
        kv_transfer_config={
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": args.host_pool_gib, "transfer_backend": "memfabric"},
        },
        max_model_len=args.input_len + args.output_len + width,
        max_num_seqs=args.batch,
        max_num_batched_tokens=args.chunk,
        kv_cache_memory_bytes=int(args.kv_cache_gib * (1 << 30)),
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        async_scheduling=False,
        skip_tokenizer_init=True,
        disable_log_stats=False,
        enforce_eager=False,
        additional_config={"enable_cpu_binding": False},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [args.batch * width]},
    )
    if args.mtp:
        options["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": args.mtp,
            "quantization": "ascend",
            "enforce_eager": False,
        }
    config = json.loads(json.dumps(options))
    print("BENCH OPTIONS", config, flush=True)
    llm = LLM(**options)
    try:
        print("BENCH prime prefix cache", flush=True)
        llm.generate(prompts, SamplingParams(max_tokens=1, **params), use_tqdm=False)
        print("BENCH warm decode", flush=True)
        llm.generate(prompts, SamplingParams(max_tokens=min(32, args.output_len), **params), use_tqdm=False)
        sampling = SamplingParams(max_tokens=args.output_len, **params)
        runs = []
        for i in range(args.repeats):
            run_result = measure(llm.llm_engine, prompts, sampling, i, args.skip)
            runs.append(run_result)
            print("BENCH run", i + 1, summary([run_result]), flush=True)
        result = dict(
            config=config,
            input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            skip=args.skip,
            output_len=args.output_len,
            runs=runs,
            summary=summary(runs),
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("BENCH RESULT", result["summary"], flush=True)
        result["hisparse"] = llm.collective_rpc(read_hisparse_counters)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        llm.llm_engine.engine_core.shutdown()


def compare(before, after):
    left, right = [json.loads(p.read_text()) for p in (before, after)]
    for k in ("config", "input_sha256", "skip", "output_len"):
        if left[k] != right[k]:
            raise ValueError(f"Workload mismatch: {k}")
    for a, b in zip(left["runs"], right["runs"], strict=True):
        if a["token_ids"] != b["token_ids"]:
            raise ValueError("Generated token IDs differ")
        if a["cached_tokens"] != b["cached_tokens"]:
            raise ValueError("Prefix reuse differs")
        if [s["tokens"] for s in a["steps"]] != [s["tokens"] for s in b["steps"]]:
            raise ValueError("Speculative acceptance differs in timed steps")
    x, y = summary(left["runs"]), summary(right["runs"])
    print(
        json.dumps(
            {
                "baseline": x,
                "candidate": y,
                "decode_tps_gain": y["decode_tps"] / x["decode_tps"] - 1,
                "tpot_reduction": 1 - y["tpot_ms"] / x["tpot_ms"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    bench = commands.add_parser("run")
    bench.add_argument("model", type=Path)
    bench.add_argument("output", type=Path)
    bench.add_argument("--input-len", type=int, default=16384)
    bench.add_argument("--output-len", type=int, default=128)
    bench.add_argument("--tp", type=int, default=1)
    bench.add_argument("--batch", type=int, default=2)
    bench.add_argument("--mtp", type=int, choices=range(8), default=3)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--skip", type=int, default=8)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--chunk", type=int, default=2048)
    bench.add_argument("--kv-cache-gib", type=float, default=1.375)
    bench.add_argument("--host-pool-gib", type=int, default=3)
    check = commands.add_parser("compare")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        compare(args.before, args.after)
