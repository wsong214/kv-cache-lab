"""Run paired fact-position and answer-quality trials or fixed-input decode timing."""

import argparse
import csv
import json
import platform
from math import exp, isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import MODEL, REVISION, decode_step, forward, prefill, score_answer, sync
from kv_cache import CacheLayout, LabCache
from report import STRATEGIES, write_csv
from workload import POSITIONS, build_position_workloads


QUALITY_FIELDS = (
    "case", "position", "strategy", "execution_order", "stored_kv_bytes", "expected_answer",
    "generated_answer", "recall_label", "exact_recall", "fact_start_token", "fact_end_token_exclusive",
    "first_recent_token_at_prompt_end", "first_recent_token_at_last_decode",
    "answer_nll_sum", "answer_token_count", "answer_nll_per_token",
    "tail_nll_sum", "tail_target_count",
)
TIMING_FIELDS = (
    "repeat", "strategy", "execution_order", "warmup_steps", "timed_steps",
    "decode_ms_per_token", "stored_kv_bytes", "first_timed_query_visible_tokens",
)


def ordered(items, seed, rotation):
    order = list(items)
    Random(seed).shuffle(order)
    shift = rotation % len(order)
    return order[shift:] + order[:shift]


@torch.inference_mode()
def quality_trial(model, tokenizer, workload, layout, strategy, args, device):
    cache = LabCache(layout, strategy, device)
    inputs = torch.tensor([workload.input_ids], device=device)
    tail_start = layout.capacity("eviction") + 1
    logits, totals = prefill(model, cache, inputs, args.chunk, tail_start)
    # The fork preserves the same prompt state for the independent answer probe.
    answer_cache = cache.fork()
    targets = tokenizer.encode(workload.answer, add_special_tokens=False)
    if not 1 <= len(targets) <= args.generated_tokens:
        raise ValueError("The canonical answer must fit in the generation budget")
    probe_logits = logits
    losses = []
    for index, target in enumerate(targets):
        losses.append(-F.log_softmax(probe_logits[0, 0].float(), dim=-1)[target])
        if index + 1 < len(targets):
            token = torch.tensor([[target]], device=device)
            probe_logits = model.lm_head(forward(model, answer_cache, token))
    answer_nll = torch.stack(losses).sum().item()
    del answer_cache, probe_logits

    token = logits.argmax(dim=-1)
    generated = [token]
    for _ in range(args.generated_tokens - 1):
        token = decode_step(model, cache, token)
        generated.append(token)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    tokens = torch.cat(generated, dim=1)[0].tolist()
    answer, hit = score_answer(tokenizer, tokens, workload.answer, eos_ids)
    _, first_word_hit = score_answer(tokenizer, tokens, workload.answer.split()[0], eos_ids)
    label = "exact" if hit else ("first_word_match" if first_word_hit else "other")
    tail_nll = totals[1].item()
    if not (isfinite(tail_nll) and isfinite(answer_nll)):
        raise RuntimeError("Non-finite token loss")
    boundary = args.prompt_tokens - (layout.capacity("eviction") - layout.sinks)
    return {
        "strategy": strategy, "stored_kv_bytes": cache.storage_bytes,
        "expected_answer": workload.answer, "generated_answer": answer,
        "recall_label": label, "exact_recall": hit,
        "fact_start_token": workload.fact_start_token,
        "fact_end_token_exclusive": workload.fact_end_token,
        "first_recent_token_at_prompt_end": boundary,
        "first_recent_token_at_last_decode": boundary + args.generated_tokens - 1,
        "answer_nll_sum": answer_nll, "answer_token_count": len(targets),
        "answer_nll_per_token": answer_nll / len(targets),
        "tail_nll_sum": tail_nll, "tail_target_count": args.prompt_tokens - tail_start,
    }


def quality_summary(rows):
    summary = []
    for position in POSITIONS:
        by_case = {}
        for row in rows:
            if row["position"] == position:
                by_case.setdefault(row["case"], {})[row["strategy"]] = row
        pairs = [pair for pair in by_case.values() if pair.keys() == STRATEGIES.keys()]
        if not pairs:
            continue
        baseline_hits = [pair for pair in pairs if int(pair["full"]["exact_recall"])]
        for strategy in STRATEGIES:
            group = [pair[strategy] for pair in pairs]
            hit = sum(int(row["exact_recall"]) for row in group)
            summary.append({
                "position": position, "strategy": strategy, "paired_cases": len(group),
                "exact_hits": hit, "recall_rate": hit / len(group),
                "first_word_only_hits": sum(row["recall_label"] == "first_word_match" for row in group),
                "full_cache_hits": len(baseline_hits),
                "hits_when_full_recalls": sum(int(pair[strategy]["exact_recall"]) for pair in baseline_hits),
                "answer_nll_per_token": sum(float(row["answer_nll_sum"]) for row in group)
                / sum(int(row["answer_token_count"]) for row in group),
                "tail_perplexity": exp(sum(float(row["tail_nll_sum"]) for row in group)
                                       / sum(int(row["tail_target_count"]) for row in group)),
            })
    return summary


def quality_pairs(rows):
    summary = []
    for position in POSITIONS:
        eviction = {row["case"]: row for row in rows
                    if row["position"] == position and row["strategy"] == "eviction"}
        compression = {row["case"]: row for row in rows
                       if row["position"] == position and row["strategy"] == "compression"}
        full = {row["case"] for row in rows
                if row["position"] == position and row["strategy"] == "full"}
        cases = sorted(eviction.keys() & compression.keys() & full, key=int)
        differences = [int(compression[case]["exact_recall"]) - int(eviction[case]["exact_recall"])
                       for case in cases]
        if cases:
            summary.append({
                "position": position, "paired_cases": len(cases),
                "int8_only": differences.count(1), "eviction_only": differences.count(-1),
                "same_recall": differences.count(0),
                "int8_minus_eviction_recall_pp": 100 * sum(differences) / len(cases),
                "median_paired_int8_minus_eviction_answer_nll": median(
                    float(compression[case]["answer_nll_per_token"])
                    - float(eviction[case]["answer_nll_per_token"]) for case in cases
                ),
            })
    return summary


@torch.inference_mode()
def timing_trial(model, ids, tokens, layout, strategy, args, device):
    cache = LabCache(layout, strategy, device)
    for chunk in ids.split(args.chunk, dim=1):
        forward(model, cache, chunk)
    for token in tokens[:args.warmup]:
        decode_step(model, cache, token)
    sync(device)
    start = perf_counter()
    for token in tokens[args.warmup:]:
        decode_step(model, cache, token)
    sync(device)
    steps = len(tokens) - args.warmup
    return {
        "strategy": strategy, "warmup_steps": args.warmup, "timed_steps": steps,
        "decode_ms_per_token": (perf_counter() - start) * 1000 / steps,
        "stored_kv_bytes": cache.storage_bytes,
        "first_timed_query_visible_tokens": min(
            args.prompt_tokens + args.warmup + 1, cache.capacity
        ),
    }


def timing_summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["repeat"], {})[row["strategy"]] = float(row["decode_ms_per_token"])
    pairs = [pair for pair in groups.values() if pair.keys() == STRATEGIES.keys()]
    if not pairs:
        return []
    results = []
    for strategy in STRATEGIES:
        values = [pair[strategy] for pair in pairs]
        results.append({
            "strategy": strategy, "paired_repeats": len(values),
            "median_ms_per_token": median(values), "min_ms_per_token": min(values),
            "max_ms_per_token": max(values),
            "median_paired_delta_vs_full_ms": median(
                pair[strategy] - pair["full"] for pair in pairs
            ),
            "median_paired_delta_vs_eviction_ms": median(
                pair[strategy] - pair["eviction"] for pair in pairs
            ),
        })
    return results


def save_summary(path, rows):
    if rows:
        write_csv(path, rows, tuple(rows[0]))


def load_trials(path, fields):
    if path.exists():
        with path.open(newline="") as file:
            return list(csv.DictReader(file))
    write_csv(path, [], fields)
    return []


def register_run(path, settings):
    content = json.dumps(settings, indent=2) + "\n"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"Settings or hardware differ from {path}. Choose a fresh output directory.")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def run_quality(model, tokenizer, layout, args, device, settings):
    register_run(args.out / "quality_run.json", dict(settings, cases=args.cases))
    path = args.out / "quality_trials.csv"
    rows = load_trials(path, QUALITY_FIELDS)
    completed = {(int(r["case"]), r["position"], r["strategy"]) for r in rows}
    window = layout.capacity("eviction") - layout.sinks
    for case in range(args.cases):
        workloads = build_position_workloads(
            tokenizer, args.prompt_tokens, window, args.generated_tokens - 1, args.seed, case,
        )
        for position in ordered(POSITIONS, args.seed + 1, case):
            position_index = POSITIONS.index(position)
            for order, strategy in enumerate(ordered(STRATEGIES, args.seed, case + position_index)):
                if (case, position, strategy) in completed:
                    continue
                print(f"Quality case {case + 1}/{args.cases} · {position} · {strategy}", flush=True)
                result = quality_trial(model, tokenizer, workloads[position], layout, strategy, args, device)
                rows.append(dict(result, case=str(case), position=position, execution_order=order))
                write_csv(path, rows, QUALITY_FIELDS)
        save_summary(args.out / "quality_summary.csv", quality_summary(rows))
        save_summary(args.out / "quality_pairs.csv", quality_pairs(rows))


def run_timing(model, tokenizer, layout, args, device, settings):
    window = layout.capacity("eviction") - layout.sinks
    workload = build_position_workloads(
        tokenizer, args.prompt_tokens, window, args.generated_tokens - 1, args.seed, 0,
    )["recent"]
    ids = torch.tensor([workload.input_ids], device=device)
    continuation = tokenizer.encode(
        " The clerk resumed the nightly inventory and filed the remaining inspection notes." * 8,
        add_special_tokens=False,
    )
    fixed_ids = continuation[:args.generated_tokens - 1]
    if len(fixed_ids) != args.generated_tokens - 1:
        raise ValueError("The requested timing stream exceeds the fixed continuation")
    tokens = torch.tensor([fixed_ids], device=device).split(1, dim=1)
    register_run(args.out / "timing_run.json", dict(
        settings, repeats=args.repeats, warmup_steps=args.warmup, fixed_input_ids=fixed_ids,
        prompt_case=0, position="recent",
    ))
    path = args.out / "timing_trials.csv"
    rows = load_trials(path, TIMING_FIELDS)
    completed = {(int(r["repeat"]), r["strategy"]) for r in rows}
    for repeat in range(args.repeats):
        for order, strategy in enumerate(ordered(STRATEGIES, args.seed, repeat)):
            if (repeat, strategy) in completed:
                continue
            print(f"Timing repeat {repeat + 1}/{args.repeats} · {strategy}", flush=True)
            result = timing_trial(model, ids, tokens, layout, strategy, args, device)
            rows.append(dict(result, repeat=str(repeat), execution_order=order))
            write_csv(path, rows, TIMING_FIELDS)
        save_summary(args.out / "timing_summary.csv", timing_summary(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("quality", "timing"))
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--out", type=Path, default=Path("runs/followup"))
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=8160)
    parser.add_argument("--generated-tokens", type=int, default=33)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (1 <= args.cases <= 64 and args.repeats > 0 and args.chunk > 0
            and 1 <= args.warmup < args.generated_tokens - 1 and args.prompt_tokens > 0):
        parser.error("Use 1–64 cases, positive repeat/prompt/chunk sizes, and leave timed decode steps after warmup.")
    device = torch.device(args.device)
    if (device.type == "cuda" and not torch.cuda.is_available()
            or device.type == "mps" and not torch.backends.mps.is_available()):
        parser.error(f"{device} is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float16, attn_implementation="sdpa",
        use_safetensors=True, sliding_window=None,
    ).eval().to(device)
    config = model.config
    layout = CacheLayout(config.num_hidden_layers, config.num_key_value_heads,
                         config.hidden_size // config.num_attention_heads,
                         args.prompt_tokens + args.generated_tokens - 1, sinks=4)
    if (layout.total_tokens > config.max_position_embeddings
            or args.chunk > layout.capacity("eviction") - layout.sinks
            or args.prompt_tokens <= layout.capacity("eviction") + 1):
        parser.error("Use a prompt and chunk size that fit the model and bind eviction during prefill.")
    settings = {
        "protocol": 1, "model": MODEL, "revision": REVISION, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "platform": platform.platform(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "attention": "torch SDPA", "seed": args.seed, "prompt_tokens": args.prompt_tokens,
        "generated_tokens": args.generated_tokens, "chunk": args.chunk, "sinks": layout.sinks,
        "eviction_window": layout.capacity("eviction") - layout.sinks,
        "shared_budget_bytes": layout.shared_budget_bytes,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    run = run_quality if args.phase == "quality" else run_timing
    run(model, tokenizer, layout, args, device, settings)


if __name__ == "__main__":
    main()
