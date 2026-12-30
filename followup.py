"""Run paired fact-position and answer-quality trials or fixed-input decode timing."""

import argparse
import csv
import json
import platform
import re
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
from workload import POSITIONS, REPLICATION_POSITIONS, build_position_workloads, replication_case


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


def quality_summary(rows, positions=POSITIONS):
    summary = []
    for position in positions:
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


def quality_pairs(rows, positions=POSITIONS):
    summary = []
    for position in positions:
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
    sync(device)
    measure_peak = args.cuda_peaks and device.type == "cuda"
    if measure_peak:
        torch.cuda.reset_peak_memory_stats(device)
    cache = LabCache(layout, strategy, device)
    for chunk in ids.split(args.chunk, dim=1):
        forward(model, cache, chunk)
    if measure_peak:
        sync(device)
        peak_prefill = torch.cuda.max_memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    for token in tokens[:args.warmup]:
        decode_step(model, cache, token)
    sync(device)
    start = perf_counter()
    for token in tokens[args.warmup:]:
        decode_step(model, cache, token)
    sync(device)
    steps = len(tokens) - args.warmup
    result = {
        "strategy": strategy, "warmup_steps": args.warmup, "timed_steps": steps,
        "decode_ms_per_token": (perf_counter() - start) * 1000 / steps,
        "stored_kv_bytes": cache.storage_bytes,
        "first_timed_query_visible_tokens": min(
            args.prompt_tokens + args.warmup + 1, cache.capacity
        ),
    }
    if args.cuda_peaks:
        peak_decode = torch.cuda.max_memory_allocated(device) if measure_peak else None
        result.update(cuda_peak_prefill_bytes=peak_prefill if measure_peak else None,
                      cuda_peak_decode_bytes=peak_decode)
    return result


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
        for field in ("cuda_peak_prefill_bytes", "cuda_peak_decode_bytes"):
            peaks = [int(row[field]) for row in rows if row["strategy"] == strategy
                     and groups[row["repeat"]].keys() == STRATEGIES.keys() and row.get(field)]
            if peaks:
                results[-1][f"max_{field}"] = max(peaks)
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
    replication = args.phase == "replication"
    positions = REPLICATION_POSITIONS if replication else POSITIONS
    if replication:
        settings = dict(settings, workload="balanced_phrase_filler_v1")
    register_run(args.out / "quality_run.json", dict(settings, cases=args.cases))
    path = args.out / "quality_trials.csv"
    fields = (*QUALITY_FIELDS, "filler_id") if replication else QUALITY_FIELDS
    rows = load_trials(path, fields)
    completed = {(int(r["case"]), r["position"], r["strategy"]) for r in rows}
    window = layout.capacity("eviction") - layout.sinks
    for case in range(args.cases):
        workloads = build_position_workloads(
            tokenizer, args.prompt_tokens, window, args.generated_tokens - 1, args.seed, case,
            replication=replication,
        )
        for position in ordered(positions, args.seed + 1, case):
            position_index = positions.index(position)
            for order, strategy in enumerate(ordered(STRATEGIES, args.seed, case + position_index)):
                if (case, position, strategy) in completed:
                    continue
                print(f"Quality case {case + 1}/{args.cases} · {position} · {strategy}", flush=True)
                result = quality_trial(model, tokenizer, workloads[position], layout, strategy, args, device)
                rows.append(dict(result, case=str(case), position=position, execution_order=order))
                if replication:
                    rows[-1]["filler_id"] = replication_case(case, args.seed)[1]
                write_csv(path, rows, fields)
        save_summary(args.out / "quality_summary.csv", quality_summary(rows, positions))
        save_summary(args.out / "quality_pairs.csv", quality_pairs(rows, positions))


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
    if args.cuda_peaks:
        settings = dict(settings, cuda_peak_allocated=True)
    register_run(args.out / "timing_run.json", dict(
        settings, repeats=args.repeats, warmup_steps=args.warmup, fixed_input_ids=fixed_ids,
        prompt_case=0, position="recent",
    ))
    path = args.out / "timing_trials.csv"
    peak_fields = ("cuda_peak_prefill_bytes", "cuda_peak_decode_bytes")
    fields = (*TIMING_FIELDS, *peak_fields) if args.cuda_peaks else TIMING_FIELDS
    rows = load_trials(path, fields)
    completed = {(int(r["repeat"]), r["strategy"]) for r in rows}
    for repeat in range(args.repeats):
        for order, strategy in enumerate(ordered(STRATEGIES, args.seed, repeat)):
            if (repeat, strategy) in completed:
                continue
            print(f"Timing repeat {repeat + 1}/{args.repeats} · {strategy}", flush=True)
            result = timing_trial(model, ids, tokens, layout, strategy, args, device)
            rows.append(dict(result, repeat=str(repeat), execution_order=order))
            write_csv(path, rows, fields)
        save_summary(args.out / "timing_summary.csv", timing_summary(rows))


DIAGNOSTIC_FIELDS = (
    "case", "position", "expected_answer",
    "full_answer", "int8_answer", "full_label", "int8_label",
    "first_divergence_index", "shared_prefix_token_ids",
    "full_token_id", "int8_token_id", "full_token_text", "int8_token_text",
    "p_full_token_under_full", "p_full_token_under_int8",
    "p_int8_token_under_full", "p_int8_token_under_int8",
    "canonical_next_token_id", "p_canonical_under_full", "p_canonical_under_int8",
)


def answer_label(answer, expected, hit):
    if hit:
        return "exact"
    compact_answer = re.sub(r"[\s\W_]+", "", answer.casefold())
    compact_expected = expected.casefold().replace(" ", "")
    if compact_answer == compact_expected:
        return "formatting_only"
    return "other"


@torch.inference_mode()
def diagnose_pair(model, tokenizer, workload, layout, args, device):
    inputs = torch.tensor([workload.input_ids], device=device)
    caches = [LabCache(layout, strategy, device) for strategy in ("full", "compression")]
    logits = []
    for cache in caches:
        for chunk in inputs.split(args.chunk, dim=1):
            hidden = forward(model, cache, chunk)
        logits.append(model.lm_head(hidden[:, -1:, :]))

    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else (eos or [])
    canonical = tokenizer.encode(workload.answer, add_special_tokens=False)
    generated = [[], []]
    divergence = {}
    for step in range(args.generated_tokens):
        active = [not tokens or tokens[-1] not in eos_ids for tokens in generated]
        next_ids = [int(logit.argmax().item()) if live else None for logit, live in zip(logits, active)]
        full_id, int8_id = next_ids
        if all(active) and full_id != int8_id and not divergence:
            prefix = generated[0]
            divergence = {
                "first_divergence_index": step,
                "shared_prefix_token_ids": json.dumps(prefix),
                "full_token_id": full_id, "int8_token_id": int8_id,
                "full_token_text": tokenizer.decode([full_id]),
                "int8_token_text": tokenizer.decode([int8_id]),
            }
            targets = {"full_token": full_id, "int8_token": int8_id}
            if step < len(canonical) and prefix == canonical[:step]:
                targets["canonical"] = canonical[step]
                divergence["canonical_next_token_id"] = canonical[step]
            for name, logit in zip(("full", "int8"), logits):
                probabilities = logit[0, 0].float().softmax(dim=-1)
                for label, token_id in targets.items():
                    divergence[f"p_{label}_under_{name}"] = probabilities[token_id].item()
        for index, token_id in enumerate(next_ids):
            if token_id is None:
                continue
            generated[index].append(token_id)
            if token_id not in eos_ids and step + 1 < args.generated_tokens:
                token = torch.tensor([[token_id]], device=device)
                logits[index] = model.lm_head(forward(model, caches[index], token))
        if all(tokens[-1] in eos_ids for tokens in generated):
            break
    result = {"expected_answer": workload.answer, **divergence}
    for name, tokens in zip(("full", "int8"), generated):
        answer, hit = score_answer(tokenizer, tokens, workload.answer, eos_ids)
        result[f"{name}_answer"] = answer
        result[f"{name}_label"] = answer_label(answer, workload.answer, hit)
    return result


def run_diagnostics(model, tokenizer, layout, args, device, settings):
    window = layout.capacity("eviction") - layout.sinks
    register_run(args.out / "diagnostics_run.json", dict(
        settings, pilot_case_count=args.cases, target_first_words=["copper", "ivory"],
    ))
    output_file = args.out / "diagnostics.csv"
    rows = load_trials(output_file, DIAGNOSTIC_FIELDS)
    completed = {(int(row["case"]), row["position"]) for row in rows}
    matched = 0
    for case in range(args.cases):
        workloads = build_position_workloads(
            tokenizer, args.prompt_tokens, window, args.generated_tokens - 1, args.seed, case,
        )
        if workloads["recent"].answer.split()[0] not in ("copper", "ivory"):
            continue
        matched += 1
        for position, workload in workloads.items():
            if (case, position) in completed:
                continue
            print(f"Diagnostics case {case} · {workload.answer} · {position}", flush=True)
            result = diagnose_pair(model, tokenizer, workload, layout, args, device)
            rows.append(dict(result, case=case, position=position))
            write_csv(output_file, rows, DIAGNOSTIC_FIELDS)
    if not matched:
        raise ValueError("No copper or ivory phrases in the selected pilot cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("quality", "timing", "replication", "diagnostics"))
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--out", type=Path, default=Path("runs/followup"))
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=8160)
    parser.add_argument("--generated-tokens", type=int, default=33)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda-peaks", action="store_true")
    args = parser.parse_args()
    if args.phase == "replication" and args.cases > 24:
        parser.error("Replication has 24 phrase/filler pairs")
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
    run = {"quality": run_quality, "replication": run_quality,
           "diagnostics": run_diagnostics, "timing": run_timing}[args.phase]
    run(model, tokenizer, layout, args, device, settings)


if __name__ == "__main__":
    main()
