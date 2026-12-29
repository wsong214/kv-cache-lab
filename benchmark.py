"""Compare FP16 eviction and INT8 KV storage at a shared persistent budget."""

import argparse
import json
import platform
import re
from pathlib import Path
from random import Random
from time import perf_counter

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_cache import CacheLayout, LabCache
from report import RESULT_FIELDS, STRATEGIES, plot, summarize, write_csv
from workload import build_workload

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TRIAL_FIELDS = (
    "case", "strategy", "execution_order", "expected_answer", "generated_answer",
    "exact_recall", "fact_start_token", "fact_end_token_exclusive", "prompt_nll_sum",
    "prompt_target_count", "tail_nll_sum", "tail_target_count", "decode_ms_per_token",
    "cache_slots", "stored_kv_bytes", "budget_bytes", "cuda_peak_allocated_mib",
)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def forward(model, cache, inputs):
    positions, mask = cache.prepare(inputs.shape[1])
    hidden = model.model(
        input_ids=inputs, past_key_values=cache, cache_position=positions,
        attention_mask=mask, use_cache=True,
    ).last_hidden_state
    cache.finish()
    return hidden


def prefill(model, cache, ids, chunk, tail_start):
    totals = torch.zeros(2, device=ids.device)
    for start in range(0, ids.shape[1], chunk):
        end = min(start + chunk, ids.shape[1])
        hidden = forward(model, cache, ids[:, start:end])
        targets = ids[:, start + 1:end + 1]
        if targets.numel():
            logits = model.lm_head(hidden[:, :targets.shape[1], :])
            losses = F.cross_entropy(logits[0].float(), targets[0], reduction="none")
            totals[0] += losses.sum()
            totals[1] += losses[max(0, tail_start - (start + 1)):].sum()
            del logits, losses
    return model.lm_head(hidden[:, -1:, :]), totals


def decode_step(model, cache, token):
    return model.lm_head(forward(model, cache, token)).argmax(dim=-1)


def score_answer(tokenizer, generated, expected, eos_ids):
    end = next((i for i, token in enumerate(generated) if token in eos_ids), len(generated))
    answer = tokenizer.decode(generated[:end], skip_special_tokens=True).strip()
    # Require the two words at the beginning, optionally inside a quotation.
    pattern = r'^[\s"\'“‘]*' + re.escape(expected) + r'\b'
    return answer, int(bool(re.match(pattern, answer, re.IGNORECASE)))


@torch.inference_mode()
def run_trial(model, tokenizer, workload, layout, strategy, args, device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cache = LabCache(layout, strategy, device)
    ids = torch.tensor([workload.input_ids], device=device)
    tail_start = layout.capacity("eviction") + 1
    logits, totals = prefill(model, cache, ids, args.chunk, tail_start)
    token = logits.argmax(dim=-1)
    del logits
    generated = [token]

    # One untimed decode forward warms the decode path for every trial.
    token = decode_step(model, cache, token)
    generated.append(token)
    sync(device)
    start = perf_counter()
    for _ in range(args.generated_tokens - 2):
        token = decode_step(model, cache, token)
        generated.append(token)
    sync(device)
    latency = (perf_counter() - start) * 1000 / (args.generated_tokens - 2)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    prompt_nll, tail_nll = totals.tolist()
    if not torch.isfinite(totals).all().item():
        raise RuntimeError(f"{strategy} produced non-finite next-token loss")
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
    answer, hit = score_answer(tokenizer, torch.cat(generated, dim=1)[0].tolist(),
                               workload.answer, eos_ids)
    return {
        "strategy": strategy, "expected_answer": workload.answer,
        "generated_answer": answer, "exact_recall": hit,
        "fact_start_token": workload.fact_start_token,
        "fact_end_token_exclusive": workload.fact_end_token,
        "prompt_nll_sum": prompt_nll, "prompt_target_count": args.prompt_tokens - 1,
        "tail_nll_sum": tail_nll, "tail_target_count": args.prompt_tokens - tail_start,
        "decode_ms_per_token": latency, "cache_slots": cache.capacity,
        "stored_kv_bytes": cache.storage_bytes,
        "budget_bytes": layout.shared_budget_bytes if strategy != "full" else None,
        "cuda_peak_allocated_mib": peak,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--prompt-tokens", type=int, default=8160)
    parser.add_argument("--generated-tokens", type=int, default=33)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", help="Optional local copy of the pinned Qwen checkpoint")
    parser.add_argument("--out", type=Path, default=Path("runs/default"))
    args = parser.parse_args()
    if min(args.chunk, args.cases, args.prompt_tokens) < 1 or args.generated_tokens < 3:
        parser.error("Use positive chunk, case and prompt sizes and at least 3 generated tokens")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a Colab GPU runtime or select cpu/mps explicitly.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose a new or empty --out directory to preserve prior runs")

    args.out.mkdir(parents=True, exist_ok=True)
    results_file = args.out / "results.csv"
    figure = args.out / "quality_latency.png"
    trials = []
    write_csv(results_file, summarize(trials, args.cases), RESULT_FIELDS)
    write_csv(args.out / "trials.csv", trials, TRIAL_FIELDS)
    plot(results_file, figure)
    source = args.checkpoint or MODEL
    revision = {} if args.checkpoint else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **revision)
    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=torch.float16, attn_implementation="sdpa",
        use_safetensors=True, sliding_window=None, **revision,
    ).eval().to(device)
    config = model.config
    if config.model_type != "qwen2" or config.use_sliding_window:
        parser.error("This test requires Qwen2 with the model's native sliding window disabled")
    layout = CacheLayout(config.num_hidden_layers, config.num_key_value_heads,
                         config.hidden_size // config.num_attention_heads,
                         args.prompt_tokens + args.generated_tokens - 1, sinks=4)
    eviction_slots = layout.capacity("eviction")
    if layout.total_tokens > config.max_position_embeddings:
        parser.error("Prompt and decode exceed model context length")
    if args.chunk > eviction_slots - layout.sinks or args.prompt_tokens <= eviction_slots + 1:
        parser.error("Use a smaller chunk or longer prompt so eviction binds during prefill")

    metadata = {
        "model": source, "revision": REVISION if not args.checkpoint else None,
        "device": str(device), "platform": platform.platform(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "attention": "torch SDPA", "prompt_tokens": args.prompt_tokens,
        "generated_tokens": args.generated_tokens, "timed_decode_steps": args.generated_tokens - 2,
        "prefill_chunk": args.chunk, "cases": args.cases, "seed": args.seed,
        "attention_sinks": layout.sinks, "eviction_window": eviction_slots - layout.sinks,
        "shared_budget_bytes": layout.shared_budget_bytes,
        "full_storage_bytes": layout.total_tokens * layout.fp16_bytes_per_token,
        "tail_first_target_token_zero_based": eviction_slots + 1,
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    first_order = list(STRATEGIES)
    Random(args.seed).shuffle(first_order)
    for case in range(args.cases):
        workload = build_workload(tokenizer, args.prompt_tokens, args.seed, case)
        if not layout.sinks <= workload.fact_start_token < workload.fact_end_token <= (
            args.prompt_tokens - (eviction_slots - layout.sinks)
        ):
            parser.error("The opening fact must be outside both the sinks and final recent window")
        rotation = case % len(first_order)
        order = first_order[rotation:] + first_order[:rotation]
        for index, strategy in enumerate(order):
            print(f"Case {case + 1}/{args.cases}: {strategy}", flush=True)
            row = run_trial(model, tokenizer, workload, layout, strategy, args, device)
            trials.append(dict(row, case=case, execution_order=index))
            write_csv(args.out / "trials.csv", trials, TRIAL_FIELDS)
            print(f"  recall={row['exact_recall']}  "
                  f"decode={row['decode_ms_per_token']:.2f} ms/token", flush=True)
        write_csv(results_file, summarize(trials, args.cases), RESULT_FIELDS)
        plot(results_file, figure)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
