# Where the eviction window ends, KV cache compression starts to pay off

At the same **49.5 MiB KV cache budget**, the biggest factor in my T4 experiment was where the answer sat in the prompt. Just outside the eviction window, INT8 recovered **23 of 24** passphrases and eviction recovered **zero**. Just inside the window, eviction recovered **all 24** and INT8 recovered **23**. Near the final question, both got **all 24**.

That changed how I think about the tradeoff. If the model needs something it read thousands of tokens ago, keeping the older KV entries at lower precision can be worth the extra decode time. If the relevant text is still in the window, eviction can give you the same answer faster.

## How I tested it

I ran Qwen2.5-0.5B-Instruct on a Tesla T4 with three cache strategies. The full FP16 baseline kept every token. Eviction kept the first four attention sinks and a rolling window in FP16. Compression kept the whole history as INT8 values with FP16 scales and dequantized the cache for attention.

For the 8,160-token prompts, the full cache used **96 MiB** of persistent KV storage, including room for decode. Eviction and INT8 each used **49.5 MiB**. Eviction spent those bytes on fewer, higher-precision entries. INT8 spent them on keeping the full history.

## The boundary result held up

The original three-prompt Colab pilot put the passphrase outside the window. Full FP16 recalled **3/3**, INT8 recalled **2/3**, and eviction recalled **0/3**. A larger T4 run then moved the fact across the boundary. INT8 won just outside the window (**16/24 vs. 0/24**), while eviction won just inside it (**21/24 vs. 14/24**). [Colab pilot](results/cuda-t4/results.csv) · [First Modal study](results/t4-study/quality_summary.csv)

For the extended run, I crossed 12 fresh passphrases with two filler streams each and moved each fact to four positions. The prompt length and final question stayed fixed. These are the exact recall counts on the 24 matched cases per position. [Extended recall results](results/t4-extended/replication/quality_trials.csv)

| Fact position | Full FP16 | Eviction | INT8 |
|---|---:|---:|---:|
| Far outside the window | 24/24 | 0/24 | 24/24 |
| Just outside | 24/24 | 0/24 | 23/24 |
| Just inside | 24/24 | 24/24 | 23/24 |
| Near the question | 24/24 | 24/24 | 24/24 |

![Exact passphrase recall by position and cache strategy](results/t4-extended/recall_by_position.png)

INT8’s outside miss contained `navy pencil` after an introductory label. The exact scorer required the answer to start with the phrase. The inside miss returned `night-shift pencil`, changing the answer itself. With fresh phrases, INT8’s deficit inside the window shrank from seven cases to one.

I replayed the original `copper` and `ivory` cases to see what a miss looked like. For `copper kettle` just inside the window, the FP16 and INT8 outputs shared a prefix up to `copper`. At the next step, full FP16 assigned **99.82%** probability to ` kettle`. INT8 assigned it **0.035%**, chose `ight`, and returned `copperight`. Meanwhile, INT8’s aggregate tail perplexity stayed within about **0.002** of full FP16 at every position in the extended run. Average next-token quality and exact recall told different stories. [Token diagnostics](results/t4-extended/diagnostics/diagnostics.csv)

## What preserving history cost on the T4

I ran six paired timing repeats per length, feeding the same continuation tokens to each strategy and timing decode after warmup.

| Prompt tokens | Full FP16 ms/token | Eviction ms/token | INT8 ms/token |
|---:|---:|---:|---:|
| 4,064 | 23.42 | 23.23 | 33.16 |
| 8,160 | 25.11 | 22.36 | 31.68 |
| 16,352 | 46.82 | 25.80 | 52.98 |

![Decode latency and peak prefill allocation by context length](results/t4-extended/latency_and_memory.png)

INT8 took about **42% more time per token** than eviction at 4K and 8K, and about **twice as long** at 16K. Full FP16 and INT8 saw the same history length, and INT8 was slower at all three lengths. That gap includes the cost of this implementation’s quantization and dequantization path. The wider gap against eviction also reflects the shorter history that eviction attends over.

At 16K, both constrained strategies stored **99 MiB of KV**, down about **48%** from the full cache’s **192 MiB**. Peak PyTorch allocation during prefill was **1,215 MiB** for full FP16, **1,131 MiB** for INT8, and **1,098 MiB** for eviction. That’s about **7%** and **10%** lower total peak allocation, respectively. Model weights and temporary tensors still take up space, and equal persistent KV storage can produce different allocation peaks. [Timing and allocation trials](results/t4-extended)

For this model and workload, I’d use eviction when I expect the relevant context to remain recent. I’d consider INT8 when older details still need to be recoverable and the latency budget can absorb the cost. The recall result is scoped to synthetic passphrases, and the timing numbers are specific to this PyTorch implementation on a T4.
