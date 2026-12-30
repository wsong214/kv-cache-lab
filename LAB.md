# Lab notes

## What I expected

In coursework, I learned that a decoder can reuse its historical keys and values instead of recomputing them. I expected eviction to lose direct access to the opening passphrase once it left the recent window. INT8 storage could keep that part of the prompt at lower precision, so I expected it to recover more passphrases and stay closer to the full-cache perplexity. I was less sure about latency because INT8 storage has to dequantize a longer history before each attention call.

## What I measured

I ran three paired 8,160-token prompts with Qwen2.5-0.5B-Instruct on an Apple M3 Pro GPU using PyTorch MPS. In a short pilot, the full cache returned only the first word. I clarified that the answer should copy both words, then used that revised wording for every strategy in the long run. [Run settings](results/run.json) · [Trial answers](results/trials.csv)

| Strategy | Stored KV | Tail perplexity ↓ | Early fact recall ↑ | Decode ms/token ↓ |
| --- | ---: | ---: | ---: | ---: |
| Full FP16 | 96.0 MiB | 1.506 | 3/3 | 102.6 |
| Eviction | 49.5 MiB | 1.538 | 0/3 | 88.9 |
| INT8 storage | 49.5 MiB | 1.510 | 2/3 | 133.1 |

## Which kept the early fact?

At 49.5 MiB, INT8 storage recovered two of the three complete passphrases. On the miss it returned “amber” for “amber telescope.” Eviction returned “NightShift123” on all three cases. The full cache recovered all three, so the model could answer each prompt with the full history available.

Tail perplexity stayed close across the three methods even as passphrase recall changed. The tail was mostly predictable archive entries, so its average next-token loss was less sensitive to the single early fact. Eviction also had the lowest median decode latency in this run. INT8 storage kept more tokens in attention and added dequantization work, and this experiment measured their combined cost.

The result covers one model, three synthetic prompts, one budget, and one GPU backend. The latency applies to this MPS implementation. A separate Tesla T4 Colab pilot is summarized in the README. The completed Modal T4 studies are described in the [write-up](POST.md).
