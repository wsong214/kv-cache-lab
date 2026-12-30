# KV Cache Lab: Eviction vs Compression at the Same Memory Budget

I used a question from my transformer coursework to design a small inference lab. Given the same space for key and value tensors, does it help more to keep recent tokens at full precision or to keep the whole prompt at lower precision?

The test uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), one prompt at a time, and one GPU. Each of three deterministic 8,160-token prompts has a two-word passphrase near the opening, a long set of synthetic archive entries, and a question about the passphrase at the end. The passphrase falls outside both the four attention sinks and the recent-token window by the final query. Every method sees the same cases. I seed the starting strategy order and rotate it for each case so each strategy runs once in each position.

## Completed T4 study

At the shared **49.5 MiB** KV budget, INT8 recovered **23/24** facts just outside the eviction window and eviction recovered **0/24**. Just inside the window, eviction recovered **24/24** and INT8 recovered **23/24**. Both recovered **24/24** near the final question.

The extended Modal run completed 288 recall trials, 30 token-level diagnostic replays, and 54 timing trials on a Tesla T4. In fixed-input timing at 8,160 prompt tokens, median decode latency was **22.36 ms/token** for eviction, **25.11** for full FP16, and **31.68** for INT8. At 16,352 tokens, both constrained caches used 99 MiB of persistent KV. Peak prefill allocation was approximately 1,098 MiB for eviction and 1,131 MiB for INT8, compared with 1,215 MiB for full FP16.

[Write-up](POST.md) · [Extended results and run settings](results/t4-extended) · [First Modal T4 study](results/t4-study)

![Exact passphrase recall by position](results/t4-extended/recall_by_position.png)

## Pilot results

The completed Colab pilot used a Tesla T4 GPU and three paired 8,160-token prompts. The early passphrase was outside the eviction window. Each percentage represents three cases.

| Strategy | Stored KV | Tail perplexity ↓ | Early fact recall ↑ | Decode ms/token ↓ | CUDA peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full FP16 | 96.0 MiB | 1.506 | 3/3 | 25.858 | 1,241.012 MiB |
| Eviction | 49.5 MiB | 1.538 | 0/3 | 25.902 | 1,195.012 MiB |
| INT8 storage | 49.5 MiB | 1.512 | 2/3 | 36.356 | 1,195.012 MiB |

At the shared budget, INT8 retained more early facts in this small sample and took about 40% longer per decode token than eviction. Tail perplexity differed much less than recall. The average covers mostly synthetic archive text, while recall tests a single early fact. The CUDA peak includes the model and temporary allocations as well as the KV cache. The full-cache baseline recovered all three facts.

These are pilot results for one model, three prompts, and one budget. A single case changes recall by one third. The completed Modal follow-ups are reported above. The earlier Apple M3 Pro run is preserved separately and used the same three prompts.

[CUDA results](results/cuda-t4/results.csv) · [CUDA trial answers](results/cuda-t4/trials.csv) · [CUDA run settings](results/cuda-t4/run.json) · [Apple results and lab notes](LAB.md)

![CUDA pilot quality and decode latency](results/cuda-t4/quality_latency.png)

## Cache budget

| Strategy | Storage | Token slots | Stored KV |
| --- | --- | ---: | ---: |
| Full cache | FP16 for every token | 8,192 | 96 MiB |
| Eviction | FP16 for the first 4 and latest 4,220 tokens | 4,224 | 49.5 MiB |
| Compression | Signed INT8 K and V with FP16 scales for every token | 8,192 | 49.5 MiB |

These capacities include space for decode. Qwen has 24 layers, 2 KV heads, and a 64-element head dimension. A full-cache slot uses `2 × 24 × 2 × 64 × 2` bytes. Compression stores 64 signed bytes plus one FP16 scale per K or V head vector, for exactly 51.5625% of the full storage in the default run. With custom lengths the common cap rounds up to one whole FP16 slot, so compression can use slightly less than the cap.

Eviction uses a ring buffer and keeps the original rotary positions. The causal mask enforces the sink-plus-window rule for every query, including when a prefill chunk crosses the window boundary. The sink idea comes from [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453).

Compression uses symmetric per-vector rounding to the range −127 through 127 and keeps actual `torch.int8` tensors. It dequantizes each layer to FP16 before standard PyTorch attention. Latency includes this work. The shared budget covers the persistent K/V buffers and scales. Temporary attention tensors, dequantization, model weights, and position metadata are outside that budget. The CSV also reports peak PyTorch allocated memory on CUDA.

## Run the lab

Open [KV_Cache_Lab.ipynb](KV_Cache_Lab.ipynb) in Colab, select a GPU runtime, and run the cells in order. If prompted for source files, upload [kv-cache-lab.zip](kv-cache-lab.zip) from the project root. The default notebook run uses 24 base prompts at three positions and all three cache strategies, then runs six paired timing repeats. Set `SMOKE = True` for a short setup check or enable `RUN_PILOT` to reproduce the original experiment.

The position sweep keeps the question, passphrase, and filler fixed within each base prompt. It moves the record just outside the recent window, just far enough inside to stay visible through decode, and near the question. The same run measures greedy recall and canonical answer loss using a teacher-forced answer from the same cached prompt. Timing uses a shared continuation and fresh prefill for every repeat. The synchronized timed region covers decode after warmup. The notebook exports raw CSVs, paired summaries, figures, and run settings.

Quality and timing can also run separately from the command line. Both save complete trials as they run. Rerun with the same settings and hardware to resume from an existing folder.

```sh
python followup.py quality --cases 24 --out runs/followup
python followup.py timing --repeats 6 --out runs/followup
```

### Run the follow-up on Modal

Install the Modal CLI and authenticate with your Modal account, then launch the T4 job from the project directory.

```sh
python -m pip install modal==1.7.1
modal token set
modal run --detach modal_lab.py --run-id t4-study
```

The default run performs the 24-prompt quality study and six paired timing repeats. A shorter check uses `modal run modal_lab.py --smoke --run-id t4-smoke`. Modal GPU compute and volume storage may incur charges. The job uses a 24-hour timeout.

Results are checkpointed approximately once a minute to the Modal volume `kv-cache-lab-results`, under the run ID. Use the same command and run ID to resume an interrupted run with the same settings and source files. Run IDs must be unique across concurrent jobs. Use `--phase quality` or `--phase timing` to run one phase. When attached, a completed job downloads `runs/modal-t4-study.zip`. For a detached job or an interruption, retrieve the persisted files with:

```sh
modal volume get kv-cache-lab-results /t4-study runs/modal-t4-study
```

Keep the run settings and source hashes with the raw CSVs. Modal timing is specific to the allocated T4 and software environment.

### Run the extended study on Modal

```sh
modal run --detach modal_lab.py --phase extended --run-id t4-extended
```

The extended study writes three result sets to the same run folder on the Modal volume.

- **Replication** crosses 12 fresh phrases with two filler streams each. The 24 matched cases use four shared filler streams and balance the six first words. Every case moves the fact through four positions and runs all three caches, for 288 quality trials. The trial CSV records the phrase, filler ID, and exact token offsets.
- **Diagnostics** replays the original copper and ivory cases under full FP16 and INT8. The CSV records both answers, formatting-only misses, and the probability each model assigns to both chosen tokens at the first divergence after an identical prefix. It also records the canonical answer token probability when that prefix matches the canonical tokenization.
- **Timing** tests 4,064, 8,160, and 16,352 prompt tokens with six paired repeats at each length. Each length matches the compressed and evicted KV allocation. CUDA peaks count allocated bytes including model weights, persistent KV, and temporary tensors. The prefill and decode peaks are recorded separately. The decode peak includes its warmup.

Use the same command and run ID to resume. The following command retrieves the output, including partial results, from the volume.

```sh
modal volume get kv-cache-lab-results /t4-extended runs/modal-t4-extended
```

For a local run with Python 3.10–3.12 and a CUDA GPU:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --out runs/lab
```

The first run downloads the pinned model checkpoint, about 1 GB. Use a new output directory for each run. Apple GPU runs use `--device mps`. A smaller wiring check uses `--prompt-tokens 352 --chunk 32 --cases 1 --out runs/smoke`, with the same device flags. The tests exercise storage accounting, ring wraparound, and agreement between the full-cache path and stock Qwen attention.

```sh
python -m unittest discover -s tests -v
```

## Read the results

- **Tail perplexity** is next-token perplexity on the same teacher-forced suffix for all three methods, starting once eviction has begun. Lower is better. The CSV also reports perplexity over the full prompt. Both pool token losses across cases before exponentiating.
- **Early fact recall** is the fraction of cases whose greedy answer starts with the two expected words, ignoring case and optional opening quotes. `trials.csv` includes the actual answers and the fact positions. Higher is better.
- **Decode latency** is the median across cases of synchronized wall-clock milliseconds per generated token after the first token and one untimed decode step. All methods run the same number of decode steps. Recall scoring uses text up to the first EOS token.
- **Stored KV** counts allocated tensor bytes, including INT8 scales. **CUDA peak allocation** is the highest PyTorch allocation observed across the paired trials and includes the model, KV buffers, and temporary tensors. It is blank on other devices.

The benchmark writes `results.csv`, `trials.csv`, `quality_latency.png`, and `run.json`. The summary uses complete paired cases, and the trial CSV keeps finished individual trials if a run is interrupted. In the checked-in Apple M3 Pro run, INT8 recovered 2/3 passphrases and eviction recovered 0/3 at 49.5 MiB. Eviction decoded faster. The full cache recovered 3/3. [Results CSV](results/results.csv) · [Raw trials](results/trials.csv) · [Run settings](results/run.json) · [Lab writeup](LAB.md)

![Apple M3 Pro pilot quality and decode latency](results/quality_latency.png)
