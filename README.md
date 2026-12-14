# capacity-law-serving

**Does a 12-slot CPU stream fit a 235B MoE, and how large is the expert union?**
Measurement preprint: routing traces, the expert-union law \(U(k)\), and greedy
decode on one Windows/WSL2 box (RTX 3070 left idle).

**Paper B (wait)** is the speculation/engine draft. It is **not for arXiv** until
a 30B `-v` smoke restores α and 235B 12-slot decode beats F10b `-ub 8` parity.
It is **not** this repo’s [`paper/paper.pdf`](paper/paper.pdf). Spec wall-clock
in `RESULTS.md` is a lab notebook, not a claim of the PDF.

This is **Paper 2A** (measurement), not [Cacheable by Design?](https://github.com/Shriniwas410/cacheable-by-design)
(arXiv:2608.18261, 137M router training). Do not mix those tok/s tables.

📄 Paper: [`paper/paper.pdf`](paper/paper.pdf) · Results: [`RESULTS.md`](RESULTS.md) ·
Cite: [`CITATION.cff`](CITATION.cff) ·
**Interactive explainer (GitHub Pages):** [capacity-law plots](https://shriniwas410.github.io/capacity-law-serving/)

## TL;DR

Qwen3-235B-A22B Q4_K_M is 132.4 GiB (142.2 GB). Full CPU mmap dies at a 110.6 GB `CPU_REPACK`
buffer. Stream-direct decode is **0.29 tok/s** (8-slot) and **0.38 tok/s**
(12-slot, 16.70 GiB RSS). Top-8 traces have shape `(94, 2048, 8)`; mean
`U(4)=18.98`. (The v1 prefetch result, lag-2 recovering 0% of the LRU–OPT gap, is
**withdrawn**: it was zero by construction. A corrected version has been submitted to arXiv.)
Per-layer-mean HorizonSpec T=1.54 is **not** engine min T=1.001. Speculation
α / `-ub 1` / `-ub 8` numbers in `RESULTS.md` are lab notes for a follow-on
engine paper, not claims in [`paper/paper.pdf`](paper/paper.pdf).

```mermaid
flowchart TD
  table["132.4 GiB Q4_K_M checkpoint on NVMe"] --> stream["12-slot CPU stream ~12 GB experts"]
  stream --> q{"U(k) ≤ slots?"}
  q -->|"U(4)=18.98 · 8-slot T=1.003"| no["extra I/O waves"]
  q -->|"engine min T=1.001 at 12 slots"| extra["k>1 verify does not fit"]
  no --> extra
```

## Repository layout

| Path | What |
|---|---|
| `RESULTS.md` | Measured findings F1–F15 with provenance |
| `measurements/` | Verdicts, configs, fio TSV, union JSON, prefetch sim (result withdrawn) |
| `measurements/traces/` | Four domain `.npz` traces (94×2048×8) |
| `engine/patches/` | llama.cpp patches on `1248fd8fa` (serial waves, skip-empty GEMM, umax v1). Set `LLAMA_CPP` |
| `llama-moe-trace/` | Router-telemetry add-on (weights untouched) |
| `docs/` | GitHub Pages explainer: slot-budget slider, U(k), engine-min T, spec ladder |
| `paper/` | LaTeX, bibliography, `verify_refs.py` |

Paper appendix tables point at files under `measurements/` (this used to be a local `week1/` dump).

## Reproduce analysis (no 235B weights required)

```bash
python measurements/uk_umax.py          # needs traces in measurements/traces/
python measurements/_min_layer_T.py measurements/traces 2 8,12,16
python measurements/g2a_prefetch_235b.py   # v1 prefetch sim; its result is withdrawn (see TL;DR)
python paper/verify_refs.py             # 0 HARD vs local PDF corpus (PDFs not in git)
```

Decode timings need Qwen3-235B-A22B Q4_K_M GGUF, Qwen3-0.6B-Q8_0, and llama.cpp
`1248fd8fa` (PR#25294 stream-direct) plus `engine/patches/` with
`LLAMA_CPP=/path/to/llama.cpp`. CPU only (`-ngl 0`). Shell helpers under
`measurements/*.sh` still use this lab's WSL paths (`/home/shri/src/llama.cpp`,
GGUF under `/home/shri/models/`); rewrite those or export the same layout.
Never load 235B on an 8 GB GPU while other training holds VRAM.

## What is NOT in the repo (and why)

GGUF weights, llama.cpp binaries, and copyrighted reference PDFs
(`paper/refpdfs/*.pdf`) are excluded — same policy as Cacheable by Design.
Verdicts, configs, traces, and the I/O TSV **are** included so every headline
number has a file.

## Paper numbers → files

| Claim | File |
|---|---|
| O_DIRECT ~2.35 GB/s | `measurements/fio_summary.tsv` |
| 8s / 12s greedy 0.29 / 0.38 tok/s | `measurements/ab235b_verdict.json`, `ab235b_12s_verdict.json` |
| U(4)=18.98 | `measurements/uk_235b.json` |
| HSpec per-layer-mean T=1.54 | `measurements/uk_umax_235b.json` |
| Engine min T=1.001 | `measurements/_min_layer_T.json` |
| lag-2 prefetch 0% (WITHDRAWN: zero by construction) | `measurements/g2a_235b.json` |

Lab notes for Paper B (not `paper.pdf`): spec `-ub 1` 0.80×
(`measurements/spec235b_verdict.json`), `-ub 8` 0.95× (k=2) and 0.98× (k=4)
of the same group's greedy baseline, single 16-token runs, no speedup claimed
(`measurements/spec235b_ub8/verdict.json`), umax v1 lose α=0
(`measurements/spec235b_umax/verdict.json`).

## Citation

Companion training paper: [arXiv:2608.18261](https://arxiv.org/abs/2608.18261).
This measurement preprint is the arXiv source in [`paper/paper.pdf`](paper/paper.pdf)
(not Paper B). `paper/paper.pdf` is v1; a corrected v2 (storage units, logged slab sizes,
withdrawn prefetch result, author e-mail) has been submitted to arXiv as a replacement of 2612.15529. GitHub citation metadata is in [`CITATION.cff`](CITATION.cff).
The arXiv id will be added here once the announcement is live.

Author: Shriniwas Ramesh Suram
([ORCID 0009-0009-0452-9407](https://orcid.org/0009-0009-0452-9407)).

## License

MIT — see [`LICENSE`](LICENSE).
