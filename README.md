# nibble

[![CI](https://github.com/dpologdvinity/nibble/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/dpologdvinity/nibble/actions/workflows/ci.yml)
[![nightly](https://img.shields.io/endpoint?url=https%3A%2F%2Fdpologdvinity.github.io%2Fnibble%2Fbadge.json)](https://dpologdvinity.github.io/nibble/)
[![CodeQL](https://github.com/dpologdvinity/nibble/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/dpologdvinity/nibble/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/dpologdvinity/nibble/badge)](https://scorecard.dev/viewer/?uri=github.com/dpologdvinity/nibble)
[![codecov](https://codecov.io/gh/dpologdvinity/nibble/graph/badge.svg?token=JHKTRQI9DY)](https://codecov.io/gh/dpologdvinity/nibble)
[![License: MIT](https://img.shields.io/github/license/dpologdvinity/nibble)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Platform: Linux x86-64 | arm64](https://img.shields.io/badge/platform-linux%20x86--64%20%7C%20arm64-lightgrey.svg)](#build)
[![Dependencies: none](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen.svg)](ARCHITECTURE.md)
[![Last commit](https://img.shields.io/github/last-commit/dpologdvinity/nibble/master)](https://github.com/dpologdvinity/nibble/commits/master)
[![Open issues](https://img.shields.io/github/issues/dpologdvinity/nibble)](https://github.com/dpologdvinity/nibble/issues)
[![Code size](https://img.shields.io/github/languages/code-size/dpologdvinity/nibble)](https://github.com/dpologdvinity/nibble)
[![Dependabot](https://img.shields.io/badge/dependabot-enabled-025e8c.svg?logo=dependabot)](.github/dependabot.yml)
[![Latest release](https://img.shields.io/github/v/release/dpologdvinity/nibble)](https://github.com/dpologdvinity/nibble/releases/latest)
[![Dashboard](https://img.shields.io/badge/dashboard-GitHub%20Pages-blue.svg)](https://dpologdvinity.github.io/nibble/)

nibble is a from-scratch LLM inference engine in C++20. It loads GGUF model
files directly (mmap, no conversion step), implements its own byte-level BPE
tokenizer and transformer forward pass, and is checked against llama.cpp as a
reference. It has no runtime dependencies beyond the C++ standard library and
pthreads.

nibble targets one job: run quantized open-weight chat models on a CPU, correctly. "Correctly" means it is checked
against llama.cpp at every step: the same token ids from the tokenizer, and logits that agree with llama.cpp's to
within the rounding noise two correct implementations have (see [Correctness](#correctness)). It is a small,
readable code base (about 6,000 lines of library code, comments included) rather than a framework: see
[ARCHITECTURE.md](ARCHITECTURE.md) for how it is put together.

## Status

Milestones M0–M7 are done. Qwen2.5-0.5B, Llama 3.2 1B and TinyLlama 1.1B run on the CPU in F16, Q8_0, Q4_0,
Q5_0, Q5_1 and the k-quants Q4_K, Q5_K and Q6_K (the files llama.cpp's `llama-quantize` makes as `Q4_K_M`,
`Q5_K_M` and `Q6_K`), with AVX2/AVX-VNNI kernels (scalar twins kept as the reference) on a thread pool, a
sampler, and a multi-turn `nibble chat`. See [Performance](#performance) for numbers against llama.cpp.

## Quickstart

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
tools/download_models.sh                                   # Qwen2.5-0.5B-Instruct F16 (about 1.3 GB)
build/nibble chat -m models/qwen2.5-0.5b-instruct-fp16.gguf
```

Type a message and press Enter; the reply streams to the terminal. `nibble --help` lists the other subcommands
(`run`, `info`, `bench`); [Usage](#usage) has the details. To run a smaller, faster quantized file, build it with
`tools/make_quants.sh` (needs the llama.cpp tools; see [Getting a model](#getting-a-model)).

A container image is also available: `docker build -t nibble .`, then
`docker run --rm -it -v "$PWD/models:/models:ro" nibble chat -m /models/<file>.gguf`.

## Supported models

| model | types | how to get it |
|-------|-------|---------------|
| Qwen2.5-0.5B-Instruct | F16, Q8_0, Q4_0, Q4_K_M, Q5_K_M, Q6_K | `tools/download_models.sh` (F16), then `tools/make_quants.sh` (the rest) |
| Llama-3.2-1B-Instruct | F16, Q4_K_M, Q5_K_M, Q6_K | `tools/convert_hf.sh llama32-1b` (F16), then `tools/make_quants.sh` |
| TinyLlama-1.1B-Chat-v1.0 | F16, Q4_K_M, Q5_K_M, Q6_K | `tools/convert_hf.sh tinyllama-1.1b` (F16), then `tools/make_quants.sh` |

**Tensor types the loader accepts:** F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K. The files above are the
ones tested. `Q4_K_M` and `Q5_K_M` are *mixes*: `llama-quantize` stores most matrices as Q4_K / Q5_K but uses Q6_K for
some, Q5_0 / Q5_1 or Q8_0 where a row length is not a multiple of 256 (Qwen2.5-0.5B), and F32 for norms. `Q6_K` is
a mix too wherever that fallback applies: Qwen2.5-0.5B's `Q6_K` file is Q8_0 in every matrix whose rows are 896 long
and Q6_K only in `ffn_down`. On Qwen2.5-0.5B the fallback types hold 71% of the layer weights in all three files. Other
k-quant mixes should load if they use only the types above, but are not claimed. Files with other types (Q2_K, Q3_K,
Q4_1, IQ*, BF16, ...) are rejected at load with an error naming the type.

`convert_hf.sh` downloads the Hugging Face weights at a pinned commit, checks
every file against the hashes the Hugging Face API lists for that commit, and
converts them offline with the pinned llama.cpp converter. It refuses repos whose
config could make the converter run repo code (`auto_map`, or an unexpected
`tokenizer_class`). `nibble chat` picks the chat format from the model's chat
template: ChatML (Qwen2.5), Llama 3 header format (Llama 3.2) or Zephyr
(TinyLlama). The Llama 3.2 prompt carries the official template's default
knowledge-cutoff and date lines, and trims system and user text as that template
does.

Changes for Qwen since M4: a given `--seed` now gives different output than in
M4, because each reply derives its own seed; generation also stops on `</s>` and
the FIM pad, repo-name and file-separator tokens, as in llama.cpp; and with
special parsing, `</s>` is now a control token.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

Requires CMake ≥ 3.25 and g++ 13 or clang 18. Catch2 is fetched at configure time.

The SIMD kernels are chosen at startup, from what the CPU supports: AVX2 + FMA + F16C with AVX-VNNI, the same
without AVX-VNNI, or the scalar kernels. An x86-64 build contains all three (unless `-DNIBBLE_SIMD=OFF`), so the
same binary runs on any x86-64 CPU; other targets build the scalar kernels only. Linux arm64 is built and tested
weekly that way ([portability](.github/workflows/portability.yml)).
`NIBBLE_NATIVE` defaults to ON (`-march=native` for everything except the kernels), so a native build may not
run on an older CPU than the build host; `-DNIBBLE_NATIVE=OFF` builds for plain x86-64, which is how the
release binaries and the container image are built. `-DNIBBLE_SIMD=OFF` leaves the SIMD kernels out (scalar
only). `-DNIBBLE_BUILD_TESTS=OFF` skips the tests (and the Catch2 download). `nibble info <model.gguf>` prints the
tier in use, e.g. `kernels: avx2+fma+f16c+avxvnni`, `kernels: avx2+fma+f16c` or `kernels: scalar`, and the
environment variable `NIBBLE_KERNELS=scalar|avx2|avx2+vnni` forces a tier (an error if the CPU lacks it).
The AVX-VNNI tier is skipped, with a CMake status message, when the compiler does not accept `-mavxvnni` or with
`-DNIBBLE_SIMD_VNNI=OFF`; such a build uses the AVX2 tier on AVX-VNNI CPUs too.

Prebuilt binaries: each [release](https://github.com/dpologdvinity/nibble/releases) has one
`nibble-<version>-linux-x86_64.tar.gz` (with a `.sha256` file) and an image `ghcr.io/dpologdvinity/nibble:<version>`.

## Getting a model

```sh
tools/download_models.sh                      # qwen2.5-0.5b-instruct-fp16.gguf into models/
tools/convert_hf.sh llama32-1b                # Llama-3.2-1B-Instruct F16 (downloads and converts, hash-verified)
tools/convert_hf.sh tinyllama-1.1b            # TinyLlama-1.1B-Chat F16
tools/build_llama_cpp.sh                      # builds the pinned llama.cpp (llama-quantize, llama_ref, llama-bench)
tools/make_quants.sh                          # Q8_0 and Q4_0 of Qwen, and Q4_K_M / Q5_K_M / Q6_K of all three
```

`models/` is git-ignored. Each script skips files that already exist.

## Usage

```sh
build/nibble info models/qwen2.5-0.5b-instruct-fp16.gguf
build/nibble run -m models/qwen2.5-0.5b-instruct-fp16.gguf -p "The capital of France is" -n 32
build/nibble chat -m models/qwen2.5-0.5b-instruct-q4_0.gguf
```

`nibble --help` prints the subcommands and `nibble --version` the build's git SHA. `nibble info <model.gguf>`
prints the GGUF metadata and tensor table (a quick way to see which quantization types a file really contains).

`nibble run` flags:

| flag | meaning |
|------|---------|
| `-m <model.gguf>` | model file (required) |
| `-p <prompt>` | prompt text (exactly one of `-p` / `-f`) |
| `-f <file>` | read the prompt from a file |
| `-n <N>` | maximum tokens to generate (default 256) |
| `-t <N>` | worker threads (default: see [Default thread count](#performance)) |
| `-c <N>` | context length (default: min(4096, model context)) |
| `--temp <f>` | sampling temperature, >= 0; 0 is greedy (default 0.8) |
| `--top-k <N>` | top-k cutoff; 0 disables (default 40) |
| `--top-p <f>` | nucleus cutoff in (0, 1] (default 0.95) |
| `--seed <u64>` | sampler seed (default: random); each reply draws its own stream, derived from the seed and the reply's index, so a seeded `chat` is reproducible and its turns are not correlated |

Sampling order is top-k, then temperature-scaled softmax, then top-p. llama.cpp's
default chain is top-k, top-p, min-p (0.05), temperature, so the same flag values
select a different nucleus there.

Text streams to stdout; a stop reason and timing line go to stderr. Bad flag
values print usage and exit 2; errors such as a missing model exit 1.

`nibble chat -m <model.gguf> [--system <text>] [-n N] [-t N] [-c N]` plus the
sampling flags reads one user message per stdin line and streams each reply to
stdout (`-n` is per reply, default 512). Blank lines are skipped. It prompts with
`> ` on stderr only when stdin is a terminal, stops at EOF, and on a full context
prints `[context full]` and exits 0.

`nibble bench -m <model.gguf> [-t 1,2,4] [-p 512] [-n 128] [-r 5] [--mem] [--out f.jsonl]`
measures prefill (`pp<p>`) and decode (`tg<n>`) tok/s per thread count (median, min,
max over `-r` reps after one warm-up); `--mem` adds a memory-bandwidth probe (GB/s means
1e9 bytes per second). `--out` appends one JSON line per measurement (delete the file
to start fresh); each line carries `"kernels"`, the same string `nibble info` prints
(`avx2+fma+f16c+avxvnni`, `avx2+fma+f16c` or `scalar`); rows without the field predate it and are
scalar. `nibble bench --version` prints the baked-in git SHA (`-dirty` if
tracked files differ from HEAD). `tools/bench_llamacpp.sh <model> <threads>
<out.jsonl>` (env `P`, `N`, `R` override prompt tokens=512, gen tokens=128, reps=5; it also appends) produces the same schema from llama.cpp's `llama-bench`. Results live in
`bench/results/`.

## Tests

```sh
ctest --test-dir build -LE e2e    # unit, integration, allocation and CLI tests (about 290 cases, a few minutes)
```

These need no model files and run in CI on every push (see [CONTRIBUTING.md](CONTRIBUTING.md) for the sanitizer,
scalar-kernel and fuzzing variants). The **end-to-end tests** (`-L e2e`) compare against llama.cpp on the real models
and need the model files, a pinned llama.cpp build and golden files. CI runs the Qwen2.5-0.5B cases nightly (see
[How nibble is tested](#how-nibble-is-tested)); the full set runs locally:

```sh
tools/build_llama_cpp.sh && tools/build_llama_cpp.sh --generic && tools/make_quants.sh
for m in qwen2.5-0.5b-f16 qwen2.5-0.5b-q8_0 qwen2.5-0.5b-q4_0 qwen2.5-0.5b-q4_k_m qwen2.5-0.5b-q5_k_m qwen2.5-0.5b-q6_k \
         llama32-1b-f16 llama32-1b-q4_k_m llama32-1b-q5_k_m llama32-1b-q6_k \
         tinyllama-1.1b-f16 tinyllama-1.1b-q4_k_m tinyllama-1.1b-q5_k_m tinyllama-1.1b-q6_k; do
  tools/make_golden.sh $m
done
ctest --test-dir build -L e2e     # 42 model x prompt cases plus tokenizer and file-mix checks
```

Cases skip themselves when a model or golden is missing. The goldens (about 40-50 MB each) are not committed.

## Correctness

Everything below compares nibble with the pinned llama.cpp release (b11715) on the same model file and the same
tokens: at every position of a 64-token greedy generation (three prompts per model) the logits must agree.

**Tokenizer.** 37/37 corpus cases tokenize exactly as llama.cpp does for each of the three tokenizers (Qwen2 BPE,
Llama 3 BPE, TinyLlama SentencePiece), and 5/5 special-token cases and the end-of-generation token sets match too.

**F16 models** are held to a strict gate: logit cosine ≥ 0.999 at every position, identical argmax except at
near-ties (top-2 gap < 1e-3), and greedy decoding may diverge only at a near-tie. Minimum cosine is 0.99996 or better
on all three models, and greedy matches 64/64 on all but one Qwen prompt, which diverges at a near-tie where an fp64
reference agrees with nibble.

**Quantized models** compare against llama.cpp's *generic* (non-SIMD, no weight repacking) build with an F32 KV cache
and flash attention off, because that is the algorithm nibble reproduces; the quantization itself (block formats,
quantizers, dequantizers, block dot products) is bit-identical to ggml's generic code, pinned by golden vectors. The
gate is looser because quantizing the activations at every matmul amplifies rounding-level differences: independent
correct implementations (nibble, generic llama.cpp, an fp64 oracle) agree only to about 0.997 cosine at the worst
positions. The gate is cosine ≥ 0.995 at every position and on the prefill last row, and top-1 agreement on ≥ 90% of
positions (near-ties count as agreement); greedy decoding is reported but not asserted. Two exceptions, both recorded
in the test source with the evidence:

* **Llama-3.2 k-quant files** use a per-position floor of 0.97: on them llama.cpp's own generic and native builds
  disagree by more than 0.995 at the same positions where nibble does (the lowest nibble value is 0.9765).
* **Other k-quant files** may have one position between 0.99 and 0.995. Two files have exactly one (Qwen Q4_K_M "code",
  TinyLlama Q4_K_M "chat"); it disappears when nibble is built with `-DNIBBLE_SIMD=OFF`, so it comes from sub-ulp
  differences in the SIMD float kernels flipping one requantization rounding, not from the quantized kernels.

Minimum logit cosine over the positions of each prompt, and the lowest top-1 agreement over the three prompts:

| model | capital | code | chat | min top-1 agreement |
|---|---|---|---|---|
| Qwen2.5-0.5B F16 | 1.0000 | 1.0000 | 1.0000 | 100% |
| Qwen2.5-0.5B Q8_0 | 0.9993 | 0.9989 | 0.9973 | 99% |
| Qwen2.5-0.5B Q4_0 | 0.9992 | 0.9990 | 0.9979 | 100% |
| Qwen2.5-0.5B Q4_K_M | 0.9989 | 0.9941 | 0.9969 | 97% |
| Qwen2.5-0.5B Q5_K_M | 0.9985 | 0.9979 | 0.9954 | 97% |
| Qwen2.5-0.5B Q6_K | 0.9992 | 0.9973 | 0.9965 | 99% |
| Llama-3.2-1B F16 | 1.0000 | 1.0000 | 1.0000 | 100% |
| Llama-3.2-1B Q4_K_M | 0.9987 | 0.9907 | 0.9836 | 91% |
| Llama-3.2-1B Q5_K_M | 0.9965 | 0.9939 | 0.9765 | 98% |
| Llama-3.2-1B Q6_K | 0.9937 | 0.9959 | 0.9828 | 94% |
| TinyLlama-1.1B F16 | 1.0000 | 1.0000 | 1.0000 | 100% |
| TinyLlama-1.1B Q4_K_M | 0.9990 | 0.9990 | 0.9934 | 99% |
| TinyLlama-1.1B Q5_K_M | 0.9992 | 0.9989 | 0.9960 | 99% |
| TinyLlama-1.1B Q6_K | 0.9992 | 0.9986 | 0.9958 | 96% |

(The numbers move with rounding-level changes; they are re-recorded when kernels change. The k-quant rows were recorded
at the end of M7.)

## How nibble is tested

Every pull request is built and tested in several configurations before it can merge, and the slower checks
(real-model accuracy against llama.cpp, long fuzzing, other CPUs and compilers) run on a schedule against `master`. Each
workflow file opens with its reason and how to run it by hand ([CONTRIBUTING.md](CONTRIBUTING.md#ci-and-automation)).

| When | Workflow | What it protects |
|---|---|---|
| every PR and push to `master` | [ci](.github/workflows/ci.yml) | The required gate: formatting, clang-tidy, ruff and mypy, the Python tool tests, then the non-e2e suite built with the documented compiler floor (g++ 13, clang 18), as released (runtime kernel dispatch), with scalar kernels only, under ASan+UBSan and under TSan; a minimum line coverage; 60 s of fuzzing each for the GGUF parser and the loader. |
| every PR and push to `master`, and tags | [package](.github/workflows/package.yml) | The release tarballs and container image still build and run (called by ci and release). |
| PRs touching the engine, CLI, build or tests | [pr-report](.github/workflows/pr-report.yml) | One comment per PR with the change's effect on decode/prefill speed (interleaved ABBA runs against the merge base), binary size, peak memory and the min cosine of the Qwen2.5-0.5B end-to-end tests against llama.cpp. A second workflow, which never runs PR code, posts it. The comment names the commit it describes, and is marked outdated when a newer commit's run produced no report. |
| `fix:` PRs touching `src/`, `include/` or `cli/` | [fix-proof](.github/workflows/fix-proof.yml) | A bug fix carries a test that fails without it: the PR's tests are run on its merge base, built with ASan+UBSan, and at least one must fail. A base that does not build with the new tests also passes. A PR whose tests skip or cannot run here is red like one without a test; the owner's `no-test-needed` label (reason in the PR) waives both. Not yet required. |
| every PR and push to `master`, weekly | [codeql](.github/workflows/codeql.yml) | CodeQL over the C++ (nibble parses untrusted GGUF files) and the workflow files (injection, token permissions). |
| every PR and push to `master`, weekly | [gitleaks](.github/workflows/gitleaks.yml) | No secret in the commits being added; weekly over the full history, so new rules reach old commits. |
| PRs touching workflows | [actionlint](.github/workflows/actionlint.yml) | A typo in a workflow (expression, `needs:`, input) cannot silently stop it from running; shellcheck on `run:` blocks. |
| every PR | [labeler](.github/workflows/labeler.yml) | Area labels (`kernels`, `gguf`, ...) from the changed paths, for the changelog and triage. |
| every PR | [claude-review](.github/workflows/claude-review.yml) | Inline review comments from Claude on PRs by the owner, Dependabot and the agent; it never approves or blocks. |
| every PR | [agent-approval](.github/workflows/agent-approval.yml) | A PR opened by Claude stays red until the owner, a member or a collaborator approves its current head commit (not yet a required check). |
| every PR | [automerge](.github/workflows/automerge.yml) | Auto-merge only for the owner's own PRs and Dependabot's minor and patch updates, never for agent PRs. |
| nightly | [nightly](.github/workflows/nightly.yml) | Every end-to-end test on the Qwen2.5-0.5B family (F16, Q8_0, Q4_0, Q4_K_M, Q5_K_M, Q6_K) against llama.cpp; ASan+UBSan on a real Q4_K_M model; about 2 h of fuzzing each for the parser and the loader, with a corpus kept between nights; a trend benchmark. |
| weekly | [portability](.github/workflows/portability.yml) | The suite on 64-bit ARM (scalar kernels), the newest GCC and Clang with warnings as errors, and the build with SIMD off. |
| weekly, and pushes to `master` | [scorecard](.github/workflows/scorecard.yml) | OpenSSF Scorecard grades the supply chain: pinned actions, token permissions, branch protection, dependency updates. |
| weekly | [link-check](.github/workflows/link-check.yml) | Links in the README and docs; one open issue lists the broken ones. |
| after nightly, portability and ci on `master`, and daily | [dashboard](.github/workflows/dashboard.yml) | Keeps the history of those runs and publishes the [dashboard](https://dpologdvinity.github.io/nibble/) and the nightly badge. |
| a failing scheduled job | [claude-triage](.github/workflows/claude-triage.yml) | Claude diagnoses the `ci-failure` issue and, with a reproducer, opens an `agent/` PR (below). |
| `@claude` from the owner or a collaborator | [claude](.github/workflows/claude.yml) | Hands Claude a task from an issue or a PR in this repository (fork PRs are skipped); it answers or opens an `agent` PR. |
| a `v*` tag pushed by the owner | [release](.github/workflows/release.yml) | Refuses a tag anyone else pushed. The whole ci suite on the tagged commit, then a draft release with the tarballs, the ghcr.io image, build-provenance attestations and SPDX SBOMs, and the CHANGELOG.md section as its notes. |

When a scheduled job fails, the fix comes back as a pull request that has to prove itself:

```mermaid
flowchart LR
  A["nightly or portability job fails"] --> B["one ci-failure issue per job"]
  B --> C["claude-triage: diagnosis from the issue and the logs"]
  C --> D["agent/ PR: failing test, then the fix"]
  D --> E["fix-proof on the merge base, CI, PR report"]
  E --> F["agent-approval: red until the owner or a collaborator approves"]
  F --> G["owner merges"]
```

- The nightly and portability jobs report through a small `report-job` step: it opens one `ci-failure` issue per job
  (or comments on the open one), and closes it when the job is green again at the tip of `master`. A job that hits
  its time limit counts as a failure.
- claude-triage reads the issue body and the failing run's log. Only with a reproducer and high confidence does it
  open an `agent/` PR with the failing test as the first commit and the fix as the second; otherwise it stops at a
  diagnosis comment.
- Agent PRs are never auto-merged: the owner reviews and merges them. The owner can also hand Claude work with
  `@claude` on an issue or on a PR from this repository, and claude-review comments on every PR the owner,
  Dependabot or the agent opens.

The [dashboard](https://dpologdvinity.github.io/nibble/) charts the scheduled runs over time: speed, accuracy, fuzzing
hours, binary size and coverage, and the latest status of every scheduled job. A job that hits its time limit counts as
failing, and the nightly badge reads "stale" (orange) when no nightly result has arrived for 36 hours (a failing
result stays "failing", red, however old). CI-runner speed numbers are trends; the benchmark tables below come from an
idle dedicated machine.

**Verifying a release.** From the next release on, the tarballs and the container image carry build-provenance and
SBOM attestations signed by the release workflow. To check that a download was built from this repository by that
workflow (here for a tag `v0.9.0`; the image tag has no `v`, and the image check reads the registry, so log in with
`docker login ghcr.io` first):

```sh
gh attestation verify nibble-v0.9.0-linux-x86_64.tar.gz -R dpologdvinity/nibble \
  --signer-workflow dpologdvinity/nibble/.github/workflows/release.yml
gh attestation verify oci://ghcr.io/dpologdvinity/nibble:0.9.0 -R dpologdvinity/nibble \
  --signer-workflow dpologdvinity/nibble/.github/workflows/release.yml
```

The SPDX SBOMs (`*.spdx.json`) are attached to the release next to the tarballs.

## Performance

The Q4_K_M and Q6_K files of all three models were re-recorded as paired ABBA blocks after the prefill tiles for Q5_0
and the k-quants (`gemm.cpp`, `kquant_avx2.cpp`) existed (nibble `3b702e5`; the table below). The files made only of
k-quants, Llama-3.2-1B and TinyLlama-1.1B, still prefill 2.3–3.2× slower than llama.cpp: `pp512` is 2.27–2.58× slower
at t = 1 and 2.53–3.17× slower at t = 8 (llama.cpp ÷ nibble). The tiles helped at t = 1, where the blocks recorded
before them (nibble `2a0ab2c`) put the same four files at 4.0–4.7× (two of those blocks include a run started under
load; without them the range is 4.0–4.9×). Those earlier blocks are no baseline at t = 8: llama.cpp's own speed varied
more than 3× inside single blocks. The Qwen2.5-0.5B `Q4_K_M` and `Q6_K` files are mostly not k-quants (71% of the
weights in their layers are Q5_0 or Q8_0; see Supported models), so their `pp512` at t = 8, 1.06× and 1.15× slower,
says little about k-quant speed. Decode on these six files is slower than llama.cpp at t = 1 (1.14–1.25× on Qwen,
1.61–1.83× on the other two) and at t = 8 (1.07–1.27×).

All numbers come from `bench/results/*.jsonl`; the charts and the tables below are
generated from them by `bench/plot.py` (`bench/plot.py` writes `docs/bench/*.svg`,
`bench/plot.py --markdown` prints the tables). `tools/bench_final.sh` runs both
tools and writes the rows.

**Machine:** Intel Core i7-1265U (2 P-cores with Hyper-Threading plus 8 E-cores, 12
logical CPUs; AVX2, FMA, F16C, AVX-VNNI), under WSL2 on a shared laptop. g++ 13
Release build; llama.cpp b11715 (`tools/bench_llamacpp.sh`).

**Why paired ratios.** Absolute tok/s on this machine drift between sessions far more
than the load average shows; clock speed, temperature and background work are not
in it. Two single-session runs at t = 8, both with load average below 2, put llama.cpp
at 1.31× nibble's Qwen2.5-0.5B Q4_0 decode speed and then at 0.69× an hour later
(the first session alternated which tool ran first per (model, t), which put nibble
first in every t = 8 pair; the second ran llama.cpp first). The second session's rows
are kept, unused by the charts and tables, in `bench/results/session2-discarded.jsonl`.
So the comparison uses
ratios from paired blocks, which cancel slow drift, and absolute tok/s are only
shown per block or per session.

**Protocol** (`tools/bench_final.sh --abba`): `nibble bench -p 512 -n 128 -r 5`
and `llama-bench` with the same sizes and thread count, each reporting the median
of 5 reps after 1 warm-up. One ABBA block runs llama.cpp, nibble, nibble, llama.cpp
back to back for one (model, thread count). Before every run the driver waits 45 s,
then until the 1-minute load average is below 2 (at most 10 minutes). The block
ratio is the mean of the two llama.cpp medians divided by the mean of the two nibble
medians; above 1 means llama.cpp is faster. Each run measures pp512 and tg128, so one
block yields both. Blocks are interleaved: every (model, t) gets its first block
before any gets its second. When a (model, t) has blocks from several nibble commits, only the newest session's
commit counts (`bench/plot.py`), so a ratio never blends old and new code. Qwen2.5-0.5B Q4_0 has 3 blocks at t = 1 and t = 8, the
other models 2 each. The tables give the median block ratio and its range. All 184
reported runs (nibble at commit `39ec442` for the M6 files and `3b702e5` for the Q4_K_M and Q6_K files) started with
load average below 2. The blocks of those six files recorded earlier at `2a0ab2c` stay in `abba.jsonl` but are left
out of the tables (the paragraph above cites only their t = 1 ratios); four of their runs started under load, and
the † mark below is unused only because those blocks are left out.

**Target (tg128 on Qwen2.5-0.5B Q4_0 within 1.5× of llama.cpp): met at t = 8, missed
at t = 1.** At t = 8, the default thread count, llama.cpp ÷ nibble is 1.19× (range
0.99–1.20× over 3 blocks). At t = 1 it is 1.68× (1.57–1.71×): every block is above
1.5×. nibble's single-thread Q4_0 decode is the gap. On pp512 nibble is faster at
t = 1 (0.74×) and slower at t = 8 (1.12×). On the other models nibble's tg128 is
level or faster at both thread counts (0.68–1.04×). Its pp512 is about 2× faster on
Q8_0 and about 2× slower on F16 Qwen at t = 8.

Paired ABBA blocks (llama.cpp ÷ nibble; tok/s are medians of the per-block means):

| model | test | t | blocks | llama.cpp ÷ nibble, median | range | nibble tok/s | llama.cpp tok/s |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_0 | tg128 | 1 | 3 | 1.68× | 1.57–1.71× | 25.3 | 41.9 |
| Qwen2.5-0.5B Q4_0 | tg128 | 8 | 3 | 1.19× | 0.99–1.20× | 88.8 | 106.9 |
| Qwen2.5-0.5B Q4_0 | pp512 | 1 | 3 | 0.74× | 0.68–0.74× | 225.0 | 165.9 |
| Qwen2.5-0.5B Q4_0 | pp512 | 8 | 3 | 1.12× | 1.10–1.14× | 492.6 | 551.0 |
| Qwen2.5-0.5B Q8_0 | tg128 | 1 | 2 | 1.04× | 0.99–1.08× | 19.2 | 20.0 |
| Qwen2.5-0.5B Q8_0 | tg128 | 8 | 2 | 0.86× | 0.74–0.99× | 56.0 | 48.4 |
| Qwen2.5-0.5B Q8_0 | pp512 | 1 | 2 | 0.48× | 0.46–0.51× | 230.9 | 112.0 |
| Qwen2.5-0.5B Q8_0 | pp512 | 8 | 2 | 0.51× | 0.48–0.55× | 499.8 | 256.8 |
| Qwen2.5-0.5B F16 | tg128 | 1 | 2 | 0.86× | 0.84–0.87× | 14.2 | 12.2 |
| Qwen2.5-0.5B F16 | tg128 | 8 | 2 | 0.83× | 0.83–0.84× | 23.3 | 19.4 |
| Qwen2.5-0.5B F16 | pp512 | 1 | 2 | 1.06× | 1.03–1.10× | 95.0 | 100.8 |
| Qwen2.5-0.5B F16 | pp512 | 8 | 2 | 1.93× | 1.89–1.98× | 163.4 | 315.8 |
| Llama-3.2-1B F16 | tg128 | 1 | 2 | 0.68× | 0.64–0.72× | 7.9 | 5.4 |
| Llama-3.2-1B F16 | tg128 | 8 | 2 | 0.73× | 0.67–0.78× | 11.2 | 8.0 |
| Llama-3.2-1B F16 | pp512 | 1 | 2 | 1.05× | 0.99–1.11× | 33.3 | 34.9 |
| Llama-3.2-1B F16 | pp512 | 8 | 2 | 0.93× | 0.85–1.00× | 63.7 | 58.6 |
| TinyLlama-1.1B F16 | tg128 | 1 | 2 | 0.70× | 0.70–0.70× | 8.4 | 5.8 |
| TinyLlama-1.1B F16 | tg128 | 8 | 2 | 0.70× | 0.63–0.78× | 12.9 | 8.9 |
| TinyLlama-1.1B F16 | pp512 | 1 | 2 | 1.02× | 1.01–1.04× | 33.6 | 34.4 |
| TinyLlama-1.1B F16 | pp512 | 8 | 2 | 0.89× | 0.79–0.99× | 65.5 | 57.3 |
| Qwen2.5-0.5B Q4_K_M | tg128 | 1 | 2 | 1.25× | 1.15–1.35× | 23.2 | 28.9 |
| Qwen2.5-0.5B Q4_K_M | tg128 | 8 | 2 | 1.15× | 1.11–1.19× | 73.5 | 84.6 |
| Qwen2.5-0.5B Q4_K_M | pp512 | 1 | 2 | 0.95× | 0.94–0.96× | 106.5 | 101.1 |
| Qwen2.5-0.5B Q4_K_M | pp512 | 8 | 2 | 1.06× | 1.05–1.08× | 265.8 | 282.9 |
| Llama-3.2-1B Q4_K_M | tg128 | 1 | 2 | 1.73× | 1.70–1.77× | 8.8 | 15.3 |
| Llama-3.2-1B Q4_K_M | tg128 | 8 | 2 | 1.25× | 1.24–1.26× | 33.8 | 42.2 |
| Llama-3.2-1B Q4_K_M | pp512 | 1 | 2 | 2.27× | 2.20–2.35× | 28.9 | 65.7 |
| Llama-3.2-1B Q4_K_M | pp512 | 8 | 2 | 2.65× | 2.61–2.68× | 80.1 | 211.7 |
| TinyLlama-1.1B Q4_K_M | tg128 | 1 | 2 | 1.83× | 1.73–1.94× | 10.5 | 19.2 |
| TinyLlama-1.1B Q4_K_M | tg128 | 8 | 2 | 1.27× | 1.24–1.29× | 39.6 | 50.0 |
| TinyLlama-1.1B Q4_K_M | pp512 | 1 | 2 | 2.29× | 2.23–2.36× | 28.6 | 65.6 |
| TinyLlama-1.1B Q4_K_M | pp512 | 8 | 2 | 2.53× | 2.40–2.65× | 78.9 | 199.3 |
| Qwen2.5-0.5B Q6_K | tg128 | 1 | 2 | 1.14× | 1.08–1.20× | 22.4 | 25.4 |
| Qwen2.5-0.5B Q6_K | tg128 | 8 | 2 | 1.07× | 1.07–1.07× | 63.5 | 67.9 |
| Qwen2.5-0.5B Q6_K | pp512 | 1 | 2 | 0.93× | 0.92–0.93× | 147.4 | 136.7 |
| Qwen2.5-0.5B Q6_K | pp512 | 8 | 2 | 1.15× | 1.12–1.18× | 331.8 | 380.0 |
| Llama-3.2-1B Q6_K | tg128 | 1 | 2 | 1.66× | 1.64–1.68× | 7.3 | 12.1 |
| Llama-3.2-1B Q6_K | tg128 | 8 | 2 | 1.24× | 1.14–1.34× | 26.9 | 33.0 |
| Llama-3.2-1B Q6_K | pp512 | 1 | 2 | 2.58× | 2.58–2.59× | 28.4 | 73.4 |
| Llama-3.2-1B Q6_K | pp512 | 8 | 2 | 3.17× | 3.06–3.28× | 76.6 | 242.2 |
| TinyLlama-1.1B Q6_K | tg128 | 1 | 2 | 1.61× | 1.54–1.69× | 8.5 | 13.7 |
| TinyLlama-1.1B Q6_K | tg128 | 8 | 2 | 1.20× | 1.15–1.26× | 30.7 | 36.9 |
| TinyLlama-1.1B Q6_K | pp512 | 1 | 2 | 2.44× | 2.37–2.52× | 28.5 | 69.6 |
| TinyLlama-1.1B Q6_K | pp512 | 8 | 2 | 2.95× | 2.93–2.98× | 75.4 | 222.9 |

Thread sweep, Qwen2.5-0.5B Q4_0, tok/s: single session (2026-10-19 11:57–13:00 UTC, nibble 2ca56ef), used only to choose the default thread count:

| t | nibble tg128 | llama.cpp tg128 | nibble pp512 | llama.cpp pp512 |
|---|---|---|---|---|
| 1 | 19.3 | 27.4 | 143.6 | 93.6 |
| 2 | 27.4 | 47.3 | 216.3 | 149.0 |
| 4 | 39.5 | 41.6 | 272.7 | 189.5 |
| 6 | 36.8 | 43.3 | 243.2 | 221.2 |
| 8 | 40.8 | 53.5 | 290.5 | 231.3 |
| 10 | 30.5 | 37.3 | 322.1 | 189.8 |
| 12 | 31.0 | 40.5 | 321.1 | 260.0 |

† noisy: 1-minute load average > 2 when a run started (for blocks: in any of its runs).

![llama.cpp ÷ nibble ratios](docs/bench/vs-llamacpp.svg)

**Release build vs native build.** The release build (plain x86-64, kernels chosen at run time) runs the same kernel
code as the `-march=native` build, and only the code around the kernels differs. Measured on the machine above with
nibble `5245b34`, ABBA blocks of native, release, release, native on Qwen2.5-0.5B Q4_0 and Llama-3.2-1B Q4_K_M
(3 rounds at t = 1, 8 rounds at t = 8; `bench/results/release-vs-native.jsonl`), the median ratio of native to
release tok/s is 0.99–1.02 for `pp512` and `tg128` at both thread counts (above 1 means the release build is slower),
so the release build is not measurably slower. Single rounds at t = 8 vary much more than that: the first three
Llama-3.2 rounds had native ahead by up to 1.48×, and the next five did not (0.94–1.02). Those five rounds, and the
same five for Qwen, were added after the first three showed that gap, to tell noise from a real difference, so only
the medians mean anything.

**Roofline** (single session, nibble `2ca56ef`, the one the thread sweep comes from). Decode reads every
weight once per token, so `model bytes × tg128 tok/s` is the weight-read bandwidth
it achieves. The GGUF file size stands in for the weight bytes; for TinyLlama that
includes an untied `token_embd` (~131 MB) that decode does not read in full.
`roofline.svg` shows it as a percentage of the `nibble bench --mem` probe: the
highest probe across that session's models at the same thread count. That probe is
a plain streaming sum and does not reach the machine's peak. In that session Q8_0
and F16 Qwen decode slightly exceed it (106% and 107%), so they are memory-bound.
Q4_0 reached 36% there (40.8 tok/s at t = 8). The ABBA blocks measured about 88.8
tok/s for it at t = 8, so that session's figure likely understates how close Q4_0
decode gets to the memory bound.

![weight-read bandwidth](docs/bench/roofline.svg)

**Ladder.** `ladder.svg` shows nibble's best decode tok/s after each M6 step
(`bench/results/m6-*.jsonl`). Each step is a single session and keeps its own thread
counts and load average. All steps except the last used reduced sizes (tg16, labelled under each step) on a
busier machine, so they show the trend, not exact speed-ups. The hand-recorded
thread-pool dispatch timings in `m6-4b-dispatch.jsonl` are not plotted.

![M6 ladder](docs/bench/ladder.svg)

**Default thread count.** With `n_threads = 0` (and no `-t` for `run` and
`chat`) nibble reads `/sys/devices/system/cpu/cpu*/cpu_capacity`. If the
capacities differ (a hybrid CPU), it uses the CPUs above the midpoint of the lowest and
highest capacity (so a prime core or ITMT-favoured cores do not shrink the big tier),
at most `hardware_concurrency`. Otherwise it uses
2/3 of `hardware_concurrency`, which is 8 here: the best nibble tg128 thread count in
the single-session sweep above (t = 4 was within noise of it). WSL2 reports a capacity of 1024 on all 12 CPUs, and a
topology of 6 cores with 2 threads each, which is not the real 2 P + 8 E. So on
this machine the rule always takes the 2/3 fallback. The hybrid branch has not
been measured on native Linux. `nibble bench -t` still defaults to 1.

## Roadmap

Done: M4 Q8_0/Q4_0, sampler, chat · M5 Llama 3.2 and TinyLlama · M6 SIMD
kernels, threading and benchmarks · M7 Q5_0/Q5_1 and the k-quants (Q4_K, Q5_K, Q6_K) with AVX2 kernels.
Next: Phase 2: CUDA backend.

## Documentation and contributing

* [ARCHITECTURE.md](ARCHITECTURE.md): components, data flow, the numerical-fidelity design, testing strategy.
* [CONTRIBUTING.md](CONTRIBUTING.md): build variants, checks (format, lint, types, tests), commit and PR conventions.
* [SECURITY.md](SECURITY.md): reporting vulnerabilities (nibble parses untrusted model files).

## License

MIT; see [LICENSE](LICENSE).
