# Agent Instructions — llama_16GB

Operational reference for agents working on this repo. Read this before changing
configs, compose, or anything on the servers.

## What this project is

Docker-based, OpenAI-compatible `llama-server` (llama.cpp + CUDA) tuned for
**16 GB NVIDIA GPUs**, serving three models:
- **`unsloth/Qwen3.8-27B-GGUF`** — dense 27B, hybrid DeltaNet/attention,
  `UD-IQ3_S` (default) and `UD-Q3_K_XL`;
- **`unsloth/Inkling-2-Mini-GGUF`** — 26B MoE with looped layers, `UD-Q4_K_M`;
- **`unsloth/Qwen4-35B-A3B-GGUF`** — 35B MoE (3B active) + 20B n-gram engram +
  built-in MTP, `UD-Q4_K_XL`, 256K context, experts in host RAM.

**Goal:** run one model at a time on a **single 16 GB VRAM card** for
individual/personal work (coding agents, chat, RAG) and use that card as
efficiently as measured settings allow: 128K context, highest KV precision that
fits, >= 20 tok/s generation, >= 200 tok/s prefill. Router mode is a convenience
for switching presets — it is **not** multi-tenant serving: only one child is
resident at a time (`--models-max 1`).

Forked in structure from `noxgle/llama_6GB`, but the operating model is
**different**: 6 GB boxes run MoE with experts on CPU; Inkling keeps non-looped
experts in host RAM, Qwen4 keeps all routed experts in host RAM with an 8 GiB
GPU cache and streams its engram from disk, while dense Qwen3.8 runs fully in
VRAM. Do not carry over 6 GB assumptions.

Repo status (2026-12-12): production-tuned and pushed to
`github.com/noxgle/llama_16GB`. CI builds `ghcr.io/noxgle/llama-server-16gb`
from llama.cpp `b13186` (CUDA 12.9.2, `GGML_CUDA_ARCH=120a`). Prod `.20` has
all model sets (Qwen3.8 IQ3_S/Q3_K_XL/MTP, Inkling Q4_K_M, DSpark, Qwen4
UD-Q4_K_XL in `models/qwen4/`); the rebuilt dev `.38` only has Qwen4. Hardware
validation is complete — VRAM/throughput numbers in this file are **measured**.
Both hosts run **router mode by default** (container `llama16-router`);
the single-model compose stack is the fallback path, not the default.

Release flow: `master` builds `:latest` + `:sha-<commit>` from the pinned ref;
annotated-style tags named `stable-b<NNNNN>-v1` build the release tag used in
`configs/` and `install-llama.sh`. Bump the pin in the workflow, Dockerfile and
profiles together.

## Project targets (acceptance criteria)

Every serving profile is expected to meet these on the dev box:

| Requirement | Target |
|---|---|
| GPU | 16 GB VRAM class (RTX 5060 Ti 16 GB, ~15,9 GiB usable) |
| Context | **131072 tokens** per slot |
| KV cache | **`q8_0`** for both K and V; mixed `q8_0` K / `q5_1` V or lower types are acceptable as **measured, documented exceptions** when `q8_0/q8_0` cannot fit the target context on 16 GB |
| Generation | **>= 20 tok/s** (measured) |
| Prefill | **>= 200 tok/s** (measured, unique prompts, no prefix-cache reuse) |
| Weight quant | prefer **Q4 or higher** (Q4_K_M, Q4_K_XL); **Q3 is acceptable** (Q3_K_XL, IQ3_S, IQ3_XXS) when Q4 cannot fit the VRAM/throughput budget |

Status (measured 2026-11-25 … 2026-12-12; all numbers measured, not estimated):

| Profile | ctx | KV | gen tok/s | prefill tok/s | quant | Meets targets? |
|---|---|---|---|---|---|---|
| `inkling2-mini` | 131072 | q8_0 | 28,9–35,6 | 248,9–254,8 | Q4_K_M | **YES** |
| `qwen-iq3s-mtp` | 49152 | q8_0 | 51–63 | 878–921 | IQ3_S | ctx < 128K |
| `qwen-q3kxl` | 32768 | q8_0 | 29 | ~907 | Q3_K_XL | ctx < 128K |
| `qwen-iq3s-longctx` | 131072 | q8_0 K / q5_1 V | 13,9 @90K; 21,9 @30K | 697 @90K; 894 @30K | IQ3_S | below gen target; kept by explicit choice |
| `qwen4-35b-a3b-q4k` | 262144 | q8_0/q8_0 | 74 @900-token prompt | 546 @243K | UD-Q4_K_XL | **YES** (with `moe-cache-cpu-share=0.95`) |

Inkling and Qwen4 satisfy all targets. Qwen4 also exceeds the context target
(256K vs 128K) while keeping q8_0 for both K and V. Qwen's 128K preset is an
explicit trade-off accepted by the user: it uses `q8_0` K / `q5_1` V with
`kv-unified = true` (VRAM 15393 MiB) for higher KV fidelity, at the cost of
~1,4 GiB and ~2–5% throughput vs `q4_0/q4_0`. `q8_0` for **both** K and V at 128K
does not fit (measured OOM). Lower KV types remain allowed when the alternative
is not loading at all; every such choice must be justified with measured
VRAM/quality numbers and recorded in the table.
Before changing a profile, check it against this table and update the
"Meets targets?" column with new numbers.

## Hardware and hosts

| Role | Host | Access | GPU | Notes |
|---|---|---|---|---|
| **Dev** | `root@192.168.200.38` | SSH key, passwordless (`BatchMode=yes` OK) | **RTX 5060 Ti 16 GB** (16311 MiB), driver 580.95.05 | LXC on Proxmox, hostname `dev-agents` (rebuilt 2026-12-11); 40 GB RAM, 99 GB disk; router with seven presets incl. Qwen4 |
| **Prod** | `root@192.168.200.20` | SSH key, passwordless (`BatchMode=yes` OK) | **RTX 5060 Ti 16 GB** (16311 MiB), driver 580.95.05 | LXC `prod-llama-16G`, Debian 13 (trixie), 40 GB RAM, 118 GB disk (~4,1 GB free); router `stable-b13186-v1` with seven presets incl. Qwen4 |

Dev box facts (rebuilt 2026-12-11): hostname `dev-agents`, 4 vCPU, 40 GB RAM,
99 GB disk (~27 GB free after models), Docker 29.10.2, `/opt` on
`pve-vm-1004-disk-0`. Only Qwen4 `UD-Q4_K_XL` is on disk — the other six
presets were not re-tested after the rebuild (no old GGUFs on this host).
The dev box was powered off on 2026-12-12; prod `.20` is the active host.

Prod box facts (current, 2026-12-12): 4 vCPU, 40 GB RAM, 118 GB disk (~4,1 GB
free), Docker installed by `install-llama.sh router --with-systemd`, `/opt/llama16`
with Qwen3.8 IQ3_S/Q3_K_XL/MTP, Inkling Q4_K_M, DSpark and Qwen4 UD-Q4_K_XL
(two shards in `models/qwen4/`). Router `llama16-router` on port 8089 with seven
presets. No rollback image on disk by explicit choice — the old `stable-b12811-v1`
was deleted after the `b13186` bump; restoring it requires `docker pull`.

Prod box update (2026-12-11): installed current repo (`368b68a`, later `2277290`),
image `stable-b13186-v1`, 7 router presets incl. `qwen4-35b-a3b-q4k`, and
Qwen4 `UD-Q4_K_XL` weights in `/opt/llama16/models/qwen4/` (36,2 GB).
`llama16-router.service` was updated to the new image tag and `daemon-reload`ed;
the old `stable-b12811-v1` image was deleted (no local rollback, by choice).
~4,2 GB disk free. Reboot verified: systemd units active, container on the new
image, `/health` 200, 7 presets, GPU visible. Smoke after reboot: `inkling2-mini`
39,8 tok/s @13430 MiB, `qwen4-35b-a3b-q4k` reply OK @15010 MiB.

Incident/fix: during the December KV sweep, global `sed` edits accidentally
changed *other* presets in `configs/router.ini` (ctx 131072 -> 1048576,
q8_0 -> q4_0, `spec-draft-n-max` 2 -> 3). This was committed and reached prod,
where Inkling then OOMed on a 1M KV cache. Fixed in `2277290` by restoring
`router.ini` from `c818026` and re-adding only the Qwen4 preset. All seven
preset values were re-verified; prod router restarted and both models smoke-
tested again. Dev `.38` was unreachable at fix time, so its local `router.ini`
still needs the same sync when it returns.

Prod smoke test (2026-11-28, all six presets, short "Reply with OK", /health 200
throughout): `qwen-iq3s-mtp` 68,3 tok/s @14401 MiB; `qwen-q3kxl` 28,9 @13340;
`qwen-iq3s-longctx` 30,3 @15392 (q8_0 K / q5_1 V + kv-unified); `inkling2-mini`
37,1 @13431; `inkling2-mini-balanced` 37,9 @14859; `inkling2-mini-dspark` 26,9
@15798 (draft accepted 23/48 on a short prompt — no gain expected there).

```bash
ssh -o BatchMode=yes root@192.168.200.38 'hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'
# dev-llama-gpu
# NVIDIA GeForce RTX 5060 Ti, 16311 MiB
```

### Legacy stack — removed 2026-11-25

The old **llama_6GB** deployment on the dev box (`/opt/llama`,
`llama-compose.service`, `llama-postboot-restart.service`,
`llama-gpu-watchdog.timer`, container `llama-llama-server-1` on `:b10665`) was
removed on 2026-11-25. Configs, `.env*`, benchmark results and `.git` are
archived on the host:

```
root@192.168.200.38:/root/llama_6gb_removal/opt-llama-state-20261125-0939.tar.gz
# 111 MB, models/ excluded
```

Do not recreate `/opt/llama`. Leftovers from that era, safe to purge (not used
by this project): `llama_hf-cache` docker volume (37.7 GB: Qwen3.6-35B,
Gemma4 26B/E2B) and the `ghcr.io/noxgle/llama-server:*` images (built without
sm_120 kernels).

Install layout for this repo:

| Element | Value |
|---|---|
| Install dir | `/opt/llama16` |
| **Active runtime (default)** | `llama16-router` container: `llama-server` in router mode, `--restart unless-stopped` |
| Router config | `/opt/llama16/configs/router.ini` (presets `qwen-iq3s-mtp`, `qwen-q3kxl`, `qwen-iq3s-longctx`) |
| Compose project | `llama16` (`COMPOSE_PROJECT_NAME`) — **fallback**, stopped while the router is active |
| Port | `8089` (one owner at a time: router **or** compose) |
| Systemd | `llama16-router.service` (default) or `llama16-compose.service` (fallback) + GPU watchdog; install with `--with-systemd` |
| Models | `/opt/llama16/models` (bind-mounted, not an HF cache volume) |

## Model facts (measured, not assumed)

Source: `unsloth/Qwen3.8-27B-GGUF` @ commit `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`.

| Property | Value |
|---|---|
| Arch (GGUF) | `qwen35` |
| Type | **dense 27B** — no MoE, no experts |
| Layers | 64 = 16 × (3 × Gated DeltaNet + 1 × Gated Attention) |
| Attention | 24 Q heads, **4 KV heads**, head_dim 256 |
| Native context | 262 144 |
| Vision | yes (`mmproj-F16.gguf`, `clip.projector_type = qwen3vl_merger`) — **out of scope for v1** |
| MTP | yes, separate file `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, `nextn_predict_layers = 1` |

Exact files and sizes:

| File | Size |
|---|---|
| `Qwen3.8-27B-UD-IQ3_S.gguf` | 12.04 GB (11.21 GiB) |
| `Qwen3.8-27B-UD-Q3_K_XL.gguf` | 13.15 GB (12.25 GiB) |
| `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1.37 GB (1.28 GiB) |
| `mmproj-F16.gguf` | 0.93 GB (0.87 GiB) |

### KV cache math

KV is allocated **only for the 16 full-attention layers** (DeltaNet layers are
recurrent, fixed state ≈ 150 MiB total regardless of context). This is why long
context is cheap on this model — 6 GB/35B assumptions do not apply.

| KV precision | Bytes/token | 32K | 64K | 128K |
|---|---|---|---|---|
| `q8_0` | ~34 KiB | 1.06 GiB | 2.13 GiB | 4.25 GiB |
| `q4_0` | ~18 KiB | 0.56 GiB | 1.13 GiB | 2.25 GiB |

VRAM budget = weights + optional MTP + KV + ~0.15 GiB recurrent state +
~0.9 GiB CUDA context/compute buffers. Usable VRAM is ~15.9 GiB, not 16.

## Supported profiles

Common: `NGLAYERS=999`, `--load-mode mlock`, `--fit off`, `PARALLEL=1`,
`CTX_CHECKPOINTS=8`, `CACHE_RAM=8192`, `REPEAT_PENALTY=1.0`, `--alias qwen3.8-27b`.
`qwen-iq3s-mtp` uses `SPEC_TYPE=draft-mtp,ngram-mod`; the no-MTP profiles use
`SPEC_TYPE=ngram-mod`. All three flags are present in b12811; no rebuild needed.

Single-model compose profiles (fallback path):

| Profile | Quant | MTP | CTX | KV | Measured VRAM |
|---|---|---|---|---|---|
| `inkling-2-mini.env` | Inkling UD-Q4_K_M (MoE) | off | 128K | q8_0 | 13442 MiB |
| `qwen3.8-27b-iq3s-mtp.env` | UD-IQ3_S | `n_max=2` | 48K | q8_0 | 14424 MiB |
| `qwen3.8-27b-q3kxl.env` | UD-Q3_K_XL | off | 32K | q8_0 | ~13340 MiB |
| `qwen3.8-27b-iq3s-longctx.env` | UD-IQ3_S | off | 128K | q4_0 | 13992 MiB |
| `qwen4-35b-a3b-q4k.env` | Qwen4 UD-Q4_K_XL (MoE) | off (built in) | 256K | q8_0/q8_0 | 15133 MiB (`moe-cache-cpu-share=0.95`) |

The compose fallback for longctx still uses `q4_0/q4_0` — compose has no
`kv-unified` mapping yet; the router preset is the tuned one.

**Default deployment = router mode** with seven presets in `configs/router.ini`:
Qwen `qwen-iq3s-mtp` (default), `qwen-q3kxl`, `qwen-iq3s-longctx`,
`qwen4-35b-a3b-q4k` (256K, q8_0/q8_0, MoE cache + CPU share); Inkling
`inkling2-mini` (primary), `inkling2-mini-balanced`, `inkling2-mini-dspark`.
Select with the `model` field of `/v1/chat/completions`; only one preset is
resident at a time. See README → "Router mode (experimental)" for the exact
`docker run` command and the switch-back procedure.

OOM fallbacks for the dense Qwen profiles: 48K → 40K, qwen-q3kxl 32K → 24K. Never
"fix" their OOM by offloading experts — they have none. Inkling is MoE and
offloads experts by design (see below).

### Inkling-2-Mini (second model, added 2026-11-27)

Source `unsloth/Inkling-2-Mini-GGUF` @ `8078d149286eec7193795413b9e0643da6d11fa1`.
`UD-Q4_K_M` = 16 610 544 608 B (15,47 GiB), arch `inkling2_loop`, **MoE**
(26,2B / ~5,4B effective active, 8-of-128 experts, layers 6–17 looped ×3),
native 1M context, optional `mmproj-F16.gguf` (v1 stays text-only).

- **Use `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file` renamed to `.gguf`.**
  The root GGUF uses Unsloth's own layout and mainline llama.cpp rejects it.
  `deploy/download-model.sh --model inkling2` handles repo/pin/rename.
- Build requirement: ≥ b12611 (PR #32704 per-expert NVFP4 scales) and #32807
  (host-expert copy corruption). b12811 includes both.
- Profile `configs/inkling-2-mini.env`; router presets `inkling2-mini` (primary,
  community recipe), `inkling2-mini-balanced`, `inkling2-mini-dspark`.
  `CTX=131072`, `q8_0` KV, `BATCH=1024`/**`UBATCH=256`**, `load-mode none` (mmap),
  `--override-tensor 'blk\.(0|1|2|3|20|21|22|23)\.ffn_.*_exps.*=CPU'` (only
  non-looped experts in RAM; looped experts stay on GPU), `--moe-cache-mib 0`
  (VRAM freed for the larger ubatch), CPU share 0.0, sampling temp 1.0 /
  top-p 1.0 / top-k 0 / min-p 0. Adapted from a community config found online.
- Keep host-tensor op offload **on**. `UBATCH=256` works at 128K q8_0 KV only
  because the MoE cache is off (0 MiB) — with a 1,5 GiB cache the same ubatch
  needs ~13 GiB compute buffer and OOMs. `--no-op-offload` works but is much
  slower for prefill.
- DSpark: works on the b12811 pin (PR #32218 + Inkling draft-state width fix);
  the old b12716 failed every published drafter with
  `joint_proj expected 2816x768, got 5120x768`. Drafter:
  `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` -> `.gguf` (481 MB).
  Optional preset `inkling2-mini-dspark`, `n_max=3`, `gpu-layers-draft=99`.
  Measured: repeated-text gen **40,8 tok/s** (accept 206/276) vs **35,8** without;
  short prompt 33,6 vs 34,0 (no gain); VRAM 15764 vs 14602 MiB. `n_max=2` was
  worse (35,0 on both workloads). No gibberish. Kept optional, not default,
  because of the small short-prompt gain and only ~0,5 GiB VRAM headroom.
  DFlash2 (`draft-dflash2`, PR #33073 in b12811) is another Inkling-only drafter
  (GGUF from `na0x2c6/Inkling-2-Mini-DFlash2-GGUF`, Apache-2.0); not tested here.
  Neither DSpark nor DFlash2 applies to Qwen — Qwen uses `draft-mtp` +
  `ngram-mod` in `qwen-iq3s-mtp`.
- Chat template `reasoning_effort` accepts `none|minimal|low|medium|high|xhigh|max`
  or 0–0.99 (default 0.9). Reasoning has a floor, so keep `max_tokens >= 2048`
  for real answers; 32–64 produces empty `content`.
- `configs/inkling-2-mini.env` and all Inkling router presets set
  `REASONING_BUDGET_MESSAGE=" thinking budget exceeded, answer now."`
  (compose maps it to `LLAMA_ARG_THINK_BUDGET_MESSAGE`; router presets use the
  `reasoning-budget-message` key with two spaces after `=` so the value keeps
  its leading space). It is active with `REASONING_BUDGET=8192` (token cap);
  when the cap is hit, the message is injected before the end-of-thinking tag.
  Measured with a hard math proof (`reasoning_effort=high`, `max_tokens=10000`):
  ~5104 reasoning tokens, finish_reason `stop`, 3370-char answer, budget message
  **not** triggered. 8192 is a ceiling, not a target — it is not too small.
  Empty answers with `max_tokens=32–128` are the client token budget being
  consumed by thinking, not a too-small reasoning budget: set `max_tokens` above
  the reasoning budget (e.g. 12288–16384) for hard tasks.
- Measured on RTX 5060 Ti with the PRIMARY recipe (128K, q8_0, ubatch 256,
  no MoE cache): VRAM **13442 MiB**, RAM free 23/30 GB, prefill **254,8 tok/s**
  on 22K tokens and **248,9 tok/s** on 39,6K tokens, gen **28,9–31,9 tok/s**.
  Repro #32807 clean, health OK. No gen sacrifice was needed. The balanced
  preset (ubatch 128 + 1,5 GiB cache) gives 138 tok/s prefill / 33 tok/s gen /
  14,9 GiB.
  Repro #32807 (repeat sentence ×20) produced no gibberish.
  **Caveat:** even at ~250 tok/s prefill, a full 128K prompt still takes ~7 min;
  the context is allocated and valid, but practical prompts are shorter.
- Batch trade-off measured on this box (selective `-ot`, b12811):

  | ubatch | MoE cache | prefill tok/s | gen tok/s | VRAM |
  |---|---|---|---|---|
  | 256 (primary) | 0 | 249–255 | 29–32 | 13442 MiB |
  | 128 (balanced) | 1536 | 138 | 33 | 14883 MiB |
  | 32 (old baseline) | 1536 | 69 | 33 | 14600 MiB |
  | 256 with cache 1536 | 1536 | OOM at load (~13 GiB compute buffer) | — | — |
  | 1024 | any | OOM at load (~25,7 GiB compute buffer) | — | — |

  The lever is `ubatch` — CPU-offloaded MoE experts are copied per micro-batch.
  Experimental `-cmoe` variants (cache 0–8192, ubatch 32–256) were removed from
  `router.ini` after the selective recipe proved faster and more stable.

- Prefill measured on b12811 (unique prompts, no prefix-cache reuse):

  | preset | prompt tokens | prefill tok/s | gen tok/s | VRAM |
  |---|---|---|---|---|
  | `inkling2-mini` | 219 / 857 / 1682 | 80,4 / 69,1 / 69,5 | 36,5 / 34,6 / 33,3 | ~14620 MiB |
  | `inkling2-mini-dspark` | 231 / 857 / 1682 | 66,4 / 68,5 / 68,9 | 34,3 / 33,7 / 34,8 | ~15780 MiB |
  | `qwen-iq3s-mtp` (Qwen) | 20127 | **898,8** | 53,2 | 14420 MiB |

  DSpark does not slow prefill; it only adds VRAM. b12716 Qwen at ~15K tokens
  was 907 tok/s — no regression from the pin bump.

- Prefill tuning experiments (b12811, Q4_K_M, selective `-ot`):

  | preset | ctx | KV | ubatch | prefill tok/s | gen tok/s | VRAM |
  |---|---|---|---|---|---|---|
  | `inkling2-mini` (primary) | 131072 | q8_0 | 256 | 248,9–254,8 | 28,9–31,9 | 13442 MiB |
  | `inkling2-mini-balanced` | 131072 | q8_0 | 128 | 138,2 | 33,0 | 14883 MiB |
  | `inkling2-mini-dspark` | 131072 | q8_0 | 32 | 66–69 | 34–41 | 15764 MiB |

  The lever is `ubatch`; q4_0 KV / 48K experiments were dropped from
  `router.ini` once the primary reached the same prefill with q8_0/128K.
  No gen sacrifice was needed.


## Repository layout (target)

```
.github/workflows/build.yml     CI → ghcr.io/noxgle/llama-server-16gb
benchmark/                      bench-vram, bench-mtp-sweep, bench-batch, bench-knowledge
configs/                        model profiles (*.env, sourced as bash) + router.ini
deploy/install-llama.sh         single-command provisioning (router by default)
deploy/start-router.sh          idempotent router container start (used by systemd)
deploy/download-model.sh        HF download + GGUF verification
deploy/systemd/                 llama16-router, llama16-compose, llama16-gpu-watchdog
scripts/gpu-watchdog.sh
Dockerfile                      llama-server build (CUDA 12.9, sm_120)
docker-compose.yml              production deployment
llama.sh                        docker run wrapper
sync.sh                         local ↔ /opt/llama16 sync
AGENTS.md                       this file
```

## Commands

```bash
# --- local (repo root) ---
./sync.sh push                 # local → root@192.168.200.38:/opt/llama16
./sync.sh deploy               # push + docker compose down && up -d
./sync.sh health               # HTTP 200 + VRAM + RAM
./sync.sh status               # container + GPU processes
./sync.sh logs                 # tail remote logs
./sync.sh config               # show remote .env

# --- remote: router (default) ---
ssh root@192.168.200.38
curl -s localhost:8089/models              # preset ids + loaded/unloaded status
curl -s localhost:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen-iq3s-mtp","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
# other model values: qwen-q3kxl | qwen-iq3s-longctx; swap via "model" field, no Docker restart
curl -s -X POST localhost:8089/models/unload -H 'Content-Type: application/json' -d '{"model":"qwen-iq3s-mtp"}'
curl -s -X POST localhost:8089/models/load   -H 'Content-Type: application/json' -d '{"model":"qwen-q3kxl"}'
# wait for status "unloaded" before /models/load (else 500 model limit reached)

# --- remote: single-model compose (fallback; stop router first) ---
docker rm -f llama16-router
cd /opt/llama16
cp configs/<profile>.env .env && docker compose up -d

# router (default on dev)
bash /opt/llama16/deploy/start-router.sh          # idempotent start/restart

# single-model docker run wrapper (fallback, dev only)
./llama.sh start q38           # IQ3_S + MTP
./llama.sh start q38-q3kxl     # quality, no MTP
./llama.sh start q38-long      # 128K context
./llama.sh status | stop | logs q38

# --- health / throughput ---
curl -s http://localhost:8089/health
curl -s http://localhost:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Write ~500 chars."}],"max_tokens":500}' \
  | jq '{gen: .timings.predicted_per_second, prefill: .timings.prompt_per_second}'

# --- VRAM peak during a run ---
nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 500

# --- monitoring (--metrics is enabled in start-router.sh, compose and llama.sh) ---
curl -s 'http://localhost:8089/slots?model=qwen-iq3s-mtp' | jq '.[0] | {n_ctx, speculative, n_prompt_tokens}'
curl -s 'http://localhost:8089/metrics?model=qwen-iq3s-mtp' | grep llamacpp | head
# In router mode all GET endpoints need ?model=<preset>; without it: 400.
# POST /slots/{id}?action=save additionally needs --slot-save-path (not enabled).
```

## Deployment gotchas (read before touching servers)

### CUDA 12.8+ and `GGML_CUDA_ARCH=120a` are mandatory

RTX 5060 Ti is Blackwell **sm_120**; llama.cpp needs CUDA ≥ 12.8 and an
`sm_120a` build (CUDA 12.9). Images built on CUDA 12.4 (the 6GB default) either fail to run or fall
back to CPU — the legacy `.38` container restarting on `:b10665` is the proof.
Every build must pass `-DCMAKE_CUDA_ARCHITECTURES=120a` (CI build-arg
`GGML_CUDA_ARCH`; plain `120` also runs, but `120a` enables Blackwell
architecture-specific instructions). Verify after deploy: startup log shows `CUDA0 ... sm_120`
and `nvidia-smi` shows > 11 GiB for the llama process.

### Never use `--gpus all` on Docker 26.1.5

The dev box runs exactly 26.1.5. `--gpus all` triggers CPU-serialized CUDA JIT
after boot (≈1.5 tok/s). Use `deploy.resources.reservations.devices` in compose,
or `--runtime=nvidia` + `NVIDIA_VISIBLE_DEVICES=all` in `llama.sh`.

### No MoE offload flags

For the **dense Qwen profiles** the model has no experts:
`-ot exps=CPU` / `--n-cpu-moe` / `CPUMOE` do not apply and silently produce
nonsense. The Inkling-2-Mini profile below is the exception — it is MoE and
needs those flags. If VRAM is short: lower `CTX`, switch KV to `q4_0`,
or drop MTP. Do not partially offload layers unless a profile explicitly does it
with measured numbers.

The newer MoE cache flags exist in b12811 (`--moe-cache-mib`,
`--moe-cache-cpu-share`) but are equally N/A here: they cache routed experts
that live in host RAM and need `-cmoe` / `-ncmoe` / `-ot exps=CPU`. With a dense
model the cache either disables itself or just wastes VRAM. The draft variants
`--spec-draft-cpu-moe` / `--spec-draft-n-cpu-moe` are also N/A — our MTP head is
dense. Only consider these (plus `scripts/moe-cache-tune.py`) if a real MoE
model is deployed later.

### MTP is a separate GGUF and `-hf` cannot fetch it

`-hf` with files in subdirectories (`MTP/`) fails with
`common_download_get_hf_plan: no GGUF files found` (same upstream quirk as in
llama_6GB). Always download to `/opt/llama16/models` and pass:

```
MODEL_FLAG=-m  MODEL=/models/Qwen3.8-27B-UD-IQ3_S.gguf
DRAFT_FLAG=-md DRAFT_MODEL=/models/mtp-Qwen3.8-27B-Q4_0.gguf
SPEC_TYPE=draft-mtp
GPU_LAYERS_DRAFT=99
```

`-md` is only accepted with `--spec-type draft-mtp` (llama.cpp rejects other
spec types with a draft model).

### `.env` changes require `down` + `up`, not `restart`

`docker compose restart` does not re-read `.env`. Always
`docker compose down && docker compose up -d`.

### `.env` is never committed or synced

`.env` is gitignored and excluded by `sync.sh push`. Changing
`configs/*.env` locally has no effect until copied to `.env` on the host.

### Context checkpoints cost RAM, and MTP used to multiply it

Hybrid recurrent models keep checkpoints at a fixed ≈150 MiB. Older builds grew
them by 4 KiB/token with MTP (upstream #30502, fixed by #30514). Keep
`CTX_CHECKPOINTS=4` (max 8) and inspect `created context checkpoint` lines
after changing MTP settings.

### `--cache-reuse` is probably a no-op here

Expect `not supported by this context` / full prompt reprocessing on hybrid
recurrent models. Harmless, but do not tune it. `--cache-ram` is still useful
and counts against the 30 GB host RAM budget, not VRAM.

### RAM budget on the dev box is 30 GB total

`--load-mode mlock` pins the 12–13 GB model in RAM; add `CACHE_RAM=8192`
(Qwen profiles; Inkling uses 4096), checkpoints and page cache. Do not raise `CACHE_RAM` or `CTX_CHECKPOINTS`
without checking `free -g` on the host afterwards.

### Qwen3.8 thinking control

Default `reasoning_effort=xhigh`. Set it per deployment via a single JSON:

```
--chat-template-kwargs '{"preserve_thinking": false, "reasoning_effort": "medium"}'
```

Values: `xhigh` (default), `medium`, `low`. Empty Qwen responses are usually a
reasoning-budget issue — raise `max_tokens` or lower `reasoning_effort`, do not
disable thinking globally for coding profiles.

### Do not deploy `:latest`

`:latest` tracks untested upstream master. Pin `stable-b<tag>-v1` images; keep
the previous tag on disk for rollback.

### Monitoring endpoints

`--metrics` is passed by `deploy/start-router.sh` (inherited by child instances),
by `docker-compose.yml` and by `llama.sh`. `GET /metrics` and `GET /slots` work;
in router mode they require `?model=<preset id>` (otherwise 400). Before this
change `/metrics?model=...` returned 501. Useful counters:
`llamacpp:spec_decode_num_draft_tokens_total` and
`llamacpp:spec_decode_num_accepted_tokens_total` (draft acceptance over time).
Router CLI flags are baked into the container at creation: `docker restart`
keeps the old args, so after editing `start-router.sh` use
`docker rm -f llama16-router && bash deploy/start-router.sh` (or `sync.sh push`
followed by that pair). Preset changes in `router.ini` only need a restart or
`GET /models?reload=1`.

### Router mode is the default (2026-11-25)

`configs/router.ini` + README → "Router mode (experimental)". The dev box
runs this by default: one `llama-server` without `-m`, container `llama16-router`,
started with `--models-preset /router.ini --models-max 1
--models-memory-margin 512`; child processes load/unload presets on demand
(`model` field in POST, `POST /models/{load,unload}`). Verified with
`qwen-iq3s-mtp`, `qwen-q3kxl`, `qwen-iq3s-longctx`: all answered, VRAM 14400/13340/13984 MiB, gen 63/29/30
tok/s, cold switch ~41 s, no Docker restart. Only one model fits in 16 GB.
Wait for status `unloaded` before `/models/load` (else 500 "model limit
reached"). Compose / `.env` / `llama.sh` are the single-model fallback; do not
run compose while the router owns port 8089. No systemd units are installed on
the dev box; `--restart unless-stopped` is what keeps the router up across
Docker restarts.

## Configuration conventions

- `configs/*.env` files are **sourced as bash** by `llama.sh`. Keep `KEY=value`,
  no spaces around `=`, double-quote any value with spaces.
- One profile = one complete `.env`. Do not introduce shared defaults that only
  exist in compose.
- Model paths in profiles are **container paths** (`/models/...`), never host
  paths.
- Compose passes optional values through empty-filtered args; new flags must be
  added as `${VAR:-}` and filtered, otherwise llama.cpp rejects empty argv
  elements.
- Keep `--fit off`. `--fit on` silently rewrites context/offload and makes
  benchmark numbers non-reproducible (use it only for first-run sizing, then
  hardcode results).

## Benchmarking and tuning protocol

1. Never benchmark on a box where `nvidia-smi` shows another llama process.
2. Abort if VRAM < 8 GiB or the log contains `ggml_cuda_init: failed` (CPU fallback).
3. Measure in this order: ctx sweep (16K→128K) → MTP sweep (`n_max` 0–4) →
   batch sweep (`BATCH`/`UBATCH`) → prefill → soak (≥30 min, watch VRAM/RSS).
4. Record: gen tok/s, prefill tok/s, TTFT, VRAM peak, RAM peak, draft acceptance
   (`n_draft`/`n_accept` from `/metrics` or timings), and the exact image tag.
5. Store raw runs in `benchmark/` and update the table in `README.md` only with
   measured numbers. Mark estimates as such.

Expected order of magnitude on 448 GB/s: ~25–30 tok/s without MTP, ~35–45 with
MTP. Treat as a hypothesis, not a baseline.

### Measured context range on RTX 5060 Ti 16 GB (measured, not estimated)

Default profile (IQ3_S + MTP n_max=2, q8_0 KV) — see `benchmark/vram-20261125-112709.csv`
(sampled with 250 ms interval):

| ctx | gen tok/s | prefill tok/s | TTFT | VRAM used after |
|---|---|---|---|---|
| 16384 | 59.0 | 921.1 | 8.3 s | 13040 MiB |
| 32768 | 56.5 | 906.3 | 16.9 s | 13728 MiB |
| 49152 | 51.1 | 877.0 | 26.1 s | 14424 MiB |
| 65536 | 48.3 | 843.2 | 36.2 s | 15110 MiB |

- 64K near-full prefill (≈39K tokens, a custom curl probe at 90% of the context): prefill 819.7
  tok/s, gen 38.1 tok/s, VRAM 15112 MiB — fits, but leaves ~1.9 GiB headroom.
- 128K + MTP on Qwen: with the draft head on GPU it loads at ~15616 MiB and
  OOMs during long prefill; with draft on CPU + q4_0 draft KV it fits (~14330 MiB)
  but is slower (90K gen 14,1 vs 14,7; 30K gen 20,7 vs 22,4). MTP stays off in
  longctx; use it only in the 48K `qwen-iq3s-mtp` preset.
- MTP is worth it here: gen ≈ 51 tok/s at 48K vs ≈ 25–30 without (hypothesis).
- 128K qwen-iq3s-longctx evolution on b12811 (90K unique prompt):
  q4_0/q4_0 → 704 tok/s prefill, 12,5 tok/s gen, 13984 MiB;
  + `kv-unified` → 701 / 14,7, 13985 MiB (+~10% gen, same VRAM);
  current `q8_0` K / `q5_1` V → 697 / 13,9, 15393 MiB. All fit on 16 GB.
- KV quality check (2026-11-25, IQ3_S, no MTP, temp 0): q4_0 vs q8_0 at the
  same context gave 7/8 PASS on `bench-knowledge.sh` for both (the single FAIL
  is a fixture issue: expected `du`, model used `find`), 5/8 answers
  byte-identical. 3-needle recall at 96K / 71540 tokens: all 3 needles found
  by both, identical output. No observable quality difference. The 128K preset
  nevertheless uses `q8_0` K / `q5_1` V by explicit choice for max fidelity.
- `q8_0` for **both** K and V at 128K (b12716) did not load: compute pp buffers
  (~740 MiB) could not be allocated; max tested was 96K. On b12811 the hybrid
  `q8_0` K / `q5_1` V pair fits at 128K (15393 MiB).

- Pin bump b12811 → b12923 (measured 2026-12-02 on dev `.38`, router preset
  `qwen-iq3s-longctx`, three identical unique 120,503/120,475/120,477-token
  prompts per tag, no prefix-cache reuse): `stable-b12811-v1` prefill
  **625,7** tok/s, gen **11,6**, VRAM peak 15406 MiB, RSS 9443 MB;
  `stable-b12923-v1` prefill **626,5**, gen **11,7**, VRAM peak 15406 MiB,
  RSS 9447 MB. Difference inside noise — no regression, new pin kept.
  Raw runs: `benchmark/longctx-b12811-20261202-105345/` and
  `benchmark/longctx-b12923-20261202-113521/`. 120K prompts were used instead
  of 90K so the gen number here is lower than the 13,9 tok/s @90K above.

- **MTP + 128K q8_0/q5_1 — tested and REJECTED (2026-12-02, dev `.38`, b12923).**
  The router measured the main model alone at 15223 MiB with 15556 MiB free,
  leaving <400 MiB for the 775 MiB MTP draft. Draft-only flags
  (`spec-draft-type-k/v=q4_0`, `spec-draft-n-ubatch=128/64`, `ubatch-size=128`)
  all OOMed at load (`allocating 774.71 MiB ... cudaMalloc failed`). A config
  that did load needed 16 dense FFN layers on CPU (gen 9,6 tok/s short) or
  8 FFN layers plus both draft embeddings on CPU
  (`n-cpu-ffn=8`, `spec-draft-override-tensor=token_embd.weight=CPU,output.weight=CPU`,
  `spec-draft-n-ubatch=32`, `batch-size=128`, `ubatch-size=32`): **gen 10,2 tok/s
  @120,5K, prefill 147,3 tok/s, acceptance 0,94, VRAM 15784 MiB** — worse than
  the 11,7/626,5 baseline. `spec-draft-n-max=3` was worse still (11,0 tok/s
  short, acceptance 0,83). Draft on CPU was already measured earlier
  (14,1 vs 14,7 @90K). Conclusion: on this card MTP and q8_0/q5_1 at 128K are
  mutually exclusive — keep `qwen-iq3s-longctx` unchanged. The experimental
  preset was removed again. Raw runs: `benchmark/longctx-mtp-a-*`,
  `benchmark/longctx-mtp-c8-*`.

### Qwen4-35B-A3B UD-Q4_K_M (added 2026-12-11, dev `.38`)

New third model, tested on the new dev box `dev-agents` (RTX 5060 Ti 16 GB,
40 GB RAM, 99 GB disk) with the `stable-b13186-v1` image. Qwen4 needs mainline
llama.cpp >= PR #33626 (merged 3 XII), hence the pin bump from `b12923`.

Download: `unsloth/Qwen4-35B-A3B-GGUF` @ `3260a77d6f04ad2a5b227b1915b6a1d148140fad`,
`UD-Q4_K_M` in two shards (23,66 + 11,52 GB = 35,2 GB) into
`/opt/llama16/models/qwen4/`. The second shard is the 11,5 GB per-layer token
embedding (engram, tensor `per_layer_token_embd.weight`), read on demand from
disk; routed experts are kept in host RAM (`exps=CPU`) with an 8 GiB GPU MoE
cache. Only Qwen4 weights were downloaded on this dev box — the other six
presets were NOT regression-tested (no old GGUFs on disk).

Router preset `qwen4-35b-a3b-q4k`: `ctx-size=131072`, `load-mode=mmap`,
`lazy-mode=on`, `override-tensor=per_layer_token_embd=CPU,exps=CPU`,
`moe-cache-mib=8192`, `spec-type=none`, sampling temp 1.0 / top-p 0,95 /
top-k 20 / min-p 0 / presence-penalty 0.

Measured (3 unique prompts per config, no prefix-cache reuse, needle ZEBRA-7781
recalled in 3/3 at both context sizes):

| Config | prompt_n | Prefill | Gen | VRAM peak | MTP accept |
|---|---|---|---|---|---|
| 32K ctx, MTP on | 11496 | 358,0 tok/s | 49,1 tok/s | 12635 MiB | 0,862 |
| 128K ctx, MTP on | 120496 | 372,3 | 48,3 | 15318 MiB | 0,806 |
| 128K ctx, **MTP off** | 11496 | **401,4** | **58,2** | 14583 MiB | — |
| 128K ctx, MTP off, `moe-cache-mib=0` | 11496 | 236,5 | 30,7 | 6391 MiB | — |

Conclusions: **all targets met** (128K context, Q4 quant, gen 58,2 >> 20,
prefill 401 >> 200, VRAM <= 15,4 GiB, RAM ~3 GB used / 38 GB free). MTP is
**harmful** here (49,1 vs 58,2 tok/s despite ~0,8 acceptance) — draft overhead
with CPU-resident experts exceeds the gain; kept off. The MoE cache is worth
~2x gen (58,2 vs 30,7). Raw runs: `benchmark/qwen4-cache8192-*`,
`benchmark/qwen4-ctx128k-*`, `benchmark/qwen4-nomtp-*`, `benchmark/qwen4-cache0-*` on `.38`.

#### KV precision / maximum context sweep (2026-12-11, dev `.38`, MTP off)

Qwen4 has 10 sparse-attention layers with 2 KV heads of head_dim 256; KV grows
linearly with context. Starting from `q8_0/q8_0` we measured:

| Context / KV / MoE cache | Result | VRAM peak | Notes |
|---|---|---|---|
| 128K `f16/f16`, cache 8192 | OK | 14583 MiB | earlier baseline, gen 58,2 @11,5K |
| 128K `q8_0/q8_0`, cache 8192 | OK | 13156 MiB | prefill 354,5, gen 45,8 (2 runs), needle 2/2 |
| **256K `q8_0/q8_0`, cache 8192 — FINAL** | **OK** | **15165 MiB** | prefill 296,5 @243K, gen 33,4, needle 1/1 |
| 512K `q8_0/q8_0`, cache 5120 | OOM | — | compute pp buffers, 15808 MiB needed / 15689 free |
| 512K `q8_0/q8_0`, cache 3072 | OK | 14035 MiB | needle found; full 486K prefill >30 min |
| 1M `q8_0/q8_0`, cache 0 | OOM | — | KV buffer 2720 MiB could not allocate |
| 1M `q4_0/q4_0`, cache 4096 | OOM | — | compute pp buffers 2664 MiB |
| 1M `q4_0/q4_0`, cache 0 | OK | 12467 MiB | gen ~30 at short prompt; prefill ~1M/250 = 65 min |

Conclusion: maximum context with `q8_0/q8_0` is **512K** (with a reduced 3 GiB
MoE cache); the native 1M window needs `q4_0` KV **and** `moe-cache-mib=0`.
The preset was left at **256K / q8_0 / q8_0 / cache 8192** as the best balance —
2x the previous context, full MoE cache (gen ~56 at short prompts), 15,2 GiB
VRAM. Raw runs: `benchmark/qwen4-q8-128k-*`, `qwen4-q8-256k-*`,
`qwen4-q8-512k-*`, `qwen4-q8-512k-c3072-*`, `qwen4-q8-512k-retry-*` on `.38`.

#### UD-Q4_K_XL vs UD-Q4_K_M (2026-12-11, same 256K/q8_0/q8_0/cache-8192 preset)

Q4_K_M was deleted from the dev box to free disk; Q4_K_XL
(24,72 + 11,52 GB = 36,24 GB, same HF pin `3260a77d`) was downloaded in its
place. The identical engram shard (IQ4_NL, 11,5 GB) and Q5_K MTP head mean no
config change except the model path. With MTP off, 243K unique prompt:

| Quant | Prefill | Gen | VRAM peak | RAM after | Needle |
|---|---|---|---|---|---|
| UD-Q4_K_M | 296,5 tok/s | 33,4 tok/s | 15165 MiB | ~38 GB avail | found |
| **UD-Q4_K_XL (final)** | **337,3** | **41,6** | **15053 MiB** | ~35 GB avail | found |

Short prompt (warm): 61,9 tok/s. No OOM at 256K with the full 8 GiB MoE cache,
so no cache reduction was needed. Q4_K_XL is kept as the final quant — it is
both faster and slightly more VRAM-efficient here. Rollback requires
re-downloading Q4_K_M from HF. Raw run: `benchmark/qwen4-xl-256k-*` on `.38`.

#### Prefill tuning for Qwen4-35B-A3B UD-Q4_K_XL (2026-12-11, dev `.38`, 256K/q8_0/q8_0/cache-8192/MTP off)

Same 243K-token unique prompt with the ZEBRA-7781 needle on every variant:

| Variant | Prefill | Gen | VRAM peak | Result |
|---|---|---|---|---|
| baseline `batch=1024`, `ubatch=512` | 280,6 tok/s | 33,5 | 15044 MiB | needle found |
| **`batch=2048`, `ubatch=1024`** | **546,3** | **40,1** | **15194 MiB** | **best, ~1,95x prefill, needle found** |
| same + `kv-unified=true` | 540,9 | 34,8 | 15195 MiB | no gain |
| `ubatch=2048` | — | — | 15417 MiB | `Compute error` during long prefill |
| `batch=2048`, `ubatch=1024`, cache 9216 | — | — | — | OOM on compute pp buffers |
| `ubatch=256`, cache 12288 | — | — | — | OOM on MoE cache buffer |

Final preset: `batch-size=2048`, `ubatch-size=1024`, `moe-cache-mib=8192`,
no `kv-unified` — applied to both `configs/router.ini` and
`configs/qwen4-35b-a3b-q4k.env`. Prompt cache works in practice: a short
follow-up after a 243K request had `prompt_n=4` and answered in ~2 s.
Raw runs: `benchmark/qwen4-pref-base-*`, `qwen4-pref-ub1024-*`,
`qwen4-pref-ub1024-kvu-*`, `qwen4-pref-ub2048-*` on `.38`.
Deployed to prod `.20` 2026-12-11 (`git pull` to `dba09a9`, router restarted):
same 243K prompt reached prefill **474,7** tok/s, gen 32,3, VRAM 15186 MiB,
needle found. Raw run: `benchmark/qwen4-prod-pref-20261211-151732/` on `.20`.
Also tested `batch-size=3072` (ubatch still 1024) on dev `.38`: prefill
**535,7** tok/s vs 546,3 at 2048, gen 37,7, VRAM 15195 MiB, needle found —
slightly worse, so the preset was rolled back to `batch-size=2048`. Raw run:
`benchmark/qwen4-batch3072-20261211-154235/` on `.38`.

#### RAM-oriented options tested (2026-12-12, dev `.38`, same 256K/q8_0/q8_0/2048/1024/cache-8192 preset)

| Variant | Prefill @243K | Gen | VRAM peak | Verdict |
|---|---|---|---|---|
| baseline | 546,3 tok/s | 40,1 | 15194 MiB | reference |
| `moe-cache-cpu-share=0.5` | 548,9 | 39,1 | 15201 MiB | no gain |
| `moe-cache-cpu-share=0.95` | 548,4 | 45,0 | 15201 MiB | no prefill gain, but see generation A/B below |
| `ctx-checkpoints=24` | 565,6 (first), 474,9 / 475,4 (two repeats) | 34–39 | 15187–15195 MiB | not reproducible — variance |
| `cache-ram=32768` | 543,9 | 38,4 | 15195 MiB | no cold-prefill gain |

All *prefill* variants were rolled back. The only reliable prefill benefit is the **prompt cache**: the
same 243K prompt resent immediately after a cold run returned in 1,5–2,8 s
with `cached_tokens=243171` / `prompt_n=4`, and this works with the default
`cache-ram=8192` — no need for 32 GiB. llama.cpp docs confirm
`--moe-cache-cpu-share` only helps when host experts are read faster than they
can be uploaded; it made no difference to prefill, but see the controlled
generation A/B below. Conclusion: with lots of free RAM there is no further
prefill gain — the remaining bottleneck is CPU expert compute on 4 vCPU. Raw runs: `benchmark/qwen4-share05-*`, `qwen4-share95-*`,
`qwen4-ctxcp24-*`, `qwen4-cacheram32-*`, `qwen4-finalcheck-*` on `.38`.

Controlled generation A/B (2026-12-12, dev `.38`, 900-token prompt, same
256K/q8_0/q8_0/2048/1024/cache-8192 preset, 1 warm-up + 3 measured runs):

| `moe-cache-cpu-share` | Median gen | Three runs | VRAM |
|---|---|---|---|
| 0 (default) | 65,33 tok/s | 63,21 / 65,33 / 68,03 | 15125 MiB |
| **0,95 (adopted)** | **74,04 tok/s** | 71,31 / 74,04 / 74,71 | 15133 MiB |

+13,3% generation, all three 0,95 runs above all three 0 runs — reproducible,
not noise. llama.cpp docs explain it: for small decode batches, 95% of MoE
cache misses are computed on the CPU instead of being uploaded over PCIe.
Applied to `configs/router.ini` and `configs/qwen4-35b-a3b-q4k.env`; no VRAM
cost. Raw runs: `benchmark/gen-share0-*`, `benchmark/gen-share095-*` on `.38`.
Deployed to prod `.20` (2026-12-12, `git pull` to `5c81e3a`, router restarted):
three 900-token runs gave **74,03** tok/s median (74,69 / 73,90 / 74,03),
VRAM 15133 MiB. Raw run: `benchmark/gen-prod-share095-20261212-094311/` on `.20`.
- Tuning from forum/field measurements (2026-11-25, source:
  https://github.com/joanmedina/qwen3-llama-cpp-inference-tuning, reproducible
  data for the same model, different hardware — relative effects transfer):
  - `draft-mtp,ngram-mod` + `n_max=2` + `repeat-penalty 1.0` is now the default.
    Measured on our box on a copy/edit workload: gen **282.6 / 308.5 tok/s**
    (draft accepted 1155/1158 and 1165/1206) vs **63.3 / 63.1 tok/s** with
    MTP only — ~4.6–4.9x on repeated text. Reasoning gains nothing (as expected).
  - `CACHE_RAM=8192` + `CTX_CHECKPOINTS=8` replace 4096/4 (the field report's
    failure configuration). On a 39K-chat return test both settings had the
    same result (39065 cached tokens, ~2 s), so the benefit is for 65K+ chats
    and 128K profiles — not yet measured here. 30 GB host RAM has 28 GB free
    after the change.
  - A/B harness: `benchmark/tune-ab.sh` measures the current `qwen-iq3s-mtp`
    preset (the old baseline preset was removed from `router.ini`).

## Upstream issues to watch

| Issue | Impact |
|---|---|
| #30502 / #30514 | MTP checkpoint RAM blowup — verify fix present in pinned tag |
| #31302 | MTP + mmproj graph reallocation after an image (vision, v2) |
| #32475 / #32560 | MTP on multi-GPU / HIP — not applicable to single CUDA |
| `qwen35` CPU backend loops | never fall back to CPU; abort benchmarks instead |

## Constraints for agents

- `deploy/install-llama.sh` is the shared provisioning script. Do not edit it
  for local experiments; config changes belong in `configs/*.env` /
  `configs/router.ini`. It defaults to router mode; `q38`, `q38-q3kxl` and
  `q38-long` remain the single-model fallback. Both modes are systemd-aware
  and the two runtime units conflict with each other.
- Never commit `models/`, `.env`, `*.gguf`, or benchmark binaries.
- Never recreate `/opt/llama` on the dev box; the legacy 6 GB stack is removed
  and archived (see Hardware and hosts).
- Do not raise `NGLAYERS` above the model's layer count or add MoE flags.
- Do not use `--gpus all`, `docker compose restart` after `.env` edits, or
  `:latest` images. Do not start compose while the router is running — both
  want port 8089.
- Report changes with: profile touched, measured VRAM/RAM, gen/prefill tok/s,
  and rollback image tag.

## TODO

- [x] Validate 48K / 32K / 128K contexts on the 5060 Ti; record real VRAM peaks
      (measured 2026-11-25; see "Measured context range" above).
- [x] Validate 128K on the 5060 Ti with the qwen-iq3s-longctx profile; confirm it fits
      (measured 2026-11-25: fits, VRAM after ≈13992 MiB, prefill ≈881 tok/s).
      Note: without MTP gen ≈ 19 tok/s; quality comparison open (TODO above).
- [ ] Confirm whether `UD-Q3_K_XL` fits 32K and whether it beats `IQ3_S` on the
      knowledge suite (quality vs context trade-off).
- [x] Sweep `SPEC_DRAFT_N_MAX` 0–4; pick per-profile default (run
      `benchmark/bench-mtp-sweep.sh`; CSVs in `benchmark/mtp-sweep-*.csv`).
- [x] Sweep `BATCH`/`UBATCH` — best is `batch=2048`/`ubatch=1024` (~546 tok/s at
      243K); `ubatch=2048` errors out and `batch=3072` gives no gain (2026-12-11/12).
- [ ] Measure prefill/return-to-chat at 65K–128K with Inkling (only ~4K tokens
      measured so far — prefill is ~15 tok/s on this 4-vCPU box).
- [ ] Verify `--cache-reuse` behaviour in logs on `qwen35`.
- [ ] Vision profile (mmproj) — deferred to v2, needs #31302 resolved.
- [x] Make `deploy/install-llama.sh`, `deploy/start-router.sh`,
      `deploy/systemd/llama16-router.service` and the GPU watchdog router-aware
      (verified 2026-11-25: helper idempotent, watchdog ignores router idle
      and unload transitions).
- [ ] Map `kv-unified` into compose so the single-model longctx fallback can
      match the router preset (`q8_0` K / `q5_1` V).
- [ ] Optional: test DFlash2 on Inkling (Inkling-only, not started).
- [x] Prod host `.20` provisioned with seven presets and Qwen4; see scope table.
- [x] Qwen4-35B-A3B added, tuned and deployed on both hosts (2026-12-11/12).
- [x] `moe-cache-cpu-share=0.95` A/B: +13% generation (65 → 74 tok/s @900 tokens).
