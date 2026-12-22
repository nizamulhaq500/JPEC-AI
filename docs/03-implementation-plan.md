# 03 — Architecture & System Design

*Filename kept as `03-implementation-plan.md` to preserve existing links. This document replaces
the earlier 14-phase build plan with the architecture of the codec that actually exists in this
repository, plus an explicit record of what was left out and why.*

**Goal:** a clean, verifiable, end-to-end JPEG AI–class neural image codec whose rates come
from real entropy-coded bytes, whose design decisions match the paper where practical, and
whose remaining gaps are documented rather than hidden.

---

## 1. System Overview

```text
  RGB [N, 3, H, W]
        │
        ▼  BT.709 full-range + reflect pad to /64  (colour.py, layers.py)
   ┌────┴──────────────────────┐
   │ x_Y  [N, 1, Ḣ, Ẇ]         │ x_UV [N, 2, Ḣ/c_v, Ẇ/c_h]  (+ downsampled x_Y)
   ▼                           ▼
  g_a_y (4× stride-2)         g_a_uv (3× stride-2 at 4:2:0, 4× at 4:4:4)
   │ y_Y  [C_y, Ḣ/16, Ẇ/16]    │ y_UV [C_uv, Ḣ/16, Ẇ/16]     (same spatial grid!)
   ▼                           ▼
  branch_y                    branch_uv
   ├─ h_a → z → FactorisedPrior (rANS stream z)       ├─ h_a → z_uv → FactorisedPrior (rANS stream z_uv)
   ├─ h_s(ẑ) → p̈  (pre-shuffle [4·C_y, /32])          ├─ h_s(ẑ_uv) → p̈_uv
   ├─ h_scale(ẑ) → Iσ ∈ [0, 3967] (7 frac bits)       ├─ h_scale(ẑ_uv) → Iσ_uv ∈ [0, 3967]
   ├─ 4-stage MCM coset loop (luma only)              └─ gain unit (offset o, multiplier m)
   ├─ gain unit (offset o = vector + Δβ + q_offset)
   └─ shared 32-level GaussianConditional (rANS stream y / y_uv, integer row = ceil(Iσ' / 128))
        │                           │
        ▼                           ▼
  [optional RVS / LSBS]       [optional RVS / LSBS]
        │                           │
        ▼                           ▼
  g_s_y(ŷ_Y) ──(eq. 3 concat)──► g_s_uv(concat(ŷ_UV, ŷ_Y))
        │                           │
        └──────► [optional LEF / ICCI / EFE] ──► YCbCr→RGB + unpad + clamp[0, 1]
```

Every coded bitstream is stored via `jpegai/codestream/container.py` in a lossless `.jpegai`
wrapper (magic `JPAI`, version byte, JSON header, raw concatenated rANS substreams, optional
narrowed `q_residual` bytes). Decoding with `luma_only=True` reads only the luma prefix and
skips both chroma entropy decoding and `g_s_uv`.

---

## 2. Two Width Tiers

Both tiers share identical code; only YAML config values differ (`jpegai/config/`).

| Parameter | `tierA.yaml` (dev / CPU) | `full.yaml` (JPEG AI widths) | Notes |
|---|---:|---:|---|
| `primary_latent` (`C_y`) | 96 | **160** | Must be divisible by 32 (MCM `chs2group`) |
| `secondary_latent` (`C_uv`) | 48 | **96** | |
| `hyper_latent` | 96 | **160** | Channel-preserving hyper autoencoder |
| `hyper_secondary_latent` | 48 | **96** | |
| `pred_primary_preshuffle` | 384 | **640** | `4 × C_y` for 2× pixel shuffle |
| `pred_secondary_preshuffle` | 192 | **384** | `4 × C_uv` |
| `secondary_synthesis_in` | 144 | **256** | Paper eq. (3): `C_uv + C_y` |
| `analysis_width` | `[96, 128, 128, 96]` | `[128, 160, 192, 160]` | |
| `synthesis_width` | `[96, 128, 128, 96]` | `[160, 192, 160, 128]` | |
| Latent / hyper stride | `/16` / `/64` | `/16` / `/64` | Structural — do not change |
| `sigma_quant_level` / `precision` | `32` / `7` | `32` / `7` | `max_index = (32 - 1) * 128 - 1 = 3967` |
| `beta_range` | `[-1069, 702]` | `[-1069, 702]` | 12-bit signed header field |

`python -m jpegai.config --config tierA` (or `--config full`) prints the merged config and
verifies 17 architectural invariants across both tiers.

**Why `full` is required for real benchmarks:** `tierA`'s 96 channels over 16×16×3 = 768 input
values (8:1) cap reconstruction around **32.30 dB** even with quantisation disabled (linear block
PCA bound: 30.91 dB). Moving to `full` (160/96, linear bound 35.02 dB) bought **+2.12 dB** at
matched 1.34 bpp ([docs/07 §5.2–5.3](07-training-runbook.md)).

---

## 3. Model Registry & Complexity

All model kinds are built via `jpegai.models.build_any_model(cfg, kind, tools=...)` and stored
in checkpoint `meta["model"]`:

| `kind` | Description | Params (`tierA`) | Decoder kMAC/pxl (`tierA`) |
|---|---|---:|---:|
| `scale` | Single-branch RGB scale hyperprior | — | — |
| `mean-scale` | Single-branch RGB mean-scale hyperprior | 3,751,627 | 111.6 |
| `twobranch` | Two-branch YCbCr, fused deconv `h_s` | 4,903,491 | 132.4 |
| `twobranch-fused` | Two-branch, fused `conv_shuffle` hyper decoder | 4,700,451 | 129.2 |
| `twobranch-split` | Two-branch, split `h_s` + `h_scale` + integer `Iσ` | 4,575,603 | 128.9 |
| `twobranch-mcm1` | Split-hyper + 4 context nets, 1-stage schedule | 5,239,923 | 129.5 |
| `twobranch-mcm2` | Split-hyper + 4 context nets, 2-stage checkerboard | 5,498,355 | 129.8 |
| `twobranch-mcm` | Split-hyper + 4-stage MCM (fixed-rate default) | 5,627,571 | 129.9 |
| `twobranch-vr` | Split-hyper + per-branch gain unit (+144 params at `tierA`) | 4,575,747 | 128.9 |
| `twobranch-vr-mcm` | **Headline codec:** 4-stage MCM + gain unit (`p8_vr_mcm_IV`) | 5,627,715 | 129.9 |

At `full` width, `twobranch-vr-mcm` (`p8_vr_mcm_IV`) runs at roughly **325 kMAC/pxl** on the
decoder side (compared with JPEG AI's 8 / 28 / 215 kMAC/pxl for SOP / BOP / HOP).

Existing kind names are treated as on-disk format identifiers and are never redefined, so old
checkpoints remain loadable or fail explicitly instead of silently misinterpreting weights.

---

## 4. Core Subsystems

### 4.1 Colour Pipeline (`jpegai/models/colour.py`)
- Textbook **BT.709** full-range RGB ↔ YCbCr conversion (avoiding the two typos printed in
  eq. (4) of the paper).
- Internal chroma formats `444`, `422` (anisotropic `(2, 1)` stride), and `420` all build, code,
  and round-trip cleanly. Ceiling rounding handles odd input dimensions; codec padding rounds
  inputs to multiples of `64` and crops back on output.
- Distortion is always computed on **unpadded RGB output** so reflect-padded borders never steal
  rate and the chroma upsampler stays inside the autograd graph.

### 4.2 Entropy Model & Integer `σ` Codebook (`entropy.py`, `cdf.py`, `hyper.py`)
- **Hyper-latent (`z` / `z_uv`):** Non-parametric `FactorizedPrior` using a monotonic MLP
  density, quantised with `precision = 16`, coded with `compressai`'s rANS coder. Table extent
  is read directly from the density (`_density_extent`) rather than lagging `quantiles`, and
  upper tail mass is sampled at each channel's real boundary `pmf_length[k] - 1`.
- **Primary/secondary latents (`y` / `y_uv`):** One shared `GaussianConditional` over 32
  geometric σ levels spanning `[0.11, 54.82]`, with `log_k = ln(54.82 / 0.11) / 31 ≈ 0.200365`.
- **Split hyper decoders (`h_s` + `h_scale`):** Running `conv_shuffle` at `/64` and `/32`
  instead of transposed convs at `/16` cuts `h_s` cost by **6.8×** (`0.49` vs `3.33` kMAC/pxl
  at `tierA`). The two `h_scale` heads together add **0.055%** of decoder MACs.
- **Integer `Iσ` rule:** `Iσ ∈ [0, 3967]` has 7 fractional bits (`step = 128`). The CDF row is
  `ceil(Iσ / 128)` (not `Iσ >> 7`, which makes row 31 unreachable). Because float
  `build_indexes(σ(Iσ))` disagrees with integer `table_row(Iσ)` on **11 of 3,968** multiples of
  128 due to a 1-ULP difference, the split-hyper codec passes explicit `indexes=` everywhere
  and never mixes the two paths.
- **Why actual bytes beat estimates by ~1.9%:** Rounding σ *up* onto 32 discrete levels prevents
  escapes (`0.000%` OOR) at the cost of ~+1.9% extra rate over the continuous training loss.
  The round-trip gate therefore separates coder fidelity (`gap_q_pct`, target ±0.5%) from the
  σ-grid cost (`sigma_grid_pct`).

### 4.3 Multi-Context Model (`jpegai/models/mcm.py`)
- Partitions the `/16` luma latent spatially into four cosets `(i % 2, j % 2)` in diagonal-first
  order `(0,0) → (1,1) → (0,1) → (1,0)` (verified twice from the WG1 reference software).
- **Decoupled entropy coder:** `Iσ` depends only on `ẑ`, so the full residual field `r̂` is
  rANS-decoded in **one** mean-free pass before the four parallel context networks reconstruct
  `ŷ`. Pass count is fixed at **4** regardless of image resolution.
- `split_pred()` slices `h_s`'s pre-shuffle `[4·C_y, /32]` output with stride 4 (`2i+j :: 4`)
  to match `PixelShuffle(2)` so split-hyper checkpoints warm-start as the identity.
- Chroma has no context model, matching the standard.

### 4.4 Variable Rate, RoI Quality Map, and BRM (`gain.py`, `brm.py`, `stages.py`)
- Each branch holds one learned zero-initialised gain vector (`(1, C, 1, 1)`), totalling 144
  extra params at `tierA` (256 at `full`). Combined offset in `Iσ` units:
  ```text
  o = gain_vector + Δβ + q_offset[q_index]
  m = exp(log_k · o / 128)
  r' = m · (y - p̈),   ŷ = r̂ / m + p̈,   Iσ' = Iσ + o
  ```
- On `twobranch-vr-mcm`, the gain is applied **inside** the MCM coset loop so encoder and
  decoder condition on identical scaled reconstructions.
- `q_index ∈ [-8, 8]` (Table I, 17 fixed scales from `0.25×` to `4×` in σ) provides spatial
  Region-of-Interest coding on the `/16` grid (one value per 16×16 block) without retraining.
- `Δβ` is validated against `[-1069, 702]` in `compress()`, `compress_cached()`, and the CLI.
- `jpegai/coder/brm.py` implements non-normative encoder-side bit-rate matching using
  `precompress()` / `compress_cached()` (re-running only the coder/coset loop, not `g_a`/`h_a`),
  chord initialisation, bounded bisection, and optional `stay_near_anchor`.
- `jpegai/train/stages.py` implements the 4-stage schedule (Table II of arXiv:2503.16288),
  partition-checking `("encoder", "decoder", "entropy", "gain")` so no parameter is silently
  dropped, and resolving eq. (9)'s `anchor_beta` from `--anchor-beta`, warm-start metadata, or
  config (`p8_vr_mcm_IV` anchors at `0.012`, not the config default `0.007`).

### 4.5 Optional Coding Tools (`jpegai/models/tools/`)
- **Latent-domain:** `rvs.py` (Residual Variance Scaling, `T1`/`T2`, exact `float64` 8×8 σ
  block pooling) and `lsbs.py` (Latent Scaling Before Synthesis, `TR`/`TP`).
- **Pixel-domain:** `postfilter.py` (LEF, ICCI, nonlinear EFE, linear EFE).
- All six initialise to the exact identity and are switchable at decode time via `apply_tools`.
- **Current status:** Built, tested, and wired into CLI/eval, but **inert at this training
  scale** (decoded residuals are too small for the lookup refinements to move RD measurably).
  Note that `--model-id` is not yet propagated past `ToolsStage` into `forward()` /
  `decompress()` / container headers, so only table row `0` is active today.

### 4.6 Container, CLI, and Demo (`codestream/`, `cli.py`, `demo/`)
- **`.jpegai` container (v1):** `MAGIC = b"JPAI"` (4 B) + `version` (1 B) + `header_len`
  (4 B, big-endian) + UTF-8 JSON header + raw payload (`luma.y`, `luma.z`, `chroma.y`,
  `chroma.z`, optional narrowed `q_residual`). The reader validates header truncation, JSON
  schema, non-negative lengths, payload bounds, trailing bytes, integer dtypes, and `nbytes`.
- **Rate accounting honesty:** `coded_bytes()` reports the model's payload + 3 B `Δβ` +
  ceiling-rounded `spatial_bits(q_residual)`. On-disk container overhead is reported separately
  by `inspect` and `conform`.
- **CLI (`python -m jpegai`):** `encode` (two-branch checkpoints, validated `Δβ`, optional
  `--roi`/`--tools`), `decode` (optional `--luma-only`, validated `--crop`, `--tools`),
  `inspect`, `conform` (container self-consistency), and `bench` (delegates to `runbench`).
- **Streamlit demo (`demo/app.py`, `demo/engine.py`):** Five panels over the real codec —
  Accounting, Variable rate (`Δβ ∈ [-1069, 702]`, step 1), Region of interest (Table I
  `q_index`), Base vs full decode (live chroma share), and Latent bits (with `Δβ` sliders).

### 4.7 Training, Data & Evaluation (`train/`, `data/`, `eval/`)
- **Training (`train/loop.py`, `runladder.py`, `losses.py`, `dataset.py`):** Mixed loss
  `L = β · D₂₅₅ + R` with normalised `{y:6, u:1, v:1}` plane weights (`Σw = 3`), uniform noise
  for rate and STE for distortion, linear warmup + cosine/step decay, `aux_opt` gated off when
  entropy is frozen, atomic checkpoint saves carrying full run metadata on `best.pt`/`latest.pt`/
  `final.pt`, and `--resume` compatibility checks (`model`, `tier`, `tools`, `anchor_beta`).
- **Data (`data/prepare_crops.py`, `salvage_zip.py`):** Deterministic `crc32`-seeded DIV2K
  256×256 crop extraction (6,400 crops) plus a forward-scanning CRC-verified zip recovery tool
  with `is_relative_to` path-traversal protection and 12/16-byte data-descriptor support.
- **Metrics (`eval/metrics.py`):** All 7 paper metrics at QAF conventions (`ms_ssim` on 10-bit
  Y, `vif`/`nlpd`/`iw_ssim`/`psnr_hvs`/`vmaf` on Y, `fsim` on RGB) plus `psnr`, `psnr_y`,
  `psnr_u`, `psnr_v`, and `psnr_hvsm` diagnostics. `psnr_hvs_m` edge-pads partial 8×8 blocks;
  `_have_vmaf()` caches; `log_path` is escaped; unrequested `psnr_hvs` is skipped when
  `psnr_hvsm` is installed so caches cannot be poisoned.
- **BD-rate & harness (`eval/bdrate.py`, `runbench.py`, `codecs.py`, `ablation.py`,
  `lumaonly.py`):** Monotone PCHIP integration over shared quality overlap; tied log-rates
  deduplicated in `bd_psnr`; `AVG` returns `NaN` if any requested metric is skipped; `NaN` cache
  entries are retried; colliding `--neural` basenames are disambiguated; `codecs.py` uses
  argument lists (no `shell=True`) and BT.709 conversion for `ffmpeg`/VVC.

---

## 5. Repository Map

```text
jpegai/
  config/        tierA.yaml, full.yaml, loader.py (17 invariant checks on both tiers)
  data/          prepare_crops.py, salvage_zip.py
  models/        layers.py, colour.py, cdf.py, entropy.py, hyperprior.py, hyper.py,
                 mcm.py, gain.py, twobranch.py, selftest.py, __init__.py
  models/tools/  rvs.py, lsbs.py, postfilter.py
  coder/         brm.py
  codestream/    container.py
  train/         dataset.py, losses.py, stages.py, loop.py, runladder.py
  eval/          metrics.py, bdrate.py, codecs.py, neural.py, ablation.py, lumaonly.py, runbench.py
  cli.py         CLI entry points
  utils.py       device picking, seeding, MAC counter
demo/            engine.py, app.py
cloud/           marimo_train.py, make_seed.py
tools/           scan_per_image.py
tests/           20 modules, 588 pytest tests
docs/            00..07 documentation
```

---

## 6. Out-of-Scope and Deferred Features

These parts of the full JPEG AI standard were deliberately left out so the project stays
focused, verifiable, and honest about what it implements:

| Feature | Decision | Reason |
|---|---|---|
| **Multi-decoder synthesis (SOP / BOP / HOP)** | Not built | At ~325 kMAC/pxl on a single synthesis transform, there is no meaningful 8/28/215 complexity axis yet |
| **Normative marker codestream (`SOC`…`EOC`), skip mode, `me-tANS`** | Deferred / replaced by `.jpegai` wrapper + rANS | rANS already produces real, decodable bytes; optimising entropy-coder throughput comes second to luma RD quality |
| **Int8/int32 hyper scale decoder & cross-device conformance harness** | Cut | Large build with zero BD-rate gain; the integer `Iσ` row rule and one-ULP hazard are already pinned in code and tests |
| **Tiling, independent regions, `--crop` random access, progressive decode** | Cut (arbitrary-size padding & CLI post-decode crop kept) | Five separate features with no RD effect |
| **Official T.840-1 ONNX conformance decoder (Track B)** | Not attempted | Requires paywalled Part 1 spec, official ONNX weights, and Part 4 conformance streams |

---

## 7. Known Limitations & Next Experiments

1. **CUDA rounding drift:** `p8_vr_mcm_III/IV` stored `y_exact = False` / `beta_exact = False`
   (`beta_maxerr = 3.48`) on CUDA while staying bit-exact (`0.0`) on CPU; `ladder_p3f` also
   showed `yhat ERR 3.46e+08` mid-run and two non-exact `final.pt` checkpoints. Needs a
   controlled CUDA run with `cudnn.benchmark = False` / deterministic algorithms.
2. **Low-end `σ`-table saturation:** `p8_vr_mcm_IV` spans `9.40×` on Kodak (`9.51×` CUDA,
   `8.21×` `kodim01`) with `45.42%` of luma `Iσ` clamped to row `0` at `Δβ = -1069`. Pushing
   `Δβ` further down without addressing the `σ` floor will deliver diminishing returns.
3. **Matched-vintage VR penalty & ablations:** Re-run a matched-budget fixed ladder (same 200k+
   budget as `p8_vr_mcm_IV`), multi-seed checks on the 1.8% MCM delta, Kodak eval of the
   `1:1:1 / 6:1:1 / 24:1:1` distortion-weight sweep, and standalone `twobranch` vs `mean-scale`
   / `fused` vs `split` runs.
4. **Broader evaluation:** Add DIV2K-valid (100 images) or CLIC-2024 alongside Kodak (24 small
   images), re-run VVC anchors with the fixed BT.709 `ffmpeg` matrix (after clearing cached VVC
   entries), and evaluate `psnr-hvsm` on x86 Linux to cross-check the DCT approximation.
5. **Minor open items:** `ladder_p6/beta0.0002` failed its final gate (`+0.56%`, `z_uv +2.6%`);
   `--model-id` propagation across `forward()` / `decompress()` / container headers awaits a
   versioned container bump; `tierA.yaml` / `full.yaml` still carry a few unreferenced keys
   (`tans_*`, `amp`, `checkpoint_every_minutes`, `resume`, `decoder_weights`, `quantisation`).

---

## 8. External References

1. Esenlik et al., "An Overview of the JPEG AI Learning-Based Image Coding Standard,"
   *IEEE TCSVT* 36(2):2520–2537, Feb. 2026 (plus IEEE Xplore supplementary material).
2. Jia et al., "Overview of Variable Rate Coding in JPEG AI," *IEEE TCSVT* 35(9), 2025
   (arXiv:2503.16288).
3. Zhang et al., "End-to-end learning-based image compression with a decoupled framework,"
   *IEEE TCSVT* 34(5), 2024.
4. WG1 reference software (`gitlab.com/wg1/jpeg-ai/jpeg-ai-vm`) — source for the constants
   and MCM coset order traced in [docs/06-normative-constants.md](06-normative-constants.md).
