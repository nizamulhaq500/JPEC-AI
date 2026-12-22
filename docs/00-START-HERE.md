# JPEG AI — Project Overview & Engineering Log

Everything in `docs/` builds from a close reading of:

> S. Esenlik, Y. Wu, Z. Zhang, Y.-K. Wang, K. Zhang, L. Zhang, J. Ascenso, S. Liu,
> "An Overview of the JPEG AI Learning-Based Image Coding Standard,"
> *IEEE Trans. Circuits Syst. Video Technol.*, vol. 36, no. 2, pp. 2520–2537, Feb. 2026.
> DOI: 10.1109/TCSVT.2025.3613244

*Development and verification run on an Apple M2 Pro. Full-width training runs behind the
headline benchmarks ran on a rented cloud GPU.*

---

## Reading Order

| # | Document | What it covers |
|---|---|---|
| 1 | [01-foundations.md](01-foundations.md) | Theory prerequisites: rate–distortion, VAEs as codecs, hyperpriors, context models, quantisation tricks, ANS |
| 2 | [02-jpeg-ai-explained.md](02-jpeg-ai-explained.md) | The overview paper section by section: shapes, equations, design rationale, and critical notes |
| 3 | [03-implementation-plan.md](03-implementation-plan.md) | **Current architecture & system design**: module map, tiers, deferred features, and open experiments |
| 4 | [04-reference-data.md](04-reference-data.md) | Extracted tables, marker codes, tensor-shape cheat sheet, and implementation status checklist |
| 5 | [05-tables-figures-verified.md](05-tables-figures-verified.md) | Tables III–VI checked arithmetically; confirms **Kodak (Table V)** as the comparable yardstick |
| 6 | [06-normative-constants.md](06-normative-constants.md) | Constants not printed in the paper, traced file-by-file to the WG1 reference software |
| 7 | [07-training-runbook.md](07-training-runbook.md) | Setup, pre-flight, training commands, log reading, historical ladder results, and troubleshooting |

---

## Current State

The codec is complete end to end around its core design — two-branch YCbCr transforms, split
hyper decoders, integer `Iσ` codebook, 4-stage checkerboard MCM, gain-unit variable rate with
spatial RoI, optional switchable tools, lossless `.jpegai` container, CLI, and Streamlit demo —
with real entropy-coded bytes and **588 passing pytest tests** plus **210 structural self-test
checks** (**215** with `--checkpoint`, auto-detecting tier and tools).

Headline measurement on Kodak (24 images, 7/7 paper metrics, monotone PCHIP BD-rate):
`p8_vr_mcm_IV` (one set of weights swept over `Δβ ∈ [-1069, 702]`) achieves **−25.6% AVG vs
JPEG** (7/11 overlap, beating JPEG on every metric) and **+38.6% vs VVC** (5/10 overlap). See
the [README](../README.md) for full tables and caveats.

What was deliberately left out (multi-decoder SOP/BOP/HOP, normative marker-level codestream,
skip mode, `me-tANS`, int8/int32 hyper scale decoder, tiling/regions/progressive decode, and
official ONNX conformance) is documented in
[03-implementation-plan.md](03-implementation-plan.md#6-out-of-scope-and-deferred-features).

---

## Component Notes & Measured Properties

### Foundation, Metrics & Anchors
- **Config system:** `python -m jpegai.config --config tierA` (or `--config full`) prints the
  merged config and verifies 17 architectural invariants across both tiers.
- **Metrics:** All 7 paper metrics at QAF reference conventions (6 luma-only at 10-bit internal
  precision, `fsim` on RGB). `psnr_hvs` uses this repo's DCT implementation because `psnr-hvsm`
  publishes no macOS/arm64 wheels (`docs/07 §1.2`).
- **Anchors & BD-rate:** `python -m jpegai.eval.runbench` measures JPEG, WebP (**−10.6%** vs
  JPEG, PCHIP), AVIF (**−36.1%**), JP2 (**+102.1%**), and VVC (**−45.9%**). Existing VVC JSONs
  predate the BT.709 `ffmpeg` matrix fix in `jpegai/eval/codecs.py`; clear cached VVC entries
  before re-running VVC benchmarks.
- **Validation recovery:** `DIV2K_valid_HR.zip` initially arrived truncated (379 of 428 MiB),
  silently causing training to fall back to validating on Kodak. `jpegai/data/salvage_zip.py`
  recovered 88 CRC-verified images; the download was later resumed to 100/100 intact images
  between `ladder` and `ladder_p5`. Checkpoints now record `valid_set` and `valid_images`.

### Base Hyperprior & Round-Trip Gate
- **Entropy coding:** Non-parametric `FactorizedPrior` for `z`, shared 32-level
  `GaussianConditional` for `y`, custom quantised-CDF builder, `compressai` rANS coder.
- **Loss sign:** `L = β · D₂₅₅ + R` (`β` multiplies distortion — derived in `losses.py`).
- **Why actual bytes exceed the loss estimate by ~1.9%:** Rounding σ *up* onto JPEG AI's
  32-level geometric grid prevents out-of-range escapes (`0.000%` OOR) at the cost of ~+1.9%
  rate. The gate therefore tracks coder fidelity (`gap_q_pct`, target ±0.5%) separately from
  the σ-grid cost (`sigma_grid_pct`). On a clean codec, `gap_q_pct` sits near **0.0–0.1%**.

### Two-Branch YCbCr & Luma-Only Fast Path
- `jpegai/models/twobranch.py`: primary (luma) and secondary (chroma) branches linked by the
  downsampled `x_Y` input and eq. (3)'s concatenation `ŷᶜ_UV = concat(ŷ_UV, ŷ_Y)`. Internal
  4:4:4, 4:2:2 (anisotropic `(2, 1)` stride), and 4:2:0 all round-trip cleanly.
- **Complexity at `tierA`:**

| Model | Params | Total kMAC/pxl | Decoder kMAC/pxl |
|---|---:|---:|---:|
| single-branch RGB (`mean-scale`) | 3,751,627 | 134.4 | 111.6 |
| two-branch YCbCr (`twobranch`) | 4,903,491 | 160.0 | 132.4 |

  Adding the full second branch costs **+19% decoder MACs** because it runs at quarter spatial
  resolution (chroma accounts for 27.0 of the 132.4 decoder kMAC/pxl).
- **6:1:1 luma weighting:** Normalised to `Σw = 3` so plane weighting never secretly shifts the
  overall rate point. Verified by gradient norms against a 1:1:1 control (`test_losses_twobranch.py`).
  Distortion is measured on **unpadded RGB output** so padded borders never consume bits and
  the chroma upsampler remains in the autograd graph.
- **Luma-only decode (`jpegai/eval/lumaonly.py`):** Measured on trained `ladder_tb3k`
  checkpoints (proven by *deleting* chroma strings before decode):

| `β` | 512×768 payload | 1024×1024 payload | Rate saving |
|---|---|---|---|
| 0.002 | 24,508 → 21,600 B | 65,932 → 58,140 B | **−11.9%** |
| 0.03 | 50,640 → 44,364 B | 135,044 → 118,492 B | **−12.3%** |
| 0.2 | 66,676 → 55,364 B | 178,484 → 148,096 B | **−17.0%** |

  Decode wall time drops **23–25%** on CPU (768×512: 161.1 → 121.0 ms; 1024×1024: 426.6 →
  328.1 ms), luma is bit-identical to full decode, and output is grey to `1.2e-07`. *(An early
  −33.2% figure came from random init, where chroma behaves like noise; it was retracted.)*

### Split Hyper Decoders & Integer `Iσ` Codebook
- `jpegai/models/hyper.py`: separates `h_s` (`ẑ → p̈`) from tiny `h_scale` (`ẑ → Iσ`).

| Kind | Entropy model | Params (`tierA`) | Decoder kMAC/pxl (`tierA`) |
|---|---|---:|---:|
| `twobranch` | Fused deconv `h_s` | 4,903,491 | 132.4 |
| `twobranch-split` | Separate `h_s` + `h_scale` | **4,575,603** | **128.9** |
| `twobranch-fused` | Fused `conv_shuffle` ablation | 4,700,451 | 129.2 |

- **Two findings:**
  1. The two `h_scale` heads together cost 0.07 of 128.9 kMAC/pxl (**0.055%**).
  2. `conv_shuffle` `h_s` is **6.8× cheaper** than a deconv `h_s` (0.49 vs 3.33 kMAC/pxl)
     because every conv runs at `/64` or `/32` rather than `/16`.
- **Integer `Iσ` codebook & round-up rule:** `σ = 0.11 · exp(log_k · Iσ / 128)` with
  `log_k = ln(54.82 / 0.11) / 31 ≈ 0.200365` and `Iσ ∈ [0, 3967]`. The CDF row is
  `ceil(Iσ / 128)` — not `Iσ >> 7`, which leaves row 31 unreachable (and the largest index
  `3967` denotes `54.734`, just below `54.82`).
- **The 11/3,968 one-ULP hazard:** Integer `table_row(Iσ)` and float
  `GaussianConditional.build_indexes(σ(Iσ))` disagree on exactly 11 multiples of 128:
  `256, 1152, 1280, 1536, 1664, 2176, 2304, 2560, 3200, 3328, 3456` (0.277% of symbols).
  The split-hyper codec therefore never calls `build_indexes` — it always passes explicit
  integer `indexes=`. `tests/test_hyper.py` pins the exact list and demonstrates corruption
  if the two paths are mixed.

### 4-Stage Multi-Context Model (MCM)
- `jpegai/models/mcm.py`: spatial 2×2 coset partition in diagonal-first order
  `(0,0) → (1,1) → (0,1) → (1,0)` on luma only, verified twice from the WG1 reference software.

| Kind | Stages | Params (`tierA`) | Decoder kMAC/pxl (`tierA`) | MCM share |
|---|---:|---:|---:|---:|
| `twobranch-mcm` | 4 | 5,627,571 | 129.9 | +1.0 (+0.8%) |
| `twobranch-mcm2` | 2 | 5,498,355 | 129.8 | +0.9 (+0.7%) |
| `twobranch-mcm1` | 1 | 5,239,923 | 129.5 | +0.6 (+0.5%) |

- The entropy coder **never** enters the stage loop: the full residual field `r̂` is decoded in
  one mean-free pass, followed by exactly **4** parallel context-network passes regardless of
  image size (verified by hook spies in `selftest.py`).
- **Controlled RD gain:** At 200k steps (`β = 0.012`, Kodak), 4-stage MCM saves **1.81%** bits
  vs no MCM and **1.97%** vs 1-stage MCM, while 1-stage adds nothing (+0.17%). At 50k steps
  the tool is invisible ([`results/p6_200k_3way.md`](../results/p6_200k_3way.md)).

### Variable Rate, RoI & Bit-Rate Matching
- `jpegai/models/gain.py`, `jpegai/coder/brm.py`, `jpegai/train/stages.py`: adds zero-init
  per-channel gain vectors (`144` params at `tierA`, `256` at `full`) applied **inside** the
  MCM coset loop so encoder and decoder stay identical.
- **Measured `p8_vr_mcm_IV` results (honest status):**
  - Kodak 24-image BD-rate: **−25.6% AVG vs JPEG** (7/11), **+38.6% vs VVC** (5/10).
  - Rate span: **`9.40×`** on Kodak 24-image mean (`1.7790 / 0.1893 bpp`), **`9.51×`** on its
    CUDA validation image, **`8.21×`** on `kodim01` (CPU) — slightly **below** the original
    `10×` target.
  - σ-table saturation on `kodim01` (after fixing `delta_beta_check`): **`beta_sat_high =
    0.18%`** at `+702`, **`beta_sat_low = 45.42%`** at `-1069`. Nearly half of luma's `Iσ`
    values already clamp to row `0` at `-1069`.
  - Bit-exactness: CPU `kodim01` is bit-exact across all nine `Δβ` rungs (`beta_maxerr = 0.0`).
    Stored CUDA validation metadata shows `y_exact = False` (`0.994`) and `beta_exact = False`
    (`3.478`), reflecting GPU float rounding crossing a `±0.5` boundary inside the 4-stage MCM
    cascade.
  - `anchor_beta` resolution: `p8_vr_mcm_IV` warm-started from `ladder_p6_long/beta0.012`, so
    `train.stages.resolve_anchor_beta` records `0.012` instead of config row `0.007` (avoiding a
    silent `+344` `Δβ` shift).
  - VR-vs-fixed comparison (`results/p8_vr_penalty.md`): −5.7% AVG, **not** matched-vintage
    (200k+67k VR vs 50k fixed).

---

## Notable Bugs Caught and Fixed

### 1. Channel-layout permutation on warm start (`split_pred` vs `chunk`)
`MultiStageContextModel.reconstruct` initially sliced `h_s`'s pre-shuffle `[4·C_y, /32]`
output with `pred.chunk(4, dim=-3)` instead of strided `pred[:, 2i+j :: 4]`. Because both are
permutations of the same numbers, training worked and bit-exactness passed — only the warm
start from split-hyper checkpoints broke:

| | `chunk` | `split_pred` |
|---|---|---|
| Mean-field max abs deviation vs split-hyper | 0.0869 | **0.0003** |
| Integer residual field vs split-hyper | differs | **identical** |

Pinned by `join_cosets(split_pred(pred)) == pixel_shuffle(pred, 2)` and its negative twin in
`tests/test_mcm.py` and `selftest.py`.

### 2. `FactorizedPrior` median-shift table bug (+63% on `z_uv`)
`FactorizedPrior.forward` centred symbols (`v = round(z − median)`), while `update()` sampled
the CDF table at `median + v`. At init (`median = 0`) and at convergence (when `median`
matches the density's own median) the two agree — so the bug only appeared mid-training, where
it inflated `z_uv` by **+63%** (+854 B on a 768×768 image, +1.85% aggregate). Eliminated by
sampling at symbol coordinate `v` and verified with the per-stream gate (`> 16 B` **and**
`> 2%` excess; ranked by bytes rather than percentage). `ladder_tb3k.log` keeps its pre-fix
metadata as historical evidence.

### 3. Global cubic BD-rate interpolant (72.6 pp error on `fsim`)
Global cubic fitting on saturating perceptual metrics under partial overlap inverted `fsim` on
`ladder_p5` from **−16.6%** to **+56.0%**. Switching to monotone PCHIP fixed it; see
[07-training-runbook.md §5.4](07-training-runbook.md).

### 4. Code-review audit & hardening (25 files, 17 regression tests in `tests/test_bugfixes.py`)
A full audit of the codebase after training surfaced and fixed a second wave of silent issues:

| Fix | Before → After (verified) |
|---|---|
| **`roundtrip_check` missing gain multiplier `m`** (`loop.py`) | `p8_vr_mcm_IV` / `kodim01`: at `Δβ = -1069`, fake gap `−93.64% / −95.16%` → **`+0.077% / +0.659%`**; at `Δβ = 0`, `gap_q +0.3578% → +0.0611%`, `y +148.3 B → +11.7 B`, `y_uv +43.4 B → +8.7 B`. Now also checks `y_uv_hat`/`z_uv_hat` and includes `z_exact` in gate status |
| **`delta_beta_check` double-counting `gain_offset` & wrong rung** (`loop.py`) | `beta_sat_high` (`+702`): `3.2939% → 0.1823%`; `beta_sat_low` (now read at `-1069`, not `+702`): `0.00% → 45.4203%` |
| **`ablation.py` double header bytes** | Stopped adding `header_bytes` on top of `packet_bytes` (which already includes it) |
| **`FactorizedPrior.update()` upper tail index** (`entropy.py`) | Reads `pmf_length[k] - 1` per channel instead of padding index `-1`; resized CDF buffers move to `buf.device`; warns if `_density_extent` hits `max_half_width` |
| **Checkpoint metadata & `--resume`** (`loop.py`) | `best.pt`/`latest.pt` now save `stage`/`model_id`/`anchor_beta`/`anchor_beta_from`; `nan.pt` saves `tier`/`model`/`beta`; `--resume` checks `model`/`tier`/`tools` and restores `anchor_beta` |
| **Container & CLI hardening** (`container.py`, `cli.py`) | Validates truncated header, JSON schema, negative lengths, bounds, trailing bytes, integer dtype, `nbytes`, `delta_beta=None`; rejects single-branch checkpoints in `encode` and out-of-range `Δβ`; fixes `--crop` double-save and bounds check; chains `from err` |
| **BD-rate, benchmark cache & anchors** (`bdrate.py`, `runbench.py`, `metrics.py`, `codecs.py`) | Dedups tied log-rates in `bd_psnr`; handles empty overlap; skips `AVG` if any metric is missing; retries cached `NaN`s; fixes `_safe_nanmean`, `out_stem` dot mutation, duplicate `--neural` names, fallback `anchor` JSON; pads partial 8×8 blocks in `psnr_hvs_m`; caches `_have_vmaf`; escapes `log_path`; skips approx `psnr_hvs` when `psnr_hvsm` is installed; replaces `shell=True` with arg lists and adds BT.709 matrix in `codecs.py` |
| **Auto-tier loaders, validation & tooling** (`selftest.py`, `lumaonly.py`, `neural.py`, `twobranch.py`, `gain.py`, `cdf.py`, `rvs.py`, `brm.py`, `demo/`, `data/`, `dataset.py`, `loader.py`, `pytest.ini`) | Auto-reads `meta["tier"]`/`tools`; enforces `Δβ ∈ [-1069, 702]` in `compress`/`compress_cached`; fixes fractional `header_bytes` ceil rounding, `q_index` 4D shape check (allowing `uint8`), negative `pmf_lengths`, `float64` `pool_sigma`, `brm._band_edge` (`@torch.no_grad()`), `demo` normative `Δβ` sliders / Table I RoI label / live chroma share / latent `Δβ` sliders / `blake2b` key, `salvage_zip` `is_relative_to` + 12/16 B descriptors, `prepare_crops` external `--out`, `CropDataset` `_rng` + worker reseeding, `loader.py` invariants for `full`, and `pythonpath = .` in `pytest.ini` |

### Open items left untouched on purpose
- **CUDA non-determinism** (`p8_vr_mcm_III/IV` GPU `y_exact=False`/`beta_exact=False`, `p3f` mid-run `yhat ERR 3.46e+08` and 2 non-exact `final.pt` checkpoints).
- **`ladder_p6/beta0.0002`** final gate reading (`+0.56%`, `z_uv +17.1 B / +2.6%`).
- **`--model-id` propagation** across `forward()` / `decompress()` / container headers (for RVS/LSBS rows `1..3`).
- **Pre-BT.709 VVC anchor cache** (re-run after clearing cached VVC entries if desired).

---

## Local Artifacts

```text
paper/
  paper_text.txt        extracted paper text (gitignored, IEEE copyright)
  rasterize.py          minimal PDF vector-path renderer for Tables I–VI & Fig. 2
  imgs/                 rasterised tables and figures (gitignored)
```

Tables I–VI and Fig. 2 are stored in the PDF as vector glyph outlines inside Form XObjects,
which plain text extraction misses; `paper/rasterize.py` renders them directly from the PDF
content stream.
