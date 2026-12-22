# JPEG AI — A From-Scratch Learning-Based Image Codec

A working neural image codec built from the architecture described in:

> S. Esenlik, Y. Wu, Z. Zhang, Y.-K. Wang, K. Zhang, L. Zhang, J. Ascenso, S. Liu,
> "An Overview of the JPEG AI Learning-Based Image Coding Standard,"
> *IEEE Trans. Circuits Syst. Video Technol.*, vol. 36, no. 2, pp. 2520–2537, Feb. 2026.
> [DOI: 10.1109/TCSVT.2025.3613244](https://doi.org/10.1109/TCSVT.2025.3613244)

Every rate reported in this repository comes from **actual entropy-coded bytes**, and every
decoded image and metric is computed from those same bytes — never from continuous rate
estimates.

*Development and verification run on an Apple M2 Pro. Full-width training runs behind the
headline benchmarks ran on a rented cloud GPU.*

---

## What Is Built

The project is organized around the working codec as it exists today rather than an open-ended
standards checklist. Components that were intentionally left out are listed explicitly below.

| Component | Module | Status |
|---|---|---|
| **Colour pipeline & transforms** | `jpegai/models/colour.py`, `twobranch.py` | Complete — BT.709 YCbCr, two-branch luma/chroma (internal 4:4:4, 4:2:2, 4:2:0), luma-only fast path |
| **Entropy model & CDFs** | `jpegai/models/entropy.py`, `cdf.py`, `hyper.py` | Complete — factorised hyper-prior, split prediction/scale decoders, 32-level log-σ grid, integer `Iσ` indexing, `compressai` rANS |
| **Multi-Context Model (MCM)** | `jpegai/models/mcm.py` | Complete — 4-stage checkerboard on luma; diagonal-first coset order verified against the WG1 reference software |
| **Variable rate & RoI** | `jpegai/models/gain.py`, `jpegai/coder/brm.py` | Complete + trained (`p8_vr_mcm_IV`) — per-branch gain vectors, `Δβ ∈ [-1069, 702]`, Table I spatial quality map, bit-rate matching |
| **Switchable coding tools** | `jpegai/models/tools/` | Built (`rvs`, `lsbs`, `lef`, `icci`, `efe-nonlinear`, `efe-linear`), identity-at-init; inert at this training scale |
| **Container, CLI & demo** | `jpegai/codestream/`, `jpegai/cli.py`, `demo/` | Complete — lossless `.jpegai` wrapper, `encode`/`decode`/`inspect`/`bench`/`conform` CLI, Streamlit app |
| **Evaluation & benchmark** | `jpegai/eval/` | Complete — 7/7 paper metrics (BT.709), monotone PCHIP BD-rate, JPEG/WebP/AVIF/JP2/VVC anchors |
| **Verification** | `tests/`, `jpegai/models/selftest.py` | **588 pytest tests**, **210 self-test checks** (**215** with `--checkpoint`, auto-detecting tier and tools) |

Deliberately out of scope (see [docs/03-implementation-plan.md](docs/03-implementation-plan.md#out-of-scope-and-deferred-features)):
multi-decoder SOP/BOP/HOP synthesis transforms, the normative T.840-1 marker-level codestream,
skip mode, `me-tANS`, an int8/int32 quantised hyper scale decoder, tiling/regions/progressive
decoding, and official ONNX conformance.

---

## Headline Results (Kodak, 24 Images)

One variable-rate checkpoint — `p8_vr_mcm_IV`, at the paper's full latent widths (**160 luma /
96 chroma**) — swept across nine `Δβ` rungs (`-1069 … +702`). One set of weights produces the
entire curve. BD-rate is computed with monotone PCHIP over the shared quality range (negative =
fewer bits at equal quality).

| vs JPEG | AVG | `ms_ssim` | `iw_ssim` | `fsim` | `vif` | `nlpd` | `vmaf` | `psnr_hvs` | overlap |
|---|---|---|---|---|---|---|---|---|---|
| **this codec (`p8_vr_mcm_IV`)** | **−25.6%** | −43.2 | −33.6 | −32.9 | −28.9 | −25.2 | **−11.6** | **−4.0** | 7/11 |
| WebP | −10.6% | −13.3 | −10.2 | −3.4 | −24.0 | −20.0 | −1.7 | −1.8 | 9/11 |
| AVIF | −36.1% | −42.3 | −39.5 | −37.7 | −41.2 | −40.7 | −26.5 | −24.6 | 10/11 |
| VVC (VVenC slower) | −45.9% | −49.1 | −47.9 | −44.4 | −53.9 | −50.6 | −41.1 | −34.2 | 9/11 |

This is the first checkpoint in the project that beats JPEG on all seven paper metrics,
including VMAF (−11.6%) and PSNR-HVS (−4.0%). It sits between WebP and AVIF overall, ahead of
AVIF only on MS-SSIM. For comparison, the earlier **fixed nine-point ladder**
([`results/p6_9pt.md`](results/p6_9pt.md)) scored **−21.4% AVG** at 8/11 overlap.

Full table: [`results/p8_vr_vs_anchors.md`](results/p8_vr_vs_anchors.md) (regenerable with
`python -m jpegai.eval.runbench --rerender p8_vr_vs_anchors`).

### Re-anchored on VVC

Re-anchored on VVC (VVenC `preset slower`, standing in for VTM), `p8_vr_mcm_IV` sits at
**+38.6% AVG** (5/10 overlap). JPEG AI's published Kodak numbers are **−7.5% / −12.9% / −21.1%**
for its three decoder complexities ([docs/05](docs/05-tables-figures-verified.md)).

| vs VVC | `psnr_y` | `psnr_u` | `psnr_v` | `ms_ssim` | `iw_ssim` | `fsim` | `vmaf` | `psnr_hvs` |
|---|---|---|---|---|---|---|---|---|
| **this codec** | **+128.8** | −37.5 | −39.5 | **+0.8** | +21.0 | +10.4 | +55.9 | +68.1 |
| JPEG | +128.4 | +181.5 | +140.2 | +96.3 | +92.1 | +79.7 | +69.7 | +51.9 |

Chroma beats VVC outright (−37.5% / −39.5%), and MS-SSIM is essentially tied (+0.8% over the
5/10 shared range). The entire remaining deficit sits in the luma branch (+128.8%).

### Key Empirical Findings & Caveats

- **Training budget dwarfs small architecture changes.** At `β = 0.012`, quadrupling steps
  (`50k → 200k`) buys **+0.90 dB** (**−15.6% rate** at matched PSNR) on Kodak, and the curve
  had not flattened.
- **4-stage MCM earns 1.8% rate — but only with enough budget.** Early warm-started comparisons
  credited MCM with +0.60 dB because of 50k extra steps. A matched 200k-step three-way control
  at `β = 0.012` ([`results/p6_200k_3way.md`](results/p6_200k_3way.md)) separates the effect:

  | MCM stages | bpp | psnr | `psnr_y` | `ms_ssim` | `psnr_hvs` | `vmaf` |
  |---|---|---|---|---|---|---|
  | none | 0.9620 | 33.735 | 34.524 | 0.9950 | 34.577 | 90.74 |
  | 1 | 0.9636 | 33.727 | 34.544 | 0.9950 | 34.592 | 90.66 |
  | **4 (JPEG AI's)** | **0.9446** | 33.738 | 34.513 | 0.9950 | 34.588 | **91.24** |

  1-stage MCM adds nothing (+0.17%); 4-stage MCM saves **1.81% bits** vs none (1.97% vs 1-stage).
  At 50k steps the two are indistinguishable (32.690 vs 32.687 dB).
- **Width ceiling explained the early plateau.** Reduced-width `tierA` (96 luma channels) tops
  out at **32.30 dB** even with the quantiser turned off (block PCA ceiling: 30.91 dB). Switching
  to `full` (160/96) gained **+2.12 dB** at matched 1.34 bpp ([docs/07 §5.2–5.3](docs/07-training-runbook.md)).
- **Variable-rate span and low-end saturation.** Across Kodak (24-image mean), `p8_vr_mcm_IV`
  spans **`9.40×`** (`1.7790 / 0.1893 bpp`); on its CUDA validation image it spans **`9.51×`**,
  and on `kodim01` (CPU) **`8.21×`**. At `Δβ = -1069`, **`45.42%`** of luma `Iσ` values already
  clamp to row `0` (versus `0.18%` saturating at the top end, `Δβ = +702`), so extending `Δβ`
  further downward alone hits severe σ-table saturation.
- **VR-vs-fixed penalty caveat.** [`results/p8_vr_penalty.md`](results/p8_vr_penalty.md) reports
  −5.7% AVG for `p8_vr_mcm_IV` against the fixed `ladder_p6` ladder, but that compares a
  200k+67k variable-rate run against 50k fixed models — it is not a matched-vintage penalty.
- **VVC anchor colour matrix note.** Existing JSONs under `results/` were encoded before
  `jpegai/eval/codecs.py` was updated to pass `out_color_matrix=bt709` / `in_color_matrix=bt709`
  to `ffmpeg`. Clear the VVC cache before re-running VVC benchmarks if you want BT.709-matched
  VVC numbers.
- **CUDA vs CPU rounding drift.** On CPU, `p8_vr_mcm_IV` is bit-exact across all nine `Δβ` rungs
  (`beta_maxerr = 0.0`). Its stored CUDA validation metadata shows `y_exact = False` (`0.994`)
  and `beta_exact = False` (`3.478`), caused by GPU floating-point rounding crossing a `±0.5`
  boundary inside the 4-stage MCM cascade.
- **Approximate `psnr_hvs` backend.** `psnr-hvsm` publishes no macOS/arm64 wheels, so `psnr_hvs`
  runs on this repo's DCT implementation for both codec and anchors ([docs/07 §1.2](docs/07-training-runbook.md)).

---

## Bugs Caught and Fixed

A core theme of this repository is catching silent bugs that leave tests green or output plausible
numbers. Highlights (full post-mortems in [docs/00-START-HERE.md](docs/00-START-HERE.md)):

- **BD-rate global cubic error (72.6 pp swing):** Replacing the global cubic fit with monotone
  PCHIP corrected Kodak `fsim` from +56.0% to −16.6% (`ms_ssim` −1.1% → −26.2%).
- **`FactorizedPrior` median-shift table mismatch:** Sampling the CDF table at `median + v`
  instead of `v` inflated `z_uv` by +63% (+1.85% aggregate) while staying invisible at init and
  at convergence. Follow-up audit also fixed upper tail mass to read `pmf_length[k] - 1` instead
  of padding index `-1`.
- **`PixelShuffle` coset permutation (`split_pred` vs `chunk`):** Contiguous `chunk` trained
  and decoded bit-exactly, but scrambled the warm start from split-hyper checkpoints (`0.0869`
  vs `0.0003` mean-field deviation).
- **One-ULP `σ`-index hazard (11 of 3,968 indices):** Integer `ceil(Iσ / 128)` and float
  `build_indexes(σ(Iσ))` disagree on 11 multiples of 128; the split-hyper codec enforces the
  integer path everywhere.
- **Gain-unit `roundtrip_check` & `delta_beta_check` fixes:** `roundtrip_check` previously
  skipped multiplying residuals by `m` (inflating `kodim01` gaps to −93.6% / −95.2% at
  `Δβ = -1069` vs **+0.08% / +0.66%** true; `+0.36% → +0.06%` at `Δβ = 0`), and
  `delta_beta_check` double-counted `gain_offset` while reading `beta_sat_low` from `+702`
  (revealing `beta_sat_high = 0.18%` and `beta_sat_low = 45.42%`).
- **Audit hardening (25 files, 17 regression tests):** Fixed double-counted `header_bytes` in
  `ablation.py`, checkpoint metadata loss on `best.pt`/`latest.pt`/`nan.pt`, `--resume` mismatch
  checks, container bounds/JSON/dtype validation, CLI `--crop` bounds & double-save, `bdrate.py`
  tied log-rates and skipped `AVG`, `runbench.py` `NaN` caching and basename collisions,
  `metrics.py` `psnr_hvs_m` edge padding & cached VMAF & `log_path` escaping, `codecs.py`
  list-args + BT.709, `brm.py` `_band_edge`, `demo/app.py` normative `Δβ` bounds & RoI label,
  `salvage_zip.py` `is_relative_to` traversal check, `selftest`/`lumaonly`/`VariableRateCodec`
  tier auto-detection, and `pytest.ini` `pythonpath = .`.

---

## Quick Start

```bash
bash setup.sh
```

Run the test suite and self-test (no checkpoints required):

```bash
.venv/bin/pytest
.venv/bin/python -m jpegai.models.selftest --device cpu
```

Validate a trained checkpoint (tier and tools are auto-detected from checkpoint metadata):

```bash
.venv/bin/python -m jpegai.models.selftest --device cpu --checkpoint checkpoints/p8_vr_mcm_IV/final.pt
```

Encode, inspect, conformance-check, and decode a real `.jpegai` file:

```bash
.venv/bin/python -m jpegai encode in.png out.jpegai --checkpoint checkpoints/p8_vr_mcm_IV/final.pt --beta-luma 0 --beta-chroma 0
.venv/bin/python -m jpegai inspect out.jpegai
.venv/bin/python -m jpegai conform out.jpegai
.venv/bin/python -m jpegai decode out.jpegai rec.png --checkpoint checkpoints/p8_vr_mcm_IV/final.pt
```

Launch the interactive Streamlit demo:

```bash
.venv/bin/streamlit run demo/app.py
```

Benchmark the variable-rate checkpoint or a fixed-rate ladder against the four anchors:

```bash
# Variable-rate sweep (single checkpoint)
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg,webp,avif,vvc \
  --neural checkpoints/p8_vr_mcm_IV \
  --delta-beta -1069,-800,-600,-400,-200,0,200,450,702 --out bench_vr

# Fixed-rate ladder
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg,webp,avif,vvc \
  --neural checkpoints/ladder_p6 --out bench_p6
```

Train a fixed-rate ladder (GPU strongly recommended — see [docs/07](docs/07-training-runbook.md)):

```bash
.venv/bin/python -u -m jpegai.train.runladder --tier full --model twobranch-mcm \
  --name ladder_p6 --betas 0.0002,0.0005,0.001,0.002,0.005,0.012,0.03,0.075,0.2 \
  --iterations 50000 --batch 8 --device cuda
```

---

## Documentation

| # | Document | What it covers |
|---|---|---|
| 0 | [docs/00-START-HERE.md](docs/00-START-HERE.md) | Current status, verified component summaries, and full bug-fix post-mortems |
| 1 | [docs/01-foundations.md](docs/01-foundations.md) | Theory prerequisites: rate–distortion, VAEs, hyperpriors, context models, ANS |
| 2 | [docs/02-jpeg-ai-explained.md](docs/02-jpeg-ai-explained.md) | Section-by-section walkthrough of the JPEG AI overview paper |
| 3 | [docs/03-implementation-plan.md](docs/03-implementation-plan.md) | **Current architecture & design spec**, module map, deferred features, open experiments |
| 4 | [docs/04-reference-data.md](docs/04-reference-data.md) | Extracted tables, marker codes, tensor shapes, and reference checklists |
| 5 | [docs/05-tables-figures-verified.md](docs/05-tables-figures-verified.md) | Tables III–VI transcribed and checked arithmetically |
| 6 | [docs/06-normative-constants.md](docs/06-normative-constants.md) | Constants not in the paper, traced to the WG1 reference software |
| 7 | [docs/07-training-runbook.md](docs/07-training-runbook.md) | Setup, pre-flight, training commands, log reading, and historical ladder results |

---

## Repository Layout

```text
jpegai/
  models/        colour pipeline, two-branch codec, split hyperpriors, entropy/CDF, MCM, gain unit, self-test
  models/tools/  optional coding tools: rvs.py, lsbs.py, postfilter.py (built, identity-at-init, inert at scale)
  coder/         non-normative encoder-side bit-rate matching (brm.py)
  codestream/    container.py — lossless .jpegai wrapper (magic, version, JSON header, raw rANS payload)
  train/         training loop, losses, 4-stage schedule, dataset, rate-ladder driver
  eval/          7 paper metrics, anchor codecs, PCHIP BD-rate, ablation, luma-only probe, runbench
  data/          crop extractor and truncated-zip CRC salvage tool
  config/        tierA.yaml (dev) and full.yaml (160/96 paper widths) + invariant-checking loader
  cli.py         encode / decode / inspect / bench / conform entry point
demo/            Streamlit app + headless engine over the real codec path
cloud/           marimo notebook and seed stripper for rented GPU runs
cloud_results/   logs and ladder.json snapshots from cloud runs
results/         benchmark JSON, markdown, and RD plots (regenerable from JSON)
tests/           20 test files, 588 pytest tests
tools/           scan_per_image.py — median/MAD outlier detector for coder desyncs
docs/            study notes, architecture spec, verified constants, runbook
```

The `coder/` ↔ `codestream/` split is deliberate: changes in `coder/` affect rate control or
encode speed and cannot break bitstream decoding; changes in `codestream/` define the on-disk
format.

## What Is Not Checked Into Git

Datasets (`data/`), model weights (`checkpoints/`, except each run's `ladder.json`), the WG1
reference software (`ref/`), IEEE-copyrighted paper extracts (`paper/paper_text.txt`,
`paper/imgs/`), cloud seed tarballs (`cloud/seeds*/`), and local draft report builds (`report/`,
`JPEG-AI-Report.{html,pdf}`). `setup.sh` fetches datasets;
[docs/07-training-runbook.md](docs/07-training-runbook.md) reproduces training.
