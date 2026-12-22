# Training runbook — what to run, in what order, and what to watch

Everything in `jpegai/` runs offline. This file is the short list of things that need a
networked machine with a GPU/MPS device: network access for the last few packages and
datasets, and the device itself for the long training runs.

Read §1, run §2 (30 seconds), then start §4 and leave it. §7 is the record of the training
ladders and what each one cost.

---

## 1. The network setup commands

These need outbound network, and are independent — run any subset, in any order. **§1 is
closed:** §1.1 is installed, §1.2 turned out to be impossible on this hardware and is
documented as such, and §1.3/§1.4 are optional.

### 1.1 ffmpeg — done

```bash
brew install ffmpeg          # already installed: /opt/homebrew/bin/ffmpeg, libvmaf present
```

VMAF is live, so `python -m jpegai.eval.metrics` now reports **7/7 paper metrics
working**. This mattered because VMAF is one of the seven that make up the AVG column in
Tables III–VI: without it our AVG would be a mean of six things and not comparable to
the paper's mean of seven.

### 1.2 The reference `psnr_hvs` backend — a dead end on this machine, closed

```bash
.venv/bin/pip install --no-deps psnr-hvsm      # ERROR: no matching distribution
```

**Do not retry this.** The package exists on PyPI but publishes **wheels only**, for
`manylinux_2_17_x86_64` and `win_amd64`. There is no macOS build, no arm64 build, and no
source distribution to compile from — so on an Apple Silicon Mac pip correctly reports
"from versions: none". It also pins `numpy<2` while this project runs numpy 2.5.2, so even
an x86 machine would need a separate environment.

So `psnr_hvs` and `psnr_hvsm` run permanently on our own DCT-domain implementation
(35.88 dB and 50.58 dB on the smoke pair), not on the package the QAF reference calls.

**Why this is acceptable rather than merely unavoidable.** It would matter a great deal if
we were reporting absolute `psnr_hvs` scores against the paper's. We are not: every number
we publish is a **BD-rate**, and both sides of every BD-rate — our codec and the anchor —
are measured by the same function on the same images through the same harness. A
systematic offset in one metric's absolute scale largely cancels in a rate difference
computed from two curves that share it. The residual risk is that our `psnr_hvs` has a
different *shape*, not just a different offset, and that is worth stating in the report as
a known limitation of one of the seven metrics rather than papering over.

Nothing else is missing: `nlpd` runs on `pyiqa`; `ms_ssim`, `vif`, `fsim`, `iw_ssim` on
`pytorch_msssim`/`piq`; VMAF on ffmpeg/libvmaf; WebP and AVIF anchors on Pillow +
`pillow-avif-plugin`. `python -m jpegai.eval.metrics` reports **7/7 paper metrics
working** and prints the live backend for each.


### 1.3 DIV2K validation set — complete, 100/100

**Done, nothing left to do here.** The history is worth keeping because the failure was
silent: `DIV2K_valid_HR.zip` arrived truncated at 379 MiB of 428 MiB, `unzip` refused the
whole archive, the validation directory stayed empty, and training therefore fell back to
validating on Kodak — the *test* set. Nothing errored. 88 of the 100 images were first
recovered straight out of the partial download, each verified against the CRC32 stored in the
archive:

```bash
.venv/bin/python -m jpegai.data.salvage_zip data/div2k/DIV2K_valid_HR.zip data/div2k
```

The download was then resumed rather than restarted:

```bash
curl -C - -fL -o data/div2k/DIV2K_valid_HR.zip https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
```

which completed the archive at 448,993,893 B. `zipfile.testzip()` now reports **no corrupt
entry across all 100 members**, and the remaining 12 (`0803, 0805, 0817, 0840, 0842, 0846,
0850, 0855, 0861, 0874, 0886, 0888`) were extracted on **2026-08-28**, between ladder #0
and ladder #1. All 100 decode as RGB at ≥256 px. The `.zip` is now dead weight and can be
deleted.

> **Timing matters, and this was timed correctly.** Every checkpoint records the image list
> it validated on, and `runladder` compares those lists across rate points. The extraction
> happened *after* ladder #0 finished and *before* ladder #1 started, so #0's five points
> share one 88-image yardstick and every future ladder shares one 100-image yardstick.
> Doing it mid-ladder would have changed the yardstick between rate points, and the summary
> would have refused to treat the bpp column as comparable — correctly — and flagged the
> ladder for a retrain.
>
> The consequence to remember when reading results: **ladder #0's `est bpp` column is not
> directly comparable with later ladders' `est bpp`.** It never was going to be a
> cross-ladder number anyway — BD-rate is computed by `runbench` on Kodak, which is
> untouched by any of this.

### 1.4 Flickr2K — optional

```bash
bash setup.sh          # step 5 retries it; DIV2K alone is workable
```

800 DIV2K images at 256 px give roughly 100k distinct crops, which is enough for
the phases up to about 8. More data mainly helps the largest configurations.

---

## 2. Pre-flight, 30 seconds

Run this **before** starting a long job. It exercises every code path a training
run will hit — the transforms, the CDF construction, the rANS round-trip — on the
device you are about to train on:

```bash
.venv/bin/pytest
.venv/bin/python -m jpegai.models.selftest --device mps
.venv/bin/python -m jpegai.models.selftest --device cpu --checkpoint checkpoints/p8_vr_mcm_IV/final.pt
```

Expect `210/210 checks passed` (or `215/215` with `--checkpoint`; `selftest` auto-reads
`meta["tier"]` and `meta["tools"]` from the checkpoint). MPS is the backend to watch — the
entropy coder is the part
most likely to behave differently on another backend:
rANS runs on CPU, so every `compress`/`decompress` crosses the device boundary. If
something is going to break on MPS, this is where it surfaces — in half a minute
rather than four hours in.

If MPS fails and CPU passes, train with `--device cpu`; the error is worth capturing.

---

## 3. How long a run takes

**Measured on the M2 Pro, MPS, mean-scale at batch 8 / 256 px: 5.87 it/s.** That is
2.3× the 2.55 it/s measured on CPU, and it makes

```
hours ≈ steps_per_point × points ÷ it_per_s ÷ 3600
```

come out at **2.4 h per rate point, ~12 h for a five-point ladder** at 50k steps. The
Mac handled the core phases and the full verification path; the longer full-width runs from
variable-rate runs moved to a rented cloud GPU box, which compressed that wall clock.

Two-branch models are heavier than mean-scale — 5.63 M parameters and 157 kMAC/pxl for
`twobranch-mcm` against 3.75 M and 134 for `mean-scale` — so expect their ladders to run
slower than 12 h. Rather than scale a guess: start the run and read `it/s` off the first
log line, which appears within a minute.

Three useful budgets:

| what | steps/point | why |
|---|---|---|
| smoke | 2,000 | proves the pipeline end to end; the model is still noise |
| **demo** | **50,000** | beats JPEG clearly; the budget behind the headline numbers |
| full | 300,000+ | approaches published quality; cloud GPU territory |

Warm starting means only the first point pays full price — each later β begins from
the previous one's weights, so it starts from a working codec rather than noise.

**A warm-started point looks worse before it looks better,** and that is not a fault.
The LR warms up linearly over the first 1,000 steps to 1e-4, and the optimiser state is
deliberately *not* inherited across a β change (its second moments were accumulated for a
different objective). So for the first few hundred steps the loss can drift upward while
the model is pulled toward its new rate target. Judge the point on the trend after
warmup and on the `rtcheck` gate line, not on the first four log lines.

---

## 4. The training command

```bash
.venv/bin/python -u -m jpegai.train.runladder --device mps --iterations 50000 --batch 8 2>&1 | tee logs/ladder.log
```

Five rate points — β = 0.002, 0.012, 0.03, 0.075, 0.2 — into
`checkpoints/ladder/beta<value>/final.pt`. One β is one trained model is one point
on the RD curve.

**`--model` selects the architecture, and it defaults to `mean-scale`.** The command above is therefore the single-branch baseline, not the newest
codec. Add `--model` and `--name` to train a later phase, and give each ladder its own
`--name` so they can be compared afterwards:

| step | `--model` | what it runs |
|---|---|---|
| baseline | *(default)* `--model mean-scale` | single-branch RGB baseline |
| two-branch | `--model twobranch` | YCbCr two-branch with fused deconv `h_s` |
| split-hyper | `--model twobranch-split` | residual coding + split hyper decoders (`twobranch-fused` is its ablation) |
| MCM | `--model twobranch-mcm` | 4-stage checkerboard context model (`-mcm2` / `-mcm1` ablations) |
| variable rate | `--model twobranch-vr-mcm` | 4-stage MCM + gain unit (`--stage III` / `--stage IV`) |

An MCM ladder does not have to start from noise. `--warm-start-from` points at
*another ladder* and seeds each rate point from that ladder's **same β** — weights only,
by name, not the optimiser and not the step counter — so MCM initialises as a
near-identity refiner on top of a codec that already learned this exact rate/distortion
trade-off:

```bash
.venv/bin/python -u -m jpegai.train.runladder --model twobranch-mcm --name ladder_p6 \
  --warm-start-from checkpoints/ladder_p5 --device mps --iterations 50000 --batch 8
```

It prints how many tensors landed and how many were initialised fresh (117 / 28 at Tier
A). The same-β cross-ladder seed **wins over** the ordinary intra-ladder warm start; a β
with no matching point in the seed ladder says so and falls back to it. Use
`--warm-start`, never `--resume`, across a change of `--model`: `--resume` also restores
the Adam state, whose parameter groups do not match a different architecture.

For a single point rather than a ladder, `loop.py` takes the checkpoint directly:

```bash
.venv/bin/python -u -m jpegai.train.loop --model twobranch-mcm --beta 0.03 --iterations 50000 \
  --warm-start checkpoints/ladder_p5/beta0.03/final.pt --device mps --batch 8
```

It is safe to stop and restart: finished points are skipped, so a re-run resumes at
the first point that has no `final.pt`. Add `--retrain` to force all of them.

### What to watch

Two lines matter. Every 500 steps:

```
   1,000/50,000  loss   4.5347  bpp 0.5622  psnr  17.46  aux  3903.93  ...
```

`loss` should fall and `psnr` should rise. If `loss` goes to `nan` the run stops
itself and writes `nan.pt` — that file and the last few log lines are what to keep.

Every 2,000 steps, the gate:

```
        rtcheck  act 0.1269  vs est +0.21%  vs est_q +0.21%  ...  yhat exact  ok
```

`vs est_q` is the one to watch: it compares the bytes actually written against what
the entropy model predicts using the σ the coder really indexes with. It should stay
inside ±0.5% and end with `ok`. `vs est` legitimately drifts to about **+1.9%** as
the model trains — that is the cost of JPEG AI's 32-level σ grid, not a bug
(docs/06 §3.1). A **negative** `vs est_q` is the bad sign: it means symbols are
escaping the CDF tables.

At the end, a summary table plus warnings if the ladder is not monotone in β or if
points disagree about which images they were validated on.

---

## 5. The measurement

```bash
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg,webp,avif --neural checkpoints/ladder
```

Writes `results/bench_kodak.{json,md,png}`: the RD curves and the BD-rate table.
Our codec goes through the *same* harness that produced the WebP −16.5% /
AVIF −42.2% anchor numbers — same seven metrics, same BD-rate integration, same
anchor, same cache — because a separate evaluation path for one's own codec is the
easiest way to report a number that is not comparable to anything.

Rate comes from the actual bitstream (`packet_bytes` plus a 4-byte width/height
header), never from the entropy model's estimate, and the decoded image is decoded
from that same bitstream.

Add `--limit 4 --metrics ms_ssim` for a two-minute sanity pass before the full run.

BD-rate needs **at least 4 rate points** and an overlapping bitrate range with the
anchor; with fewer, the table prints `nan` and says why under "Skipped metrics".

### 5.1 Ladder #0's result, and how to read the summary table

Completed 2026-08-28, `mean-scale`, 5 points × 50,000 steps, DIV2K 88-image validation:

| β | λ·255² | est bpp | act bpp | PSNR | gap_q | oor | ŷ exact |
|---|---|---|---|---|---|---|---|
| 0.002 | 130 | 0.3977 | 0.3012 | 28.75 | +0.31% | 0.000% | ✓ |
| 0.012 | 780 | 0.8124 | 0.6462 | 30.92 | +0.17% | 0.000% | ✓ |
| 0.03 | 1951 | 1.1264 | 0.9144 | 32.07 | +0.04% | 0.000% | ✓ |
| 0.075 | 4877 | 1.3719 | 1.1533 | 32.53 | +0.05% | 0.000% | ✓ |
| 0.2 | 13005 | 1.5735 | 1.3525 | 32.71 | +0.04% | 0.000% | ✓ |

**Everything that is a gate, passed.** Monotone in β; every point inside ±0.5% of its
quantised-σ estimate; nothing escaping the CDF tables; `ŷ` bit-exact through the coder at
all five points. That is the coder and the entropy tables cleared across the whole rate
range, which is what this ladder was for.

**`est bpp` and `act bpp` are not the same measurement and should not be differenced.**
`est bpp` is the 8-image DIV2K validation average; `act bpp` is `roundtrip_check` on a
single image. Different content, so the ~20% spread between the columns is content, not
error. The column that *does* measure coder fidelity is `gap_q`, and it is ≤0.31%
everywhere. Compare bpp across ladders only via `runbench` on Kodak.

**One thing to watch in the RD curve: the high-rate end is flattening.** From β=0.03 to
β=0.2 the actual rate rises 48% (0.9144 → 1.3525 bpp) for +0.64 dB. Healthy codecs give
noticeably more than that. Two candidate explanations, and they are distinguishable rather
than a matter of opinion: either 50k steps is not enough for the high-rate points — the
high-β end has the most to learn and is trained last from a warm start — or Tier A's 96
`/16` latent channels are near their capacity, in which case extra rate has nowhere to go.
If it is capacity, `twobranch` (two branches, 96 + 96) should not show the same flattening
at the same rates; if it is training length, it will. Either way it costs BD-rate at the
top of the range, so it matters for the headline number and is worth naming in the report
rather than discovering in the plot.

> **Settled in §5.2, and it was capacity.** The unquantised autoencoder tops out at the
> same 32.3 dB, so the flattening is the transform's width, not the number of steps and
> not the coder. It cost the whole BD-rate comparison, which is why §7 now runs at
> `--tier full`.

### 5.2 Ladder #0's BD-rate, and the measurement that explains it

Run on 2026-08-28, 24 Kodak images, all seven metrics, JPEG anchor. The numbers below are
the **corrected** ones — this table was first published with a global-cubic interpolant
that was wrong by tens of percent, and §5.4 is the post-mortem:

| codec | AVG | ms_ssim | vif | fsim | vmaf | nlpd | psnr_hvs | iw_ssim | overlap |
|---|---|---|---|---|---|---|---|---|---|
| webp | −10.6 | −13.3 | −24.0 | −3.4 | −1.7 | −20.0 | −1.8 | −10.2 | 9/11 |
| avif | −36.1 | −42.3 | −41.2 | −37.7 | −26.5 | −40.7 | −24.6 | −39.5 | 10/11 |
| **jpegai (ladder #0)** | **−0.4** | −31.5 | −3.9 | −29.7 | +30.0 | +3.0 | +37.8 | −8.6 | 4/11 |

**On the paper's seven-metric average ladder #0 ties JPEG, and on fidelity it loses badly.**
It beats JPEG comfortably on the four structural/perceptual metrics (`ms_ssim` −31.5,
`fsim` −29.7, `iw_ssim` −8.6, `vif` −3.9) and loses by about as much on the two that track
pixel error (`vmaf` +30.0, `psnr_hvs` +37.8). Those cancel, which is why the AVG sits at
zero — an average of two opposed effects, not a codec that is uniformly competitive.

The metrics that are *not* in the paper's seven say it plainly, and they are the reason the
rest of this section exists:

| | BD-rate | at matched rate |
|---|---|---|
| `psnr_y` | **+48.6%** | −1.99 dB |
| `psnr_u` | −43.2% | +2.07 dB |
| `psnr_v` | −37.8% | +1.57 dB |
| `psnr` | +28.1% | −1.28 dB |

**Luma is the problem and chroma is already winning.** Note also `overlap`: our five points
span only the bottom 4 of JPEG's 11 quality levels, so every number in the first table is
an average over the low-rate end of the sweep, where a learned codec is at its strongest.
That is a ceiling symptom, not a strength — read it together with what follows.

The RD points say where it goes wrong. Ours against JPEG at matched rate:

| bpp | ours PSNR | JPEG PSNR | ours `psnr_hvs` | JPEG `psnr_hvs` |
|---|---|---|---|---|
| ~0.36 | 28.34 | 28.80 @ 0.42 | 26.71 | 28.34 @ 0.42 |
| ~1.05 | 31.34 | 33.08 @ 1.04 | 32.16 | 35.71 @ 1.04 |
| ~1.5 | 31.98 | 34.52 @ 1.34 | 33.39 | 38.12 @ 1.34 |

Rate rises 42% from 1.07 to 1.52 bpp and buys **+0.64 dB**. That is not a codec that is
merely undertrained, it is a codec against a wall — so the wall was measured rather than
guessed at.

**Where the wall is.** Reconstructing the same images three ways through the β=0.2
checkpoint — the autoencoder with the bottleneck *disabled*, the same thing with the
latent rounded, and the real bitstream:

| | autoencoder (no quantiser) | rounded latent | real bitstream |
|---|---|---|---|
| β=0.03 | 31.90 dB | 31.74 | 31.74 |
| β=0.2 | **32.30 dB** | 32.26 | 32.27 |

With the quantiser switched off and rate therefore infinite, the transforms reach
**32.30 dB**. Quantisation costs 0.04 dB and the entropy coder costs nothing measurable —
consistent with every `gap_q` gate passing. **So no entropy-model or coder work can move
this number, and neither can more β.** The analysis/synthesis pair is the ceiling.

**Why the pair, and which fix applies.** Tier A's `primary_latent: 96` at `/16` maps
16×16×3 = 768 input dimensions onto 96 latent channels: an **8:1** dimensionality
reduction. The optimal *linear* transform at that width — block PCA/KLT on Kodak's own
16×16×3 patches — is the reference:

| latent channels | ratio | optimal linear PSNR | |
|---|---|---|---|
| 96 | 8.0:1 | **30.91 dB** | Tier A, ladder #0 |
| 160 | 4.8:1 | **35.02 dB** | the paper's luma width (`full.yaml`) |
| 192 | 4.0:1 | 37.11 dB | |
| 320 | 2.4:1 | 46.75 dB | CompressAI `mbt2018-mean` M=320 |

Our learned transform reaches 32.30 dB where the best possible *linear* transform of the
same width reaches 30.91 — it is **1.4 dB better than the linear bound**, which is a
transform doing its job. A conv transform sees far more than one 16×16 block, so it
should beat that line, and it does.

So the diagnosis is **width, not steps, and not the coder**: 96 channels cannot exceed
about 32–33 dB however long it trains, and JPEG reaches 34.52 dB at the top of the
comparison range. Tier A was always the reduced tier for CPU development — the mistake
was running the *headline* ladders at it. `full.yaml` already holds the paper's own
160/96, whose linear bound alone (35.02 dB) clears JPEG.

**Ladder #0 is not wasted and should stay in the report.** It is the `tierA` single-branch baseline,
Tier A, every gate on it is clean, and the three measurements above are a better piece of
evidence than a curve that happened to work: the bottleneck was located, not guessed.

### 5.3 Ladder #1 confirms it: +2.12 dB at matched rate

`ladder_p5` (`twobranch-split`, `--tier full`, 5 × 50k steps) finished 2026-08-29. Both
ladders validate on the same 100 DIV2K images at the same step count, so their summary
columns compare directly — and the second and third rows below are the measurement that
settles §5.2, because they are at the *same rate*:

| β | ladder #0 — Tier A | ladder #1 — tier full | Δ psnr |
|---|---|---|---|
| 0.002 | 0.3012 bpp → 28.75 dB | 0.4417 bpp → 29.03 dB | +0.28 |
| 0.012 | 0.6462 → 30.92 | 0.7225 → 31.80 | +0.88 |
| 0.03 | 0.9144 → 32.07 | 0.9831 → 33.52 | +1.45 |
| 0.075 | 1.1533 → 32.53 | **1.3445 → 34.83** | +2.30 |
| 0.2 | **1.3525 → 32.71** | 1.7752 → 35.81 | +3.10 |

Read the two bold rows against each other: **1.3525 bpp → 32.71 dB versus 1.3445 bpp →
34.83 dB**, so at the same rate tier full is worth **+2.12 dB**. That is not an
extrapolation from the quantiser-disabled ceiling in §5.2 — it is a real bitstream at a
matched rate.

The saturation is equally visible. From β=0.03 to β=0.2, ladder #0 buys **0.64 dB for 48%
more rate**; ladder #1 buys **2.29 dB**. Ladder #0's last three points are the 32.3 dB wall
drawn in its own summary table. §5.2's diagnosis was right, and the fix was the tier.

**Ladder #1's own BD-rate on Kodak**, same 24 images and same JPEG anchor as §5.2:

| codec | AVG | ms_ssim | vif | fsim | vmaf | nlpd | psnr_hvs | iw_ssim | overlap |
|---|---|---|---|---|---|---|---|---|---|
| **jpegai (ladder #1)** | **+1.8** | −26.2 | −4.2 | −16.6 | +28.1 | +6.3 | +30.4 | −5.6 | 6/11 |

The AVG moved the *wrong* way against ladder #0's −0.4, and that comparison is invalid —
see §5.4. What is valid is the per-metric structure at a wider overlap, and the luma/chroma
split against §5.2's:

| | ladder #0 (tier A) | ladder #1 (tier full) | at matched rate |
|---|---|---|---|
| `psnr_y` | +48.6% | **+28.2%** | −1.46 dB |
| `psnr_u` | −43.2% | **−54.6%** | +2.84 dB |
| `psnr_v` | −37.8% | **−47.0%** | +2.48 dB |
| `psnr` | +28.1% | **+14.0%** | −0.72 dB |

Tier full **halved the luma deficit** (+48.6 → +28.2%) and widened an already large chroma
lead. Overall plain-PSNR BD-rate went +28.1 → +14.0%. Every one of these is a fidelity
metric, none of them saturates, and none of them was affected by the §5.4 bug — so this is
the cleanest read available on what the tier change bought.

Against the anchors on the same axis, which is what makes the split concrete:

| | `psnr_y` | `psnr_u` | `psnr_v` |
|---|---|---|---|
| webp | −31.6% | −33.3% | −34.8% |
| avif | −43.7% | −59.1% | −56.9% |
| **ladder #1** | **+28.2%** | **−54.6%** | **−47.0%** |

Our **chroma is already at AVIF's level** and comfortably past WebP's. Our **luma is behind
JPEG**, in a field where both anchors are 30–44% ahead of it. Nothing about the training
recipe or the entropy coder is specific to one plane, so a 75-point spread between the two
branches is a statement about the branches themselves.

It also says exactly where the remaining deficit lives. **Luma is the weak branch**, by
1.46 dB at matched rate, while chroma is 2.5–2.8 dB ahead. That is precisely what ladder #3
attacks: `twobranch-mcm` adds the multi-stage context model to `branch_y` only (28 fresh
tensors, all under `branch_y.mcm`, confirmed in its warm-start log). The 4–9% claim it has
to clear is a *relative* one against ladder #1, and the metric that has room to move it is
`psnr_y`.

Both tables above now come out of `runbench` directly, under
**`PSNR BD-rate vs jpeg (diagnostic, not in AVG)`**, so they do not have to be recomputed by
hand for each ladder.

Two gate warnings on this ladder, and they are a separate bug that does not touch the
numbers above:

```
WARNING: the coder/table gate failed at beta 0.002 (-3.30%)
WARNING: a stream disagrees with its own entropy table at beta 0.012 (z_uv +104 B, +4.9%),
         0.03 (z_uv +109 B, +9.5%)
```

The named stream is `z_uv`, the *chroma* hyper-latent, and the gate history across all four
ladders points at the same place:

| ladder | model | `gap_q` per β |
|---|---|---|
| `ladder` | mean-scale | +0.31 +0.17 +0.04 +0.05 +0.04 |
| `ladder_cpu3k` | mean-scale | +0.29 +0.21 +0.13 |
| `ladder_tb3k` | twobranch | **+1.29 +1.85 +2.24** |
| `ladder_p5` | twobranch-split | **−3.30** +0.28 +0.20 +0.05 +0.03 |

Both mean-scale ladders pass at every point; both two-branch ladders fail. So it is the
chroma-branch hyper entropy model's `update()` disagreeing with its `forward()`, not the
rANS layer and not a rate-dependent effect — `ladder_tb3k` fails at *every* β, including
ones where `ladder` passes at the same β.

Why it does not invalidate ladder #1: `exact` is `True` at all five points, so the coder is
lossless and the psnr column is exact; and BD-rate is computed from **bytes actually
written**, never from the estimate. The gate compares actual against what the model
predicted, and it is the actual that is reported. A mismatch means the model is
miscalibrated, not that the curve is wrong. It also cancels in the MCM claim, which is
measured with `--anchor ours-ladder_p5` and so shares the bug on both sides.

### 5.4 The BD-rate harness was wrong, and both headline numbers moved

Ladder #1's first reported AVG was **+20.6%**, and ladder #0's was **+15.6%**. Both were
artefacts of the interpolant, not of the codec. Corrected:

| | as first reported | corrected | overlap |
|---|---|---|---|
| ladder #0, tier A | +15.6% | **−0.4%** | 4/11 |
| ladder #1, tier full | +20.6% | **+1.8%** | 6/11 |
| webp | −15.3% | −10.6% | 9/11 |
| avif | −41.0% | −36.1% | 10/11 |

**How it was caught.** `fsim` read **+56.0%** for ladder #1 — meaning we supposedly need 56%
more bits than JPEG for the same FSIM. Hand-interpolating JPEG's `fsim` curve at our five
quality levels showed we use *fewer* bits at every one of them. A sign error that large is
not a tuning question, so the interpolant was the suspect.

**The cause.** `bdrate.py` fitted one cubic polynomial to (quality → log rate) across each
codec's whole range, then integrated over the overlap. That is Bjøntegaard's original 2001
recipe and it is fine for PSNR, which really is close to cubic in log-rate. It is not fine
for the four *saturating* metrics in the paper's seven: `ms_ssim`, `fsim` and `iw_ssim` all
crowd into the last 1% of their range, so quality is near-vertical in log-rate at the top
and gentle at the bottom. One cubic cannot be both. And because a global fit is global,
anchor points **outside** the integration window pull the polynomial **inside** it — so with
only partial overlap, JPEG's 3.7 bpp point was helping decide a number computed at 1 bpp.

**The fix.** Monotone piecewise cubic (PCHIP), which interpolates the measured points
exactly, never overshoots between them, and is local — a point outside the overlap cannot
influence the integral inside it. It is what the JVET common test conditions moved to, for
this reason. Three interpolants on ladder #1:

| metric | global cubic | PCHIP | linear |
|---|---|---|---|
| `fsim` | **+56.0%** | −16.6% | −11.0% |
| `ms_ssim` | −1.1% | −26.2% | −21.5% |
| `iw_ssim` | +12.5% | −5.6% | −1.9% |
| `psnr_hvs` | +30.9% | +30.4% | +30.6% |

Two independent local methods agree to a few percent; the cubic is the outlier, and *only*
where the curve saturates. `psnr_hvs` does not saturate and is stable across all three —
which is why every fidelity number in §5.2 and §5.3 survived unchanged, and why the width
diagnosis never depended on the broken code.

**The regression test is an invariance, not a golden value.** Four synthetic anchor sweeps
that pass through the integration window identically and differ only in how far *below* it
they extend must give the same BD-rate; the truth is −50% by construction. PCHIP spreads
**0.04** points across the four and lands within 0.2 of −50; the cubic spreads **17.08**.
That is in `tests/test_eval.py` and in `python -m jpegai.eval.bdrate`, which keeps the old
cubic as an executable footnote so the comparison stays runnable.

**Re-deriving the reports cost nothing.** The JSON holds the measurement — bpp and every
metric, per codec per quality — and BD-rate is a pure function of it, so a changed
*analysis* does not need a changed *measurement*:

```bash
.venv/bin/python -m jpegai.eval.runbench --rerender bench_p5
```

That rewrites `results/bench_p5.{md,png}` in about a second, with no encoding, no metric
computation, and no need for libjpeg/webp/avif or the images to still be present. A test
asserts it produces the same numbers as the full run, so the cheap path cannot silently
become a second, different answer.

**What is still not fixed: overlap.** The `overlap` column is new and it is the real
remaining caveat. Ladder #1's five points cover 6 of JPEG's 11 quality levels, ladder #0's
cover 4 — so each AVG is an average over its own slice of the sweep, and **the two are not
comparable to each other**. Ladder #0's −0.4 looks better than ladder #1's +1.8 only
because ladder #0's slice is narrower and sits lower, where learned codecs win. This is why
§5.3 compares the two ladders at *matched rate* instead, and why `runbench` now prints a
`thin` warning under 70% coverage. The fix is lower-β ladder points, not a different
interpolant: our lowest Kodak point is 0.4833 bpp against JPEG's 0.2555 and AVIF's 0.1119.
Two extra points at β ≈ 0.0005 and 0.001 would bring coverage to roughly 9/11.

---

## 6. If something goes wrong

| symptom | cause | fix |
|---|---|---|
| `ModuleNotFoundError: torch` | using system python | use `.venv/bin/python` |
| `WARNING: DataLoader workers unavailable` | macOS shared-memory manager blocked | harmless, already falls back to 0 workers |
| `WARNING: validation set ... is empty` | §1.3, now fixed permanently — 100/100 images | re-run the salvage command |
| `WARNING: points were validated on DIFFERENT image sets` | the validation directory changed mid-ladder | see §1.3; retrain the ladder, or read only its `act bpp` column |
| `nan` loss | learning rate or a bad batch | keep `checkpoints/*/nan.pt` and the log |
| `vs est_q` drifts past ±0.5% | entropy tables and coder disagree | capture the log — this is a real bug, not tuning |
| BD-rate is `nan` | fewer than 4 points, or no rate overlap | train more points, or widen the β range |
| `NOTE: these curves span only part of the anchor's quality range` | the ladder's top β does not reach the anchor's top quality | train **lower**-β points; the number printed is still honest, but it averages over a slice — see §5.4 |
| a BD-rate whose sign is impossible | a pre-2026-08-29 checkout with the global-cubic fit | pull §5.4's `bdrate.py`; verify with `python -m jpegai.eval.bdrate` |

---

> **Note on `roundtrip_check` and `delta_beta_check`:** Earlier revisions skipped
> multiplying residuals by `m` in `roundtrip_check` for gain-unit checkpoints and
> double-counted `gain_offset` (while reading `beta_sat_low` from `+702`) in
> `delta_beta_check`. Both are fixed in `jpegai/train/loop.py`. On `p8_vr_mcm_IV`
> (`kodim01`, CPU), `gap_q_pct` now reads **`+0.06%`** (was `+0.36%`), `beta_sat_high`
> **`0.18%`** (was `3.29%`), and `beta_sat_low` **`45.42%`** at `Δβ = -1069`.
>
> **Note on VVC anchors & CUDA logs:** Existing VVC benchmark JSONs under `results/` were
> encoded with `ffmpeg`'s default BT.601 conversion before `jpegai/eval/codecs.py` switched to
> BT.709; clear cached VVC entries before re-running VVC benchmarks. Also note that
> `p8_vr_mcm_III/IV` stored `y_exact = False` / `beta_exact = False` (`beta_maxerr = 3.48`)
> on CUDA while remaining bit-exact on CPU, `cloud_ladder_p3f.log` recorded a mid-run spike
> (`yhat ERR 3.46e+08`) plus two non-exact `final.pt` checkpoints (`beta0.03`, `beta0.075`),
> and `ladder_p6/beta0.0002` finished slightly above the gate (`+0.56%`, `z_uv +2.6%`).

## 7. The training ladders, and what each cost

Every criterion that can be checked without trained weights is covered by **588 pytest tests**
(bare `.venv/bin/pytest` works via `pythonpath = .` in `pytest.ini`), 210 self-test checks,
and 215 with a checkpoint. Turning each RD criterion into a number was GPU work — run on a
rented cloud GPU box for the full-width and longer runs.

**§5.2 decided what to spend that time on.** Every headline ladder ran at **`--tier full`**
(the paper's 160/96 latent widths), because Tier A's 96 channels cap reconstruction at
~32.3 dB while JPEG reaches 34.5 dB inside the comparison range. Tier A ladders would all
have hit the same wall, and MCM's contribution would have been measured against it rather
than against split-hyper.

Tier full cost **1.58×** a Tier A step for `mean-scale` and **2.14×** for
`twobranch-mcm` (measured, CPU, batch 2 / 256 px). Against the 5.87 it/s on MPS
in §3 that worked out to:

| `--tier full --model` | it/s | per point | per 5-point ladder |
|---|---|---|---|
| `mean-scale` | ~3.7 | ~3.8 h | **~19 h** |
| `twobranch-split` | ~3.0 | ~4.6 h | **~23 h** |
| `twobranch-mcm` | ~2.7 | ~5.1 h | **~26 h** |

The real `it/s` prints on the first log line of any rerun.

| # | ladder | `--model` | result |
|---|---|---|---|
| 0 | `ladder` | `mean-scale` | `tierA` baseline — 5/5 clean, −0.4% vs JPEG at 4/11 overlap; §5.2 |
| 1 | `ladder_p5` | `twobranch-split` | split-hyper RD — +1.8% vs JPEG, +2.12 dB over #0 at matched rate (§5.3); also the seed for #3 |
| 3 | `ladder_p6` | `twobranch-mcm` | fixed nine-point ladder, −21.4% AVG vs JPEG at 8/11 (`results/p6_9pt.md`); warm-started from #1 (`beta0.0002` final gate `+0.56%`) |
| 5 | `ladder_p6a` | `twobranch-mcm1` | stage-count ablation; clean matched-budget three-way is `results/p6_200k_3way.md` |
| 6 | `ladder_p3f` | `mean-scale` | `tier full` single-branch baseline (`beta0.03`/`0.075` saved `y_exact = False` on CUDA) |

Ladders #2 (`twobranch`) and #4 (`twobranch-fused`) were not run as standalone ladders: the
two-branch-vs-RGB and fused-vs-split paths are wired into the harness but were not needed as
separate head-to-heads once the variable-rate checkpoint (`p8_vr_mcm_IV`) became the
headline model. Order mattered for one reason — #1 before #3, because #3 warm-starts from it.
The MCM claim is *relative*, a BD-rate that `--anchor ours-ladder_p5` computes directly, so
it does not depend on either curve beating JPEG; #6 gives the absolute number against JPEG.

Then the measurement, once per ladder, plus one combined run for the report:

```bash
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg,webp,avif --neural checkpoints/ladder_p6
```

### 7.1 The sequence that produced the ladders

The baseline BD-rate (step 1) was in hand from §5.2; pre-flight (step 2) ran before every
long job; step 3 ran before step 4, because #3 warm-starts from #1; each measurement (step 6)
was CPU-only and safe to run alongside a training job.

**1. The Tier A baseline BD-rate — §5.2.** `results/bench_kodak.{json,md,png}`.

**2. Pre-flight before every long run (30 s).**

```bash
.venv/bin/pytest
.venv/bin/python -m jpegai.models.selftest --device mps
.venv/bin/python -m jpegai.models.selftest --device cpu --checkpoint checkpoints/p8_vr_mcm_IV/final.pt
```

**3. Ladder #1 — `twobranch-split` at `tier full` (~23 h). The seed for #3, so it ran first.**

```bash
.venv/bin/python -u -m jpegai.train.runladder --tier full --model twobranch-split --name ladder_p5 --device mps --iterations 50000 --batch 8 2>&1 | tee logs/ladder_p5.log
```

**4. Ladder #3 — `twobranch-mcm`, the fixed-rate headline (~26 h), warm-started from #1.**

```bash
.venv/bin/python -u -m jpegai.train.runladder --tier full --model twobranch-mcm --name ladder_p6 --warm-start-from checkpoints/ladder_p5 --device mps --iterations 50000 --batch 8 2>&1 | tee logs/ladder_p6.log
```

Expect `warm start from ladder_p5/beta<β>` on every point, and a `tensors loaded /
initialised fresh` line. A point that says *falling back to the intra-ladder warm start*
found no `final.pt` at that β in ladder #1 — it still trains, just from a worse start.

**5. Ladder #6 — the `tier full` `mean-scale` baseline (~19 h), the same-tier reference.**

```bash
.venv/bin/python -u -m jpegai.train.runladder --tier full --model mean-scale --name ladder_p3f --device mps --iterations 50000 --batch 8 2>&1 | tee logs/ladder_p3f.log
```

**6. Measure (~15 min each, CPU, safe to run while a ladder trains).** One run per
question, each with its own `--out` so nothing overwrites anything:

```bash
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg,webp,avif --neural checkpoints/ladder_p6 --out bench_p6_vs_jpeg
```

The MCM claim is *relative*, and `--neural` takes several ladders so BD-rate can be
computed phase-against-phase instead of only against JPEG:

```bash
.venv/bin/python -m jpegai.eval.runbench --codecs jpeg --neural checkpoints/ladder_p5,checkpoints/ladder_p6 --anchor ours-ladder_p5 --out bench_mcm_gain
```

That prints `ours-ladder_p6` against `ours-ladder_p5` directly — the 4–9% MCM number.
The same shape gives the two-branch-vs-RGB claim (`--neural checkpoints/ladder_p3f,checkpoints/ladder_p4
--anchor ours-ladder_p3f`) and the report's combined figure (all ladders in one
`--neural`, `--anchor jpeg`).

**7. The ablations, if there is time.** `ladder_p5f` (`twobranch-fused`), then
`ladder_p6a` twice (`twobranch-mcm2` and `twobranch-mcm1`, each with its own `--name`).

### 7.2 What the first tier-full point confirmed

The point of moving tiers was the ceiling, so the first tier-full point was the gate on the
rest. When `ladder_p5/beta0.2` finished it read **35.81 dB**, against 32.71 at Tier A for the
same point — so width was the binding constraint, as §5.2 concluded, and at matched rate the
move was worth +2.12 dB (§5.3). The decision rule it was read against:

* **≥35 dB** — width was the binding constraint. The remaining ladders are worth their
  wall-clock.
* **32–34 dB** — width helped but 50k steps is the limit; the model is 2.6× larger and needs
  longer. `--iterations` goes up before the rest.
* **≈32.7 dB, unchanged** — width was *not* the constraint and §5.2's conclusion is wrong;
  nothing below matters until that is understood.

Stopping and restarting any ladder is safe: finished points are skipped, so a re-run picks up
at the first β with no `final.pt`. Add `--retrain` to force all of them.
