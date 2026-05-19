# bongsweat

> Began as an experiment to make digital equivalents of splatter vinyls
> for the [lp](https://github.com/dkoch84/lp) music player. Became its
> own science project.

Deep-zoom Mandelbrot fractal renderer. Targets Robert Munafo's published
"ordinary view" series at the period-2123 nucleus
(`-1.7686678628374888126274194700 + 0.0016455805468202094303259000 i`),
zooming as deep as `2.7×10⁻²²`. Renders gold-standard 9000×9000 PNGs on
AMD/NVIDIA GPUs via PyTorch.

Used as a vinyl-record texture source by the `lp` music player.

## Current gold renders

| | |
|---|---|
| **deep5** — *Pastel Coral* (image-9 family, zoom 2.7×10⁻²²) | **deep6** — *Rainbow Atoll* (image-11, zoom 8×10⁻⁹, period-101 nucleus) |
| ![deep5](configs/deep5_v1.png) | ![deep6](configs/deep6_v1.png) |
| **deep7** — *Magenta Flower* (image-12, zoom 7×10⁻¹⁷) | |
| ![deep7](configs/deep7_v1.png) | |

Archived (back burner, not iterated):

| | |
|---|---|
| **deep3** — image-8 reference | **deep4** — image-10 reference |
| ![deep3](configs/deep3_archived.png) | ![deep4](configs/deep4_archived.png) |

Each config is reproducible end-to-end from its JSON (see `configs/README.md`).

## Algorithm

### 1. Perturbation theory

At zoom 10⁻²² the pixel pitch is ~10⁻²⁴, well below float64's ~15-digit
precision — adjacent pixels would have bit-identical `c` values. The
escape iteration must run in higher precision, but doing the *whole image*
in mpmath is intractable (millions of pixels × hundreds of thousands of
iters).

Perturbation theory splits the work:

- Pick the image center `C`. Compute its full reference orbit `Z_n` at
  ~46 digits of precision with mpmath. This is `O(max_iter × digits²)` —
  a few seconds.
- For each pixel `c = C + δc`, write the orbit as `z_n = Z_n + δz_n`.
  Substituting into `z_{n+1} = z_n² + c` gives:
  ```
  δz_{n+1} = 2·Z_n·δz_n + δz_n² + δc
  ```
- Both `Z_n` (bounded ≤ 2) and `δz_n` (small offset) fit in float64.
  Iterating the δ-recurrence is fast and runs vectorized on GPU.

So mpmath runs once for the reference orbit; everything else is float64.

### 2. Ordinary view = dwell + binary decomposition + DEM

Munafo's "ordinary view" composites three layers:

- **Dwell** — escape iteration count, mapped through a color palette.
- **Binary decomposition** — at escape, the sign of `imag(z)` produces a
  per-pixel light/dark variation within each dwell band. This gives the
  characteristic "checker/dotted" texture. Requires a *large* escape
  radius (we use `|z|² > 10¹²`) so the imaginary component carries real
  information rather than noise.
- **DEM** — distance-estimator method traces thin dark lines along the
  Mandelbrot boundary. Track `dz/dc` alongside `z` and estimate
  boundary distance as `|z|·log|z| / |D|`.

The renderer (`deep_zoom_munafo.py`) wraps any base palette with
`munafo_ordinary()` to add the binary-decomp texture + DEM lines on top.

### 3. Glitch detection

Where `|Z_n + δz_n| ≈ 0` the linearization breaks down. Detect:
```
|Z_n + δz_n| < |δz_n| · 1e-3   →  glitched
```
Glitched pixels are flagged but not currently re-rendered with a fresh
reference (that's "Plan A" rebasing — not implemented). At very deep
zooms (`6×10⁻²⁰`, `7×10⁻¹⁷`) ~3-4% of pixels glitch.

### 4. Newton's method for centering

`find_nucleus.py` Newton-iterates to find the exact `c` where
`f^N(0, c) = 0` for some period N. Used to lock onto a mu-atom nucleus
so the mini-Mandelbrot island sits dead-center in the disc (rather than
Munafo's off-center framing — see deep6's config description).

The full algorithm reference, including atom-domain coloring, glitch
rebasing, and DEM derivation, is in [MUNAFO_ALGORITHMS.md](MUNAFO_ALGORITHMS.md).

## Source-image mappings

Each render targets a specific Munafo source image. Source images live
on Munafo's site (<https://mrob.com/pub/muency/>) — not bundled here.
The parameters below are Munafo's published values to the digit and are
the authoritative recipe for future iteration:

| render | center                                                                            | radius     | NMax   |
|--------|-----------------------------------------------------------------------------------|------------|--------|
| deep3  | `-1.768667862837 + 0.001645580546 i`                                              | `1×10⁻⁷`   | 50000  |
| deep4  | `-1.7686678628374888126274195 + 0.0016455805468202094303259 i`                    | `6×10⁻²⁰`  | 20000  |
| deep5  | `-1.768667862837488812627419470 + 0.001645580546820209430325900 i`                | `2.7×10⁻²²`| 200000 |
| deep6  | `-1.76866786283749 + 0.00164558054682 i`                                          | `8×10⁻⁹`   | 50000  |
| deep7  | `-1.7686678628374888126274 + 0.0016455805468202094303 i`                          | `7×10⁻¹⁷`  | 20000  |

Locked gold renders (deep5, deep6, deep7) may deviate intentionally from
these centers — for example deep6 is re-centered on the period-101
nucleus so the Mandelbrot island sits dead-center. The exact `center_re`
/ `center_im` actually used is in each config's JSON; the table above is
the **original Munafo recipe** to return to when iterating.

## Configs

The render-recipe lives in `configs/*.json`. Each file pins coordinates,
zoom, palette, and overlay so renders are reproducible. See
[configs/README.md](configs/README.md) for the schema and palette types.

## Dependencies

```
pip install mpmath numpy pygame-ce torch pillow
```

For AMD GPU acceleration (~50× speedup over CPU at deep zooms), install
PyTorch with ROCm:

```
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0
```

## Files

- **`deep_zoom_munafo.py`** — Main module. Perturbation engine (CPU + GPU),
  palette factories (`palette_narrow_rings`, `palette_lut_cyclic`),
  `munafo_ordinary` overlay wrapper, `render_from_config()` loader.
- **`deep_zoom_lut.py`** — Older LUT-only renderer, kept for reference.
- **`find_nucleus.py`** — Newton's method for mu-atom nuclei.
- **`configs/`** — JSON render recipes + their PNG snapshots.
- **`MUNAFO_ALGORITHMS.md`** — Math/algorithm deep dive.
- **`MUNAFO_PLAN.md`** — Original plan + mappings reference.

## Run

```
SDL_VIDEODRIVER=dummy LP_SIZE=900 LP_GPU=1 python deep_zoom_munafo.py
```

Or render a specific config:

```python
import json
from deep_zoom_munafo import render_from_config
render_from_config(json.load(open('configs/deep7_v1.json')))
```
