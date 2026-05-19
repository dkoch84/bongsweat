# Algorithms reference: deep-zoom Mandelbrot rendering

Math and code patterns referenced by `MUNAFO_PLAN.md`. Already-working pieces are marked **(working)**; the rest is what the plan implements.

## 1. Standard Mandelbrot iteration

For each pixel c ∈ ℂ:
```
z_0 = 0
z_{n+1} = z_n² + c
```
Pixel "escapes" when |z_n| > 2. Iteration count `n` is the dwell. Pixels that don't escape after `max_iter` are interior.

## 2. Smooth iteration count

For better color gradients, use:
```
smooth = n + 1 - log₂(log|z_n|)
```
This gives a continuous value across pixels (avoids banding).

## 3. Perturbation theory **(working)**

### Why
Float64 has ~15 significant digits. At zoom 10⁻²⁰, pixel scale is ~10⁻²² — way below resolution. Two adjacent pixels' c values become bit-identical.

### How
Pick image-center C and compute its orbit `Z_n` at high precision (mpmath, ~46 digits). Then for any pixel c = C + δc, write `z_n = Z_n + δz_n`.

Substituting `z_{n+1} = z_n² + c`:
```
δz_{n+1} = 2·Z_n·δz_n + δz_n² + δc
```
Both `Z_n` (bounded ≤ 2) and `δz_n` (small) fit in float64. All pixel iteration runs vectorized in float64. Only the reference orbit needs mpmath.

### Cost
- Reference orbit: O(max_iter × digits²) — slow but only once. ~3s for max_iter=200000 at 46 digits.
- All pixels: O(max_iter × n_pixels) in vectorized numpy. ~50s for 200k iters × 360k pixels.

### Reference implementation
See `_compute_reference()` and `render_perturbation()` in `/tmp/deep_zoom.py`.

### Glitch
Where `|Z_n + δz_n| ≈ 0` the linearization breaks. Detection:
```
|Z_n + δz_n| < |δz_n| * 1e-3   →  glitched
```
Glitched pixels are flagged but not currently re-rendered. Risk Plan A handles them via rebasing.

## 4. Active-pixel compaction **(working)**

After many iterations, most pixels have escaped. Iterating over all 360k pixels every step wastes work. Instead, keep an active-index list; remove escaped pixels from active. Big speedup once 90%+ have escaped.

```python
active_idx = np.arange(n_pix, dtype=np.int64)
# ... in loop, after detecting escaped pixels:
keep = ~escaped
active_idx = active_idx[keep]
dz_active = dz_active[keep]
dc_active = dc_active[keep]
```

## 5. Distance Estimator Method (DEM)

### Math
Track derivative `D_n = dz_n/dc` alongside `z_n`. The recurrence:
```
D_{n+1} = 2·z_n·D_n + 1
D_0 = 0
```
At escape, the distance from c to the Mandelbrot boundary is approximately:
```
dist ≈ |z| · log|z| / |D|
```
where `|z|` is the value at the escape iteration.

### Perturbation form
For perturbation, track `D = D_ref + dD` where `D_ref` is the reference-orbit derivative and `dD` is the per-pixel perturbation. Recurrence:
```
dD_{n+1} = 2·(Z_n + δz_n)·dD_n + 2·δz_n·D_ref_n
D_ref_{n+1} = 2·Z_n·D_ref_n + 1
```
At escape: `|D| = |D_ref + dD|`.

### Rendering
A pixel is "on the boundary" if `dist < pixel_radius` where `pixel_radius = 2·radius/image_size`. Anti-aliased ramp gives thin smooth dark lines.

### Status
**(working)**: derivative tracking exists in `render_perturbation()` (only when `want_dem=True`).
**Plan fixes**: use the proper pixel-radius cutoff for darkness (currently darkens too broad).

## 6. Atom-domain coloring (Munafo's distinctive technique)

### What an atom-domain is
The Mandelbrot set has infinitely many embedded "mu-atoms" — mini-Mandelbrots within Mandelbrots. Each mu-atom has a period N: orbits in its interior cycle through z=0 every N iterations.

The **atom-domain** of a mu-atom is the region around it where orbits get pulled toward the mu-atom's periodic point z=0 (even if the orbit eventually escapes). Pixels in different atom-domains are pulled toward different mu-atoms — this gives the natural pixel-level partition that produces the "checkered" appearance.

### Detection — multi-threshold pass tracking

For each pixel, track first iteration n at which `|z_n|` crosses each of several decreasing thresholds:
```
THRESHOLDS = [1.0, 0.1, 0.01, 0.001]
```
A pixel is captured by some mu-atom iff it crossed the tightest threshold. The first iteration n at which this crossing happened equals the period N of that mu-atom (approximately; might be 2N or 3N if the orbit takes multiple cycles to settle).

### Why the tightest threshold
- Loose threshold (|z| < 1): every orbit crosses this trivially during oscillation. Doesn't identify mu-atom association.
- Tight threshold (|z| < 0.001): only orbits that genuinely settle near a mu-atom's z=0 cross this. The crossing iteration is the mu-atom period.

### Coloring

Munafo assigns specific colors to specific period multiples. From his caption on `image-3.png`:
> *"each domain has a mu-atom whose period is a multiple of 101: salmon for period 202, brown for period 303"*

So the color LUT is keyed on `atom_period`, with entries for 101, 202, 303, ... Pixels not in any atom-domain (didn't cross tight threshold) get the "background" color.

### Period-multiplier mapping for vectorization

For an influencing nucleus of period N (101 for image 6 area, 2123 for images 4/5/7 area):
```python
mult = round(atom_period / N)
deviation = abs(atom_period - mult * N)
captured = (deviation < N * 0.1) & (mult >= 1)  # 10% tolerance
```
Lookup color by `mult`.

## 7. Newton's method for finding mu-atom nuclei **(working)**

To center an image on a specific mu-atom (so the mini-Mandelbrot island appears in the disc center), find the c for which `f^N(0, c) = 0` (iteration from z=0 returns to z=0 after exactly N steps).

### Math
Newton iteration:
```
c_{k+1} = c_k - f^N(0, c_k) / d/dc f^N(0, c_k)
```
Compute the derivative simultaneously:
```
z_0 = 0,    dz_0/dc = 0
z_{k+1} = z_k² + c
dz_{k+1}/dc = 2·z_k·(dz_k/dc) + 1
```
After N steps, `z_N` is the residual and `dz_N/dc` is the derivative for the Newton step.

### Used for
- Image 6 centering: refined the period-101 nucleus from Munafo's coordinates.
- Image 5 centering: confirmed Munafo's coordinates are very close to the period-2123 nucleus.

### Reference implementation
`/tmp/find_nucleus.py`.

## 8. Glitch rebasing (Risk Plan A)

If perturbation breaks down in some region (large `|δz|/|Z|`), the standard fix is to pick a pixel from inside that glitched region as a NEW reference, compute its orbit at high precision, then re-render the glitched region using the new reference.

This is what Kalles Fraktaler and other production deep-zoom renderers do. Documented but not currently implemented.

## 9. Coordinate notes **(working)**

The Munafo deep-zoom point used for all 5 images:
```
center_re = '-1.7686678628374888126274194700'
center_im =  '0.0016455805468202094303259000'
```
Image 5 uses these directly — its orbit stays bounded for 200k+ iterations (the point is essentially the period-2123 nucleus).

For image 6 (the period-101 island), the Newton-refined nucleus:
```
center_101_re = '-1.7686678629886755496535951786696732'
center_101_im =  '0.0016455802751463287078587337896010178'
```

## References

- Robert Munafo's Mu-Ency: <https://mrob.com/pub/muency/>
- DEM derivation: <https://mrob.com/pub/muency/distanceestimator.html>
- Atom-domain explanation: <https://mrob.com/pub/muency/atomdomain.html>
- Perturbation theory for Mandelbrot deep-zoom (KallesFraktaler docs)
