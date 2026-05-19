# Plan: Munafo-style "ordinary view" rendering (REVISED)

## Critical correction (2026-05-11 late evening)

After fetching Munafo's documentation pages, the LEFT panels of the reference images use the technique he calls **"ordinary view combining dwell, binary decomposition and distance estimator information"**. NOT atom-domain coloring (which is the RIGHT panels — a different visualization).

This is much simpler than the atom-domain plan and explains why my previous attempts produced flat colors. Binary decomposition gives the per-pixel "dotted" variation I was trying to reproduce.

## What "ordinary view" actually is

Three layers stacked:

1. **Dwell** — escape iteration count, mapped through a smooth color palette (banded). This is what I already do in the LUT renderer.
2. **Binary decomposition** — at escape, check sign of `imag(z)`. Within each dwell band, pixels with `Im(z) > 0` get the *light* variant of that band's color, pixels with `Im(z) ≤ 0` get the *dark* variant. **This produces the checkered texture.**
3. **Distance estimator (DEM)** — thin dark lines along the Mandelbrot boundary.

That's it. Atom-domain coloring with salmon/brown/purple-per-period is a completely different visualization (the right panels of Munafo's image pairs).

## Key implementation requirement

For binary decomposition to work, the escape radius needs to be LARGE — not the usual `|z|² > 4` test. Munafo says "very large escape radius" — common values: `|z|² > 1e10` or larger. With small escape radius (|z| just barely > 2), the imaginary component of z at escape is essentially noise. With large radius, `imag(z)` carries meaningful information about the orbit's escape direction.

## Phase 1 — Increase escape radius + track imag at escape (15 min)

### Change in `render_perturbation` (in `munafo_work/deep_zoom_munafo.py`)

```python
# Old:
escaped = mag2 > 4.0
last_z_abs_flat[esc_idx] = z_mag[escaped]

# New:
ESCAPE_R2 = 1e12  # |z|² > 1e12 → |z| > 10^6
escaped = mag2 > ESCAPE_R2
last_z_abs_flat[esc_idx] = z_mag[escaped]
last_z_imag_flat[esc_idx] = z.imag[escaped]   # NEW: store imag at escape
```

Add `last_z_imag_flat` allocation alongside the existing `last_z_abs_flat`.

Return both in the result dict:
```python
return {
    'iters': iters, 'smooth': smooth, 'glitched': glitched,
    'max_iter': max_iter, 'last_z_imag': last_z_imag,
    'dem_distance': dem_distance,
}
```

Also bump max_iter on each image so the larger escape radius doesn't truncate orbits early. Most should still escape; pixels that don't get the interior color.

### Verification

Render image 6 with the existing LUT palette but with the new larger escape radius. Should look ALMOST identical to the old LUT render (escape radius doesn't affect color much for smooth-iter palettes). If it broke something, debug here before continuing.

## Phase 2 — Binary decomposition palette wrapper (30 min)

```python
def munafo_ordinary(base_palette_fn, dem_strength=0.7):
    """Munafo's 'ordinary view' = base palette + binary decomp + DEM.
    base_palette_fn returns (r,g,b) per pixel from smooth/max_iter."""
    def _wrapped(result):
        smooth = result['smooth']
        max_iter = result['max_iter']
        last_z_imag = result['last_z_imag']
        dem_distance = result['dem_distance']

        # Base color from existing LUT palette
        r, g, b = base_palette_fn(smooth, max_iter)

        # Binary decomposition: lighten if Im(z) > 0, darken if Im(z) <= 0
        # Strength ~0.3 — enough to be visible, not enough to wash out base.
        bin_bit = (last_z_imag > 0).astype(np.float64) * 2 - 1   # +1 or -1
        adjust = bin_bit * 0.18 * 255   # ±45 RGB units
        r = r + adjust
        g = g + adjust
        b = b + adjust

        # DEM dark traceries
        # ... (Phase 3 below)

        # Interior white
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _wrapped
```

## Phase 3 — DEM thin lines (15 min)

```python
        pixel_radius_c = 2.0 * radius / size   # passed in via closure
        ramp = np.clip((2 * pixel_radius_c - dem_distance) /
                       (1.5 * pixel_radius_c), 0.0, 1.0)
        darkness = ramp * dem_strength
        r = r * (1 - darkness)
        g = g * (1 - darkness)
        b = b * (1 - darkness)
```

`pixel_radius_c` needs to be passed to the palette function — easiest is making the palette a closure over `radius` and `size` per render call.

## Phase 4 — Render & acceptance verification (60 min)

For each image, use its existing LUT palette as the `base_palette_fn` argument:

```python
munafo_3 = munafo_ordinary(palette_rainbow)
munafo_4 = munafo_ordinary(palette_magenta_cyan)
munafo_5 = munafo_ordinary(palette_orange_green)
munafo_6 = munafo_ordinary(palette_rings)
munafo_7 = munafo_ordinary(palette_turquoise_orange)
```

Render each. Compare side-by-side with reference. Acceptance criteria:

- [ ] **Per-pixel checker/dotted texture visible** (binary decomp working)
- [ ] Dominant color matches reference (already validated for LUT versions)
- [ ] Dark thin fractal traceries visible (DEM working)
- [ ] White Mandelbrot interior centered

If checker texture is missing or too subtle: tune binary decomp strength (`adjust` magnitude). If colors are washed out: reduce binary decomp strength. If DEM is too broad/dark: tighten ramp range.

## Estimated total time: ~2 hours

Much shorter than the atom-domain plan because binary decomposition is a 5-line change vs. multi-threshold atom-period detection + per-period color LUT.

## What I will NOT do

- ✗ Iterate without side-by-side comparison
- ✗ Move on if checker texture isn't visible — that means binary decomp isn't working and I need to debug
- ✗ Tweak palette periods (the LUT base palettes are already approved by user)

## Risks

- **Binary decomp may need very large escape radius** (1e15 or more). Float64 starts losing precision in `imag(z)` near overflow. May need to clamp or rescale.
- **Reference orbit must be computed with same large escape radius**. Currently breaks at |Z| > 1e10. Bump to 1e15.
- **Some pixels may never escape with large radius** even with high max_iter. Those become "interior" — visually correct (matches Munafo who shows white Mandelbrot interior).

---

## Original (now-superseded) plan kept for reference

The previous plan attempted to implement atom-domain coloring with multi-threshold pass tracking and per-period color LUTs (salmon=202, brown=303, etc.). That coloring is what Munafo's RIGHT panels use, not the LEFT panels. We're targeting the left panels (the colorful ones).

If we later want to render atom-domain views (right panels) as a separate aesthetic, that plan is documented in git history and `MUNAFO_ALGORITHMS.md` section 6.


## Mappings

![alt text](image-8.png): deep3: -1.768667862837 + 0.001645580546 i @ 1×10-7 NMax = 50000
![alt text](image-11.png): deep6: -1.76866786283749 + 0.00164558054682 i @ 8×10-9 NMax = 50000
![alt text](image-12.png): deep7: -1.7686678628374888126274 + 0.0016455805468202094303 i @ 7×10-17 NMax = 20000
![alt text](image-10.png): deep4: -1.7686678628374888126274195 + 0.0016455805468202094303259 i @ 6×10-20 NMax = 20000
![alt text](image-9.png): deep5: -1.768667862837488812627419470 + 0.001645580546820209430325900 i @ 2.7×10-22 NMax = 200000