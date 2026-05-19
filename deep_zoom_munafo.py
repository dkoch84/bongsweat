"""Deep-zoom Mandelbrot renderer using perturbation theory.

Strategy:
  * Pick a reference point C (image center) and compute its orbit Z_n at
    arbitrary precision using mpmath.
  * For every other pixel c = C + δc, the orbit is z_n = Z_n + δz_n.
    Substituting into z_{n+1} = z_n² + c yields
        δz_{n+1} = 2·Z_n·δz_n + δz_n² + δc.
    The δ-recurrence uses normal-magnitude numbers and runs in float64.
  * Final test is |Z_n + δz_n|² > 4.

Glitches occur where Z_n + δz_n approaches 0 (the small-δz linearization
breaks). For first pass we mark glitched pixels and color them; we don't
re-render with a fresh reference.
"""
import os, time, math
os.environ['SDL_VIDEODRIVER'] = 'dummy'
import numpy as np
import pygame
from mpmath import mp, mpc, mpf, log10
pygame.init()
pygame.display.set_mode((1, 1))

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render')
os.makedirs(OUT, exist_ok=True)


def _compute_reference(center_re, center_im, radius, max_iter):
    """Compute Z_n at high precision. Returns numpy complex128 array of Z_n
    up to escape or max_iter. Also returns precision (mp.dps) used."""
    # Need enough digits for the radius, plus margin.
    r = mpf(radius)
    dps = max(30, int(-float(log10(r))) + 25)
    mp.dps = dps

    C = mpc(mpf(center_re), mpf(center_im))
    Z = mpc(0)
    ref = [complex(0.0, 0.0)]
    for n in range(max_iter):
        Z = Z * Z + C
        ref.append(complex(float(Z.real), float(Z.imag)))
        # Larger threshold than the per-pixel escape radius so the reference
        # orbit survives long enough to support binary-decomposition rendering
        # (which needs |z|² > 1e12).
        if abs(Z) > 1e15:
            break
    return np.array(ref, dtype=np.complex128), dps


def render_perturbation(center_re, center_im, radius, size, max_iter,
                        glitch_threshold=1e-3, want_dem=False,
                        want_atom_domain=False):
    """Render a Mandelbrot zoom centered at (center_re, center_im) of half-
    width `radius`. Returns dict with keys:
        iters, smooth, glitched, max_iter, atom_period, dem_distance.
    `atom_period` (if want_atom_domain): n at which |z_n| reached its
    minimum — the period of the closest mu-atom (atom-domain coloring).
    `dem_distance` (if want_dem): per-pixel boundary distance estimate."""
    t0 = time.time()
    ref, dps = _compute_reference(center_re, center_im, radius, max_iter)
    print(f'  reference: {len(ref)} iters at {dps} dps ({time.time()-t0:.2f}s)')

    d = 2 * size
    py, px = np.mgrid[0:d, 0:d].astype(np.float64)
    r = float(radius)
    dx = (px - size) / size * r
    dy = (py - size) / size * r
    dc = (dx + 1j * dy).astype(np.complex128)

    # Binary-decomposition requires a much larger escape radius than the
    # usual |z|²>4 test — at low radius imag(z) at escape is essentially noise
    # and the per-pixel light/dark variation disappears.
    ESCAPE_R2 = 1e12

    n_pix = d * d
    iters_flat = np.full(n_pix, max_iter, dtype=np.int32)
    glitched_flat = np.zeros(n_pix, dtype=bool)
    last_z_abs_flat = np.zeros(n_pix, dtype=np.float64)
    last_z_imag_flat = np.zeros(n_pix, dtype=np.float64)
    # Atom-domain — Munafo style: track FIRST iteration at which the orbit
    # enters a small disk around z=0 (radius EPS). The first such n is the
    # period of the influencing mu-atom. Pixels that never enter the disk
    # have atom_period=0 (background).
    EPS_SQUARED = 1e-6  # eps = 0.001 — only orbits that truly approach z=0
    min_z2_flat = np.full(n_pix, np.inf, dtype=np.float64)
    atom_period_flat = np.zeros(n_pix, dtype=np.int32)
    first_atom_flat = np.zeros(n_pix, dtype=np.int32)  # first crossing
    # DEM: per-pixel derivative dz/dc — track perturbation dD = D_n - D_n_ref.
    # Reference derivative D_n^ref = dZ_n/dc; recompute as we go.
    dem_distance_flat = np.zeros(n_pix, dtype=np.float64)

    # Active list — compact view over still-iterating pixels.
    active_idx = np.arange(n_pix, dtype=np.int64)
    dc_active = dc.flatten()
    dz_active = np.zeros_like(dc_active)
    if want_dem:
        # Track full derivative D = D_ref + dD; we keep the full pixel
        # derivative directly (D starts at 0). Reference derivative recurrence:
        # D_ref_{n+1} = 2 Z_n D_ref_n + 1, D_ref_0 = 0.
        D_ref = 0.0 + 0.0j
        dD_active = np.zeros_like(dc_active)  # dD = D_pixel - D_ref

    t0 = time.time()
    n_ref = len(ref) - 1
    n_steps = 0
    for n in range(n_ref):
        if active_idx.size == 0:
            break
        Zn = ref[n]
        if want_dem:
            # dD_{n+1} = 2 (Z_n + dz_n) dD_n + 2 dz_n D_ref_n
            dD_active = 2 * (Zn + dz_active) * dD_active + 2 * dz_active * D_ref
            # Update reference derivative
            D_ref = 2 * Zn * D_ref + 1
        # δz_{n+1} = 2 Z_n δz_n + δz_n² + δc
        dz_active = 2 * Zn * dz_active + dz_active * dz_active + dc_active
        z = ref[n + 1] + dz_active
        mag2 = z.real * z.real + z.imag * z.imag
        z_mag = np.sqrt(mag2)
        dz_mag = np.abs(dz_active)
        new_glitch = z_mag < dz_mag * glitch_threshold
        if new_glitch.any():
            glitched_flat[active_idx[new_glitch]] = True
        # Atom-domain: track (a) first crossing into eps-disk around z=0
        # (Munafo-style atom_period), AND (b) global minimum |z|² (legacy).
        if want_atom_domain:
            cur_min = min_z2_flat[active_idx]
            improved = mag2 < cur_min
            if improved.any():
                imp_idx = active_idx[improved]
                min_z2_flat[imp_idx] = mag2[improved]
                atom_period_flat[imp_idx] = n + 1
            # First crossing into eps-disk
            cur_first = first_atom_flat[active_idx]
            crossed = (mag2 < EPS_SQUARED) & (cur_first == 0)
            if crossed.any():
                first_atom_flat[active_idx[crossed]] = n + 1
        escaped = mag2 > ESCAPE_R2
        if escaped.any():
            esc_idx = active_idx[escaped]
            iters_flat[esc_idx] = n + 1
            last_z_abs_flat[esc_idx] = z_mag[escaped]
            last_z_imag_flat[esc_idx] = z.imag[escaped]
            if want_dem:
                D_full = D_ref + dD_active[escaped]
                D_mag = np.abs(D_full)
                # distance ≈ |z| * log|z| / |dz/dc|
                with np.errstate(divide='ignore', invalid='ignore'):
                    dist = z_mag[escaped] * np.log(np.maximum(z_mag[escaped], 1.0001)) / np.maximum(D_mag, 1e-300)
                dem_distance_flat[esc_idx] = np.nan_to_num(dist, posinf=1e10, neginf=0.0)
            keep = ~escaped
            active_idx = active_idx[keep]
            dc_active = dc_active[keep]
            dz_active = dz_active[keep]
            if want_dem:
                dD_active = dD_active[keep]
        n_steps += 1
    print(f'  pixels: {(time.time()-t0):.2f}s, steps={n_steps}, '
          f'escaped={n_pix - active_idx.size}, glitched={glitched_flat.sum()}')
    if want_atom_domain:
        non_zero = first_atom_flat > 0
        if non_zero.any():
            fa = first_atom_flat[non_zero]
            ap = atom_period_flat[non_zero]
            print(f'  first_atom: n={non_zero.sum()}/{n_pix} '
                  f'min={fa.min()} max={fa.max()} median={int(np.median(fa))} '
                  f'unique={len(np.unique(fa))}')
            print(f'  atom_period: min={ap.min()} max={ap.max()} '
                  f'median={int(np.median(ap))} unique={len(np.unique(ap))}')

    iters = iters_flat.reshape(d, d)
    glitched = glitched_flat.reshape(d, d)
    last_z_abs = last_z_abs_flat.reshape(d, d)
    last_z_imag = last_z_imag_flat.reshape(d, d)
    atom_period = atom_period_flat.reshape(d, d)
    first_atom = first_atom_flat.reshape(d, d)
    dem_distance = dem_distance_flat.reshape(d, d)

    # smooth iteration count
    with np.errstate(divide='ignore', invalid='ignore'):
        smooth = iters.astype(np.float64) + 1.0 - np.log2(np.log(np.maximum(last_z_abs, 1.0001)))
    smooth = np.where(iters >= max_iter, max_iter, smooth)
    return {
        'iters': iters, 'smooth': smooth, 'glitched': glitched,
        'max_iter': max_iter, 'atom_period': atom_period,
        'first_atom': first_atom, 'dem_distance': dem_distance,
        'last_z_imag': last_z_imag,
    }


# --- Palettes ---

def _palette_lut(smooth, max_iter, color_stops, period=60.0):
    """Generic LUT-based palette. color_stops is a list of (r,g,b) tuples;
    smooth iter values cycle through them with given period. Interior is white.
    Index 0 is the dominant 'background' color (where most pixels land)."""
    pal = np.array(color_stops, dtype=np.float64)
    n = len(pal)
    t = (smooth / period) % n
    idx_lo = np.floor(t).astype(np.int32) % n
    idx_hi = (idx_lo + 1) % n
    frac = t - np.floor(t)
    r = pal[idx_lo, 0] * (1 - frac) + pal[idx_hi, 0] * frac
    g = pal[idx_lo, 1] * (1 - frac) + pal[idx_hi, 1] * frac
    b = pal[idx_lo, 2] * (1 - frac) + pal[idx_hi, 2] * frac
    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def palette_rainbow(smooth, max_iter):
    """Image #3 ref (image-8.png) — lavender background with narrow rainbow
    rings (green/yellow/red/orange/pink) cycling at integer smooth values.
    Custom narrow-ring shape so lavender dominates between rings."""
    L = np.array([185, 140, 225], dtype=np.float64)
    # Color order chosen so that the *outer* disc (smooth ≈ 210 for this zoom)
    # lands on YELLOW — matching image-8.png where the outermost band is gold.
    # Inward rings then cycle: red, orange, pink, green, ...
    ring_colors = np.array([
        (240, 220,  80),  # yellow (outer band)
        (230,  70,  70),  # red
        (240, 140,  60),  # orange
        (220,  80, 180),  # hot pink
        ( 80, 220, 100),  # green (paramecia)
    ], dtype=np.float64)
    n = len(ring_colors)
    # Use sqrt(smooth) scaling so rings remain visually-spaced even near
    # the boundary (where linear smooth compresses). sqrt(210)≈14.5,
    # sqrt(3941)≈62.8 — about 48 units across the full range vs ~200 linear.
    # Phase offset so yellow lands at the outer disc edge (smooth≈210).
    smooth_pos = np.sqrt(np.maximum(smooth, 1.0))
    period = 0.4  # in sqrt-units; smooth range at r=4.5e-7 is narrow
    phase = np.sqrt(200.0) / period
    t = (smooth_pos / period - phase) % n
    idx = np.floor(t).astype(np.int32) % n
    frac = t - np.floor(t)
    # Rings cover ~half the band so colors are clearly visible while lavender
    # still shows between adjacent rings.
    dist = np.minimum(frac, 1.0 - frac)
    ring_strength = np.clip(1.0 - dist / 0.25, 0.0, 1.0)
    rc = ring_colors[idx]
    r = L[0] + (rc[..., 0] - L[0]) * ring_strength
    g = L[1] + (rc[..., 1] - L[1]) * ring_strength
    b = L[2] + (rc[..., 2] - L[2]) * ring_strength
    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def palette_magenta_cyan(smooth, max_iter):
    """Image #4 ref — bright magenta bg with cyan/green/red color stains."""
    return _palette_lut(smooth, max_iter, [
        (200,  60, 200),  # 0 bright magenta (dominant bg)
        (130,  50, 220),  # 1 purple-blue
        (240, 100, 180),  # 2 pink
        ( 60, 200, 220),  # 3 cyan
        (240,  80,  60),  # 4 red-orange
        ( 80, 220, 100),  # 5 green
    ], period=15.0)


def palette_rings(smooth, max_iter):
    """Image #6 ref — yellow/orange dominant bg with rainbow ring bands."""
    return _palette_lut(smooth, max_iter, [
        (240, 200,  80),  # 0 yellow-orange (dominant bg)
        (240, 160,  60),  # 1 orange
        (220,  80, 120),  # 2 salmon-pink
        (220,  60, 200),  # 3 magenta
        ( 80, 100, 220),  # 4 blue-purple
        ( 50, 200, 220),  # 5 cyan
        ( 80, 220, 100),  # 6 green
        (180, 220,  80),  # 7 yellow-green
    ], period=20.0)


def palette_turquoise_orange(smooth, max_iter):
    """Image #7 ref — coral/peach dominant bg, magenta details, cyan inner."""
    return _palette_lut(smooth, max_iter, [
        (240, 130,  80),  # 0 coral/peach (dominant bg)
        (240, 100,  80),  # 1 pink-red
        (240, 160,  60),  # 2 orange
        (220,  80, 180),  # 3 magenta
        ( 60, 200, 220),  # 4 cyan-turquoise
        ( 80, 200, 100),  # 5 green
    ], period=18.0)


def _hsv_to_rgb_arr(h, s, v):
    """Vectorized HSV → RGB. Inputs: arrays in [0, 1]. Returns (r, g, b) in [0, 1]."""
    i = np.floor(h * 6).astype(np.int32) % 6
    f = h * 6 - np.floor(h * 6)
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    r = np.where(i == 0, v, np.where(i == 1, q, np.where(i == 2, p,
        np.where(i == 3, p, np.where(i == 4, t, v)))))
    g = np.where(i == 0, t, np.where(i == 1, v, np.where(i == 2, v,
        np.where(i == 3, q, np.where(i == 4, p, p)))))
    b = np.where(i == 0, p, np.where(i == 1, p, np.where(i == 2, t,
        np.where(i == 3, v, np.where(i == 4, v, q)))))
    return r, g, b


def munafo_speckled(base_palette_fn, dem_strength=0.5, dem_cutoff=-5.0,
                    speckle_period=7, speckle_strength=0.4):
    """Simpler approach: per-pixel iter %% speckle_period gives discrete
    color variation (checkered effect), DEM provides dark thread overlay.
    Base palette gives the smooth concentric rings."""
    speckle_palette = np.array([
        (255, 220,  80),  # 0 yellow
        (240, 130,  60),  # 1 orange
        (220,  60, 100),  # 2 red
        (180,  60, 220),  # 3 magenta
        ( 60, 100, 220),  # 4 blue
        ( 60, 200, 220),  # 5 cyan
        ( 80, 220, 100),  # 6 green
    ], dtype=np.float64)

    def _wrapped(result):
        smooth = result['smooth']
        max_iter = result['max_iter']
        iters = result['iters']
        dem_distance = result['dem_distance']

        r, g, b = base_palette_fn(smooth, max_iter)

        # Speckle: per-pixel iter mod period gives discrete color variation
        speckle_idx = iters % speckle_period
        speckle_r = speckle_palette[speckle_idx, 0]
        speckle_g = speckle_palette[speckle_idx, 1]
        speckle_b = speckle_palette[speckle_idx, 2]
        s = speckle_strength
        # Only apply to escaped pixels (interior keeps base/white)
        non_interior = smooth < max_iter
        r = np.where(non_interior, r * (1 - s) + speckle_r * s, r)
        g = np.where(non_interior, g * (1 - s) + speckle_g * s, g)
        b = np.where(non_interior, b * (1 - s) + speckle_b * s, b)

        # DEM dark threading
        dist = dem_distance
        with np.errstate(divide='ignore', invalid='ignore'):
            log_dist = np.log10(np.maximum(dist, 1e-30))
        darkness = np.clip((dem_cutoff - log_dist) / 1.0, 0.0, 1.0) * dem_strength
        r = r * (1 - darkness)
        g = g * (1 - darkness)
        b = b * (1 - darkness)

        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _wrapped


def munafo_proper(base_palette_fn, atom_strength=0.65, dem_strength=0.2,
                  dem_cutoff=-7.0, atom_period_unit=101,
                  dominant_color=None):
    """Proper Munafo-style: pixels in an atom-domain (orbit crossed |z|<eps)
    are colored by their atom-period; other pixels use the base palette.
    DEM provides dark boundary lines on top.

    atom_period_unit: the period of the influencing nucleus (e.g. 101 for
    image #6, 2123 for images #4/#5/#7). Atom-period is taken modulo this
    unit, then mapped to a hue (so each multiple of the unit gets a distinct
    color)."""
    # Munafo-spec atom palette indexed by atom_mult = atom_period / unit.
    # If a dominant_color is supplied, it replaces palette[1] (where most
    # pixels land) — lets each image keep its reference hue for the bg.
    bg = dominant_color if dominant_color is not None else (240, 200, 80)
    atom_palette = np.array([
        bg,                # 0 [unused]
        bg,                # 1 → period unit: dominant background color
        (240, 150, 150),   # 2 → period 2*unit: SALMON
        (160, 100,  60),   # 3 → period 3*unit: BROWN
        (240, 130,  60),   # 4 → orange
        (220,  60, 100),   # 5 → red
        (220,  80, 180),   # 6 → magenta
        (140,  60, 220),   # 7 → purple
        ( 60, 100, 220),   # 8 → blue
        ( 60, 200, 220),   # 9 → cyan
        ( 80, 220, 100),   # 10 → green
        (200, 220,  80),   # 11 → yellow-green
    ], dtype=np.float64)
    n_atom_colors = len(atom_palette)

    def _wrapped(result):
        smooth = result['smooth']
        max_iter = result['max_iter']
        atom_period = result['atom_period']
        dem_distance = result['dem_distance']

        # Base color for non-atom-domain pixels
        r, g, b = base_palette_fn(smooth, max_iter)

        # Atom-domain: use iteration of GLOBAL min |z|. Each pixel converges
        # toward some mu-atom; the iter of min |z| identifies which atom.
        # Include pixels with atom_period >= atom_period_unit (mult >= 1).
        # Excludes only pixels that escaped before reaching first cycle.
        in_atom = atom_period >= atom_period_unit
        atom_mult = (atom_period // atom_period_unit).astype(np.int32)
        atom_idx = atom_mult % n_atom_colors
        atom_r = atom_palette[atom_idx, 0]
        atom_g = atom_palette[atom_idx, 1]
        atom_b = atom_palette[atom_idx, 2]
        a = atom_strength
        r = np.where(in_atom, r * (1 - a) + atom_r * a, r)
        g = np.where(in_atom, g * (1 - a) + atom_g * a, g)
        b = np.where(in_atom, b * (1 - a) + atom_b * a, b)

        # DEM: SHARP thin lines, not broad darkening
        dist = dem_distance
        with np.errstate(divide='ignore', invalid='ignore'):
            log_dist = np.log10(np.maximum(dist, 1e-30))
        # Narrow band of darkness — only true boundary pixels
        darkness = np.clip((dem_cutoff - log_dist) / 0.5, 0.0, 1.0) * dem_strength
        r = r * (1 - darkness)
        g = g * (1 - darkness)
        b = b * (1 - darkness)

        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _wrapped


def munafo_atom_dem(hue_offset=0.0, sat=0.85, val=0.95, dem_strength=0.5,
                    dem_cutoff=-4.0, period_scale=0.618033988749):
    """Munafo-style: atom-period IS the color (each mu-atom = unique hue),
    DEM darkens boundary lines. No base palette blending."""
    def _wrapped(result):
        atom_period = result['atom_period']
        dem_distance = result['dem_distance']
        smooth = result['smooth']
        max_iter = result['max_iter']

        # Hue rotates by golden ratio per period — adjacent periods land at
        # well-separated hues (no banding).
        hue = (atom_period.astype(np.float64) * period_scale + hue_offset) % 1.0
        s = np.full_like(hue, sat)
        v = np.full_like(hue, val)
        r_f, g_f, b_f = _hsv_to_rgb_arr(hue, s, v)
        r = r_f * 255
        g = g_f * 255
        b = b_f * 255

        # DEM darkening at boundary lines
        dist = dem_distance
        with np.errstate(divide='ignore', invalid='ignore'):
            log_dist = np.log10(np.maximum(dist, 1e-30))
        darkness = np.clip((dem_cutoff - log_dist) / 2.0, 0.0, 1.0) * dem_strength
        r = r * (1 - darkness)
        g = g * (1 - darkness)
        b = b * (1 - darkness)

        # Interior white
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _wrapped


def munafo_layered(base_palette_fn, dem_strength=0.85,
                   atom_strength=0.6, atom_period_mod=101,
                   dem_cutoff=-7.0):
    """Wrap a base palette with sparse atom-domain accents (small colored
    "checker" specks where the orbit strongly influenced by a mu-atom) and
    sharp thin DEM lines (boundary tracing). Both effects are localized so the
    base palette dominates."""
    def _wrapped(result):
        smooth = result['smooth']
        max_iter = result['max_iter']
        atom_period = result['atom_period']
        dem_distance = result['dem_distance']

        r, g, b = base_palette_fn(smooth, max_iter)

        # --- Atom-domain accents: only where the period is non-trivial.
        # Pixels with small atom_period (1-3) are barely-influenced; skip.
        # Pixels with atom_period > some threshold show their mu-atom color.
        hues = np.array([
            (255, 220, 80), (255, 130, 70),  (220, 60, 130),
            (180, 90, 220), (90, 120, 230),  (60, 200, 220),
            (60, 220, 130), (180, 220, 60),  (240, 180, 60),
            (220, 80, 80),  (140, 200, 180), (220, 140, 220),
        ], dtype=np.float64)
        atom_idx = (atom_period % atom_period_mod) % len(hues)
        # Atom mask: only modify pixels where atom_period is meaningful AND
        # pixel actually escaped (not interior). Restrict effect spatially.
        atom_mask = (atom_period > 5) & (smooth < max_iter)
        # Only ~30% of escaped pixels even within the mask — random-looking
        # checker specks rather than full coverage.
        atom_specks = atom_mask & ((atom_period * 7) % 11 < 3)
        a = atom_strength
        r = np.where(atom_specks, r * (1 - a) + hues[atom_idx, 0] * a, r)
        g = np.where(atom_specks, g * (1 - a) + hues[atom_idx, 1] * a, g)
        b = np.where(atom_specks, b * (1 - a) + hues[atom_idx, 2] * a, b)

        # --- DEM: sharp thin boundary lines.
        dist = dem_distance
        with np.errstate(divide='ignore', invalid='ignore'):
            log_dist = np.log10(np.maximum(dist, 1e-30))
        # Sharp transition: pixels with log_dist < cutoff get full darkness,
        # others fade to no effect quickly.
        darkness = np.clip((dem_cutoff - log_dist) / 0.8, 0.0, 1.0)
        darkness = darkness * dem_strength
        r = r * (1 - darkness)
        g = g * (1 - darkness)
        b = b * (1 - darkness)

        # Interior: bright white (label area).
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _wrapped


def palette_orange_green(smooth, max_iter):
    """deep5 — LUT cyclic: peach → cyan → lime repeating outward-to-inward.
    Stops ordered so outer disc (smooth ≈ 8497) lands on peach at idx 1."""
    # Order chosen so cycle goes peach (outer) → cyan → lime → peach...
    return _palette_lut(smooth, max_iter, [
        (180, 230, 100),  # 0 lime
        (240, 180, 130),  # 1 peach (outer band)
        ( 50, 220, 230),  # 2 cyan
    ], period=200.0)


def render_perturbation_gpu(center_re, center_im, radius, size, max_iter,
                            glitch_threshold=1e-3, want_dem=False):
    """GPU-accelerated perturbation render using torch (ROCm/CUDA).

    Reference orbit stays on CPU at mpmath precision; the per-pixel δz, δD
    iteration runs on GPU in complex128. Returns the same dict shape as the
    CPU `render_perturbation` so palettes can consume either.
    `want_atom_domain` is intentionally unsupported here — the current
    palettes don't need it."""
    import torch
    t0 = time.time()
    ref_np, dps = _compute_reference(center_re, center_im, radius, max_iter)
    print(f'  [gpu] reference: {len(ref_np)} iters at {dps} dps '
          f'({time.time()-t0:.2f}s)')

    dev = 'cuda'
    ref = torch.from_numpy(ref_np).to(dev)

    d = 2 * size
    py, px = np.mgrid[0:d, 0:d].astype(np.float64)
    r = float(radius)
    dx_np = (px - size) / size * r
    dy_np = (py - size) / size * r
    dc_np = (dx_np + 1j * dy_np).astype(np.complex128).reshape(-1)
    dc = torch.from_numpy(dc_np).to(dev)

    n_pix = d * d
    iters_flat       = torch.full((n_pix,), max_iter, dtype=torch.int32, device=dev)
    glitched_flat    = torch.zeros(n_pix, dtype=torch.bool, device=dev)
    last_z_abs_flat  = torch.zeros(n_pix, dtype=torch.float64, device=dev)
    last_z_imag_flat = torch.zeros(n_pix, dtype=torch.float64, device=dev)
    dem_distance_flat = torch.zeros(n_pix, dtype=torch.float64, device=dev)

    active_idx = torch.arange(n_pix, dtype=torch.int64, device=dev)
    dc_active = dc.clone()
    dz_active = torch.zeros_like(dc_active)
    if want_dem:
        D_ref = torch.zeros((), dtype=torch.complex128, device=dev)
        dD_active = torch.zeros_like(dc_active)

    ESCAPE_R2 = 1e12
    t0 = time.time()
    n_ref = len(ref) - 1
    n_steps = 0
    for n in range(n_ref):
        if active_idx.numel() == 0:
            break
        Zn = ref[n]
        if want_dem:
            dD_active = 2 * (Zn + dz_active) * dD_active + 2 * dz_active * D_ref
            D_ref = 2 * Zn * D_ref + 1
        dz_active = 2 * Zn * dz_active + dz_active * dz_active + dc_active
        z = ref[n + 1] + dz_active
        mag2 = z.real * z.real + z.imag * z.imag
        z_mag = torch.sqrt(mag2)
        dz_mag = torch.abs(dz_active)
        new_glitch = z_mag < dz_mag * glitch_threshold
        if torch.any(new_glitch):
            glitched_flat[active_idx[new_glitch]] = True

        escaped = mag2 > ESCAPE_R2
        if torch.any(escaped):
            esc_idx = active_idx[escaped]
            iters_flat[esc_idx] = n + 1
            last_z_abs_flat[esc_idx] = z_mag[escaped]
            last_z_imag_flat[esc_idx] = z.imag[escaped]
            if want_dem:
                D_full = D_ref + dD_active[escaped]
                D_abs = torch.abs(D_full)
                z_e = z_mag[escaped]
                dist = z_e * torch.log(torch.clamp(z_e, min=1.0001)) / torch.clamp(D_abs, min=1e-300)
                dist = torch.nan_to_num(dist, nan=0.0, posinf=1e10, neginf=0.0)
                dem_distance_flat[esc_idx] = dist
            keep = ~escaped
            active_idx = active_idx[keep]
            dc_active = dc_active[keep]
            dz_active = dz_active[keep]
            if want_dem:
                dD_active = dD_active[keep]
        n_steps += 1
    torch.cuda.synchronize()
    print(f'  [gpu] pixels: {(time.time()-t0):.2f}s, steps={n_steps}, '
          f'escaped={n_pix - active_idx.numel()}, '
          f'glitched={int(glitched_flat.sum().item())}')

    # Move results back to CPU as numpy
    iters = iters_flat.cpu().numpy().reshape(d, d)
    glitched = glitched_flat.cpu().numpy().reshape(d, d)
    last_z_abs = last_z_abs_flat.cpu().numpy().reshape(d, d)
    last_z_imag = last_z_imag_flat.cpu().numpy().reshape(d, d)
    dem_distance = dem_distance_flat.cpu().numpy().reshape(d, d)

    with np.errstate(divide='ignore', invalid='ignore'):
        smooth = iters.astype(np.float64) + 1.0 - np.log2(np.log(np.maximum(last_z_abs, 1.0001)))
    smooth = np.where(iters >= max_iter, max_iter, smooth)
    return {
        'iters': iters, 'smooth': smooth, 'glitched': glitched,
        'max_iter': max_iter, 'dem_distance': dem_distance,
        'last_z_imag': last_z_imag,
    }


def palette_lut_cyclic(stops, period):
    """Factory for a cyclic LUT palette. Returns fn (smooth, max_iter) →
    (r, g, b). Linearly interpolates between adjacent stops as smooth/period
    cycles through 0..N (modulo). Interior is white."""
    pal = np.array(stops, dtype=np.float64)
    n = len(pal)

    def _palette(smooth, max_iter):
        t = (smooth / period) % n
        idx_lo = np.floor(t).astype(np.int32) % n
        idx_hi = (idx_lo + 1) % n
        frac = t - np.floor(t)
        r = pal[idx_lo, 0] * (1 - frac) + pal[idx_hi, 0] * frac
        g = pal[idx_lo, 1] * (1 - frac) + pal[idx_hi, 1] * frac
        b = pal[idx_lo, 2] * (1 - frac) + pal[idx_hi, 2] * frac
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _palette


PALETTE_FACTORIES = {}  # populated below after both factories are defined


def palette_narrow_rings(background, ring_colors, period, phase_smooth,
                         ring_width=0.25, scaling='sqrt'):
    """Factory for a 'narrow rainbow rings on a flat background' palette.
    Returns a fn (smooth, max_iter) → (r, g, b).

    background     -- (r,g,b) of the dominant field color.
    ring_colors    -- list of (r,g,b) cycled through per ring.
    period         -- spacing between rings in the scaled smooth axis.
    phase_smooth   -- raw smooth value that maps to t=0 (first ring color).
    ring_width     -- ring half-width as fraction of a band (0..0.5).
                      0.25 → ring covers half the band, bg the other half.
    scaling        -- 'sqrt' (rings visually-even with depth) or 'linear'.
    """
    L = np.array(background, dtype=np.float64)
    rc = np.array(ring_colors, dtype=np.float64)
    n = len(rc)

    def _palette(smooth, max_iter):
        if scaling == 'sqrt':
            smooth_pos = np.sqrt(np.maximum(smooth, 1.0))
            phase = np.sqrt(max(phase_smooth, 1.0)) / period
        else:
            smooth_pos = smooth
            phase = phase_smooth / period
        t = (smooth_pos / period - phase) % n
        idx = np.floor(t).astype(np.int32) % n
        frac = t - np.floor(t)
        dist = np.minimum(frac, 1.0 - frac)
        ring_strength = np.clip(1.0 - dist / ring_width, 0.0, 1.0)
        col = rc[idx]
        r = L[0] + (col[..., 0] - L[0]) * ring_strength
        g = L[1] + (col[..., 1] - L[1]) * ring_strength
        b = L[2] + (col[..., 2] - L[2]) * ring_strength
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b
    return _palette


def _build_base_palette(pal_cfg):
    pal_cfg = dict(pal_cfg)
    pal_type = pal_cfg.pop('type', 'narrow_rings')
    factory = PALETTE_FACTORIES[pal_type]
    return factory(**pal_cfg)


def render_from_config(config):
    """Render an image from a config dict. The config defines coordinates,
    zoom, palette parameters, and overlay strengths so the exact image can
    be reproduced by re-loading the config later. Writes to `OUT` (the
    module-level output dir). Returns the saved file path."""
    radius = float(config['radius'])
    size = int(config['size'])
    max_iter = int(config['max_iter'])

    r = render_perturbation(
        config['center_re'], config['center_im'], radius, size, max_iter,
        want_atom_domain=False, want_dem=True,
    )
    base = _build_base_palette(config['palette'])
    palette = munafo_ordinary(base, radius, size, **config.get('overlay', {}))

    out_name = config['output']
    save(r, palette, out_name, size)
    return os.path.join(OUT, out_name)


PALETTE_FACTORIES.update({
    'narrow_rings': palette_narrow_rings,
    'lut_cyclic':   palette_lut_cyclic,
})


def munafo_ordinary(base_palette_fn, radius, size,
                    bin_strength=0.12, dem_strength=0.3):
    """Munafo's 'ordinary view': dwell (via base_palette_fn) + binary
    decomposition (per-pixel light/dark depending on sign of Im(z) at escape)
    + DEM thin dark boundary lines.

    base_palette_fn: takes (smooth, max_iter) → (r, g, b) arrays.
    bin_strength: ±RGB units adjustment (fraction). 0.18 ≈ ±46 RGB.
    dem_strength: max darkness of boundary lines (0..1)."""
    pixel_radius_c = 2.0 * radius / size

    def _wrapped(result):
        smooth = result['smooth']
        max_iter = result['max_iter']
        last_z_imag = result['last_z_imag']
        dem_distance = result['dem_distance']

        r, g, b = base_palette_fn(smooth, max_iter)

        # Binary decomposition: ±adjust on RGB per pixel based on sign of
        # Im(z) at escape. Within each dwell band this yields a checker/dotted
        # texture — the per-pixel variation Munafo's images show.
        bin_bit = np.where(last_z_imag > 0, 1.0, -1.0)
        adjust = bin_bit * bin_strength * 255.0
        r = r + adjust
        g = g + adjust
        b = b + adjust

        # DEM: thin dark traceries along the Mandelbrot boundary. The
        # threshold is in c-space pixel units so the line width is stable
        # across zoom levels.
        ramp = np.clip(
            (2.0 * pixel_radius_c - dem_distance) / (1.5 * pixel_radius_c),
            0.0, 1.0,
        )
        darkness = ramp * dem_strength
        r = r * (1.0 - darkness)
        g = g * (1.0 - darkness)
        b = b * (1.0 - darkness)

        # Interior white (matches Munafo's Mandelbrot interior).
        interior = smooth >= max_iter
        r = np.where(interior, 250, r)
        g = np.where(interior, 250, g)
        b = np.where(interior, 250, b)
        return r, g, b

    return _wrapped


def save(result, palette_fn, name, size, mark_glitched=False):
    d = 2 * size
    smooth = result['smooth']
    iters = result['iters']
    glitched = result['glitched']
    max_iter = result['max_iter']
    # Palette receives the full result so it can use atom_period / dem_distance
    # if available. Older palette functions accept (smooth, max_iter).
    try:
        r, g, b = palette_fn(result)
    except TypeError:
        r, g, b = palette_fn(smooth, max_iter)
    if mark_glitched:
        r = np.where(glitched, 80, r)
        g = np.where(glitched, 20, g)
        b = np.where(glitched, 80, b)
    # Disc mask
    py, px = np.mgrid[0:d, 0:d].astype(np.float64)
    mask = ((px - size) ** 2 + (py - size) ** 2) <= (size * 0.97) ** 2
    out = np.zeros((d, d, 4), dtype=np.uint8)
    out[..., 0] = np.where(mask, np.clip(r, 0, 255), 0)
    out[..., 1] = np.where(mask, np.clip(g, 0, 255), 0)
    out[..., 2] = np.where(mask, np.clip(b, 0, 255), 0)
    out[..., 3] = np.where(mask, 255, 0)
    surf = pygame.image.frombuffer(out.tobytes(), (d, d), 'RGBA').copy()
    pygame.image.save(surf, os.path.join(OUT, name))
    print(f'  -> {OUT}/{name}')


def munafo_palette_image6(result):
    """Image #6: yellow/orange checkered bg, rainbow rings, dark fractal lines.
    Atom-domain (per-pixel iter mod) gives the checkered specks.
    DEM gives the dark lines."""
    smooth = result['smooth']
    iters = result['iters']
    max_iter = result['max_iter']
    atom_period = result['atom_period']
    dem_distance = result['dem_distance']
    d = smooth.shape[0]

    # Atom-domain palette indexed by mu-atom multiplier (Munafo: salmon=202,
    # brown=303, etc.). Most pixels have atom_period=101 → mult=1 → YELLOW.
    ring_palette = np.array([
        (255, 230, 100),  # mult 0 → yellow (rare)
        (255, 230, 100),  # mult 1 (period 101) → YELLOW (dominant!)
        (240, 150, 150),  # mult 2 (period 202) → SALMON (Munafo)
        (160, 100,  60),  # mult 3 (period 303) → BROWN (Munafo)
        (255, 130,  60),  # mult 4 → orange
        (220,  60,  80),  # mult 5 → red
        (200,  60, 200),  # mult 6 → magenta
        ( 60, 100, 220),  # mult 7 → blue
        ( 60, 200, 220),  # mult 8 → cyan
        ( 80, 220, 100),  # mult 9 → green
    ], dtype=np.float64)
    n_pal = len(ring_palette)
    atom_mult = (atom_period // 101).astype(np.int32)
    idx = np.clip(atom_mult, 0, n_pal - 1)
    r = ring_palette[idx, 0]
    g = ring_palette[idx, 1]
    b = ring_palette[idx, 2]

    # Atom-domain checker speckles: small per-pixel hue offsets create the
    # dotted texture characteristic of Munafo. Use atom_period mod small N.
    speckle_palette = np.array([
        (255, 230, 100),  # 0 yellow (matches base — minimal change)
        (255, 180,  80),  # 1 light orange
        (255, 130,  60),  # 2 orange
        ( 80, 220, 100),  # 3 green
        ( 60, 200, 220),  # 4 cyan
    ], dtype=np.float64)
    n_speck = len(speckle_palette)
    # Use iters mod N — iters varies per pixel based on escape time, so we
    # get the per-pixel variation needed for the checker effect.
    speck_idx = (iters % n_speck).astype(np.int32)
    s = 0.25  # subtle speckle so base yellow stays prominent
    sp_r = speckle_palette[speck_idx, 0]
    sp_g = speckle_palette[speck_idx, 1]
    sp_b = speckle_palette[speck_idx, 2]
    non_interior = smooth < max_iter
    r = np.where(non_interior, r * (1 - s) + sp_r * s, r)
    g = np.where(non_interior, g * (1 - s) + sp_g * s, g)
    b = np.where(non_interior, b * (1 - s) + sp_b * s, b)

    # DEM: sharp thin dark fractal lines (low strength so colors stay vivid)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_dist = np.log10(np.maximum(dem_distance, 1e-30))
    darkness = np.clip((-7 - log_dist) / 0.6, 0.0, 1.0) * 0.15
    r = r * (1 - darkness)
    g = g * (1 - darkness)
    b = b * (1 - darkness)

    # Interior white
    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def munafo_palette_image7(result):
    """Image #7: coral/peach bg with cyan/turquoise center flower, magenta
    details, dark fractal lines."""
    smooth = result['smooth']
    iters = result['iters']
    max_iter = result['max_iter']
    dem_distance = result['dem_distance']

    # Atom-domain palette indexed by atom_period//unit (image 7 unit is 101).
    # Most pixels: atom_period=101 → mult=1 → coral.
    ring_palette = np.array([
        (255, 150,  90),  # mult 0 → coral
        (255, 150,  90),  # mult 1 → CORAL (dominant)
        ( 60, 200, 220),  # mult 2 → cyan-turquoise (Munafo accent)
        (240,  80, 180),  # mult 3 → hot pink
        (180,  60, 220),  # mult 4 → purple
        ( 80, 220, 100),  # mult 5 → green
        (255, 200,  80),  # mult 6 → yellow
        (255, 110,  80),  # mult 7 → bright pink-coral
        ( 60, 100, 220),  # mult 8 → blue
        (160, 100,  60),  # mult 9 → brown
    ], dtype=np.float64)
    n_pal = len(ring_palette)
    atom_period = result['atom_period']
    atom_mult = (atom_period // 101).astype(np.int32)
    idx = np.clip(atom_mult, 0, n_pal - 1)
    r = ring_palette[idx, 0]
    g = ring_palette[idx, 1]
    b = ring_palette[idx, 2]

    # Speckle for checker effect
    speckle_palette = np.array([
        (255, 150,  90),  # bright coral
        (255, 200,  80),  # yellow
        (240,  80, 180),  # hot pink
        ( 60, 200, 220),  # cyan accent
        ( 80, 220, 100),  # green accent
    ], dtype=np.float64)
    n_speck = len(speckle_palette)
    speck_idx = (iters % n_speck).astype(np.int32)
    s = 0.18  # subtle so bright base shows through
    sp_r = speckle_palette[speck_idx, 0]
    sp_g = speckle_palette[speck_idx, 1]
    sp_b = speckle_palette[speck_idx, 2]
    non_interior = smooth < max_iter
    r = np.where(non_interior, r * (1 - s) + sp_r * s, r)
    g = np.where(non_interior, g * (1 - s) + sp_g * s, g)
    b = np.where(non_interior, b * (1 - s) + sp_b * s, b)

    # DEM
    with np.errstate(divide='ignore', invalid='ignore'):
        log_dist = np.log10(np.maximum(dem_distance, 1e-30))
    darkness = np.clip((-7 - log_dist) / 0.6, 0.0, 1.0) * 0.15
    r = r * (1 - darkness)
    g = g * (1 - darkness)
    b = b * (1 - darkness)

    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def munafo_palette_image3(result):
    """Image #3: rainbow swirls — yellow/orange/magenta/lavender/cyan-green."""
    smooth = result['smooth']
    iters = result['iters']
    max_iter = result['max_iter']
    dem_distance = result['dem_distance']
    atom_period = result['atom_period']

    # Atom-mult palette indexed by atom_period//101.
    ring_palette = np.array([
        (255, 230, 100),  # mult 0 → yellow
        (255, 230, 100),  # mult 1 (period 101) → YELLOW (dominant)
        (240, 150, 150),  # mult 2 → salmon
        (255, 130,  60),  # mult 3 → orange
        (220,  80, 180),  # mult 4 → hot pink
        (180, 100, 220),  # mult 5 → lavender
        ( 60, 200, 220),  # mult 6 → cyan
        ( 80, 220, 100),  # mult 7 → green
        (160, 100,  60),  # mult 8 → brown
        (240,  80,  60),  # mult 9 → red
    ], dtype=np.float64)
    n_pal = len(ring_palette)
    atom_mult = (atom_period // 101).astype(np.int32)
    idx = np.clip(atom_mult, 0, n_pal - 1)
    r = ring_palette[idx, 0]
    g = ring_palette[idx, 1]
    b = ring_palette[idx, 2]

    # Speckle for checker effect — subtle
    speckle_palette = np.array([
        (255, 230, 100),  # yellow
        (255, 130,  60),  # orange
        (220,  80, 180),  # magenta
        ( 60, 200, 220),  # cyan
        ( 80, 220, 100),  # green
    ], dtype=np.float64)
    n_speck = len(speckle_palette)
    speck_idx = (iters % n_speck).astype(np.int32)
    s = 0.2
    sp_r = speckle_palette[speck_idx, 0]
    sp_g = speckle_palette[speck_idx, 1]
    sp_b = speckle_palette[speck_idx, 2]
    non_interior = smooth < max_iter
    r = np.where(non_interior, r * (1 - s) + sp_r * s, r)
    g = np.where(non_interior, g * (1 - s) + sp_g * s, g)
    b = np.where(non_interior, b * (1 - s) + sp_b * s, b)

    # DEM
    with np.errstate(divide='ignore', invalid='ignore'):
        log_dist = np.log10(np.maximum(dem_distance, 1e-30))
    darkness = np.clip((-7 - log_dist) / 0.6, 0.0, 1.0) * 0.15
    r = r * (1 - darkness)
    g = g * (1 - darkness)
    b = b * (1 - darkness)

    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def munafo_palette_image4(result):
    """Image #4 (image-1.png left): teal/green bg with magenta/pink rings,
    8-fold rosette pattern, dark fractal lines."""
    smooth = result['smooth']
    iters = result['iters']
    max_iter = result['max_iter']
    dem_distance = result['dem_distance']
    atom_period = result['atom_period']

    # Smooth-iter base banding: BRIGHT teal across all bands except the very
    # innermost where it transitions to magenta.
    ring_palette = np.array([
        ( 60, 220, 140),  # 0 BRIGHT teal-green (dominant outer)
        ( 60, 220, 140),  # 1 same teal extended
        ( 60, 220, 140),  # 2 same teal extended (more)
        (180, 120, 220),  # 3 lavender (transition)
        (220,  80, 180),  # 4 magenta (innermost)
    ], dtype=np.float64)
    n_pal = len(ring_palette)
    period = 2000.0
    t = (smooth / period) % n_pal
    idx_lo = np.floor(t).astype(np.int32) % n_pal
    idx_hi = (idx_lo + 1) % n_pal
    frac = t - np.floor(t)
    r = ring_palette[idx_lo, 0] * (1 - frac) + ring_palette[idx_hi, 0] * frac
    g = ring_palette[idx_lo, 1] * (1 - frac) + ring_palette[idx_hi, 1] * frac
    b = ring_palette[idx_lo, 2] * (1 - frac) + ring_palette[idx_hi, 2] * frac

    # Atom-mult: only magenta-overlay if atom_mult >= 2 AND keep base for
    # atom_mult < 2 (most of the disc).
    atom_mult = (atom_period // 2123).astype(np.int32)
    in_higher_atom = atom_mult >= 2
    r = np.where(in_higher_atom, 220, r)
    g = np.where(in_higher_atom,  80, g)
    b = np.where(in_higher_atom, 180, b)

    speckle_palette = np.array([
        ( 60, 220, 140),  # bright teal
        ( 80, 220, 180),  # lighter teal
        ( 60, 200, 220),  # cyan accent
        (240, 220, 100),  # yellow accent (rare)
    ], dtype=np.float64)
    n_speck = len(speckle_palette)
    speck_idx = (iters % n_speck).astype(np.int32)
    s = 0.1  # very subtle so bright teal stays vivid
    sp_r = speckle_palette[speck_idx, 0]
    sp_g = speckle_palette[speck_idx, 1]
    sp_b = speckle_palette[speck_idx, 2]
    non_interior = smooth < max_iter
    r = np.where(non_interior, r * (1 - s) + sp_r * s, r)
    g = np.where(non_interior, g * (1 - s) + sp_g * s, g)
    b = np.where(non_interior, b * (1 - s) + sp_b * s, b)

    with np.errstate(divide='ignore', invalid='ignore'):
        log_dist = np.log10(np.maximum(dem_distance, 1e-30))
    darkness = np.clip((-7 - log_dist) / 0.6, 0.0, 1.0) * 0.15
    r = r * (1 - darkness)
    g = g * (1 - darkness)
    b = b * (1 - darkness)

    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


def munafo_palette_image5(result):
    """Image #5: orange/yellow with green inner rings, central white island."""
    smooth = result['smooth']
    iters = result['iters']
    max_iter = result['max_iter']
    dem_distance = result['dem_distance']
    atom_period = result['atom_period']

    # Smooth-iter base banding: orange outer transitioning to yellow/green/
    # cyan close to the central island (high smooth = near boundary).
    ring_palette = np.array([
        (255, 150,  50),  # 0 BRIGHT orange (outer)
        (255, 150,  50),  # 1 same orange (extended)
        (255, 200,  80),  # 2 yellow-orange
        (255, 230, 100),  # 3 yellow
        (180, 220, 100),  # 4 yellow-green
        ( 80, 220, 100),  # 5 green
        ( 60, 200, 220),  # 6 cyan-turquoise
        ( 60, 180, 130),  # 7 teal
    ], dtype=np.float64)
    n_pal = len(ring_palette)
    # Clamped mapping: pixels with low smooth → band 0 (orange dominant);
    # only highest-smooth pixels (near boundary) reach inner ring colors.
    period = 6000.0
    t = np.clip(smooth / period, 0, n_pal - 1.001)
    idx_lo = np.floor(t).astype(np.int32)
    idx_hi = np.clip(idx_lo + 1, 0, n_pal - 1)
    frac = t - idx_lo
    r = ring_palette[idx_lo, 0] * (1 - frac) + ring_palette[idx_hi, 0] * frac
    g = ring_palette[idx_lo, 1] * (1 - frac) + ring_palette[idx_hi, 1] * frac
    b = ring_palette[idx_lo, 2] * (1 - frac) + ring_palette[idx_hi, 2] * frac

    speckle_palette = np.array([
        (255, 150,  50),  # orange
        (255, 200,  80),  # yellow-orange
        (255, 230, 100),  # yellow
    ], dtype=np.float64)
    n_speck = len(speckle_palette)
    speck_idx = (iters % n_speck).astype(np.int32)
    s = 0.1  # very subtle
    sp_r = speckle_palette[speck_idx, 0]
    sp_g = speckle_palette[speck_idx, 1]
    sp_b = speckle_palette[speck_idx, 2]
    non_interior = smooth < max_iter
    r = np.where(non_interior, r * (1 - s) + sp_r * s, r)
    g = np.where(non_interior, g * (1 - s) + sp_g * s, g)
    b = np.where(non_interior, b * (1 - s) + sp_b * s, b)

    with np.errstate(divide='ignore', invalid='ignore'):
        log_dist = np.log10(np.maximum(dem_distance, 1e-30))
    darkness = np.clip((-7 - log_dist) / 0.6, 0.0, 1.0) * 0.15
    r = r * (1 - darkness)
    g = g * (1 - darkness)
    b = b * (1 - darkness)

    interior = smooth >= max_iter
    r = np.where(interior, 250, r)
    g = np.where(interior, 250, g)
    b = np.where(interior, 250, b)
    return r, g, b


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    SIZE = int(os.environ.get('LP_SIZE', '600'))

    # 'Ordinary view' (dwell + binary decomp + DEM) needs DEM but no longer
    # uses atom-period tracking — drop want_atom_domain to save iteration
    # work. The larger escape radius (1e12 vs 4) costs only a few extra iters
    # per pixel.
    OPTS = dict(want_atom_domain=False, want_dem=True)

    # Source coordinates, radii, and NMax come directly from MUNAFO_PLAN.md
    # "Mappings" — Munafo's exact published values per image, preserving the
    # digit precision he used (shallower zooms have fewer digits).
    renders = [
        ('deep3 → image-8',
         '-1.768667862837', '0.001645580546',
         1e-7,    50000,  palette_rainbow,          'deep3_rainbow_munafo.png'),
        ('deep4 → image-10',
         '-1.7686678628374888126274195', '0.0016455805468202094303259',
         6e-20,   20000,  palette_magenta_cyan,     'deep4_magenta_munafo.png'),
        ('deep5 → image-9',
         '-1.768667862837488812627419470', '0.001645580546820209430325900',
         2.7e-22, 200000, palette_orange_green,     'deep5_orange_munafo.png'),
        ('deep6 → image-11',
         '-1.76866786283749', '0.00164558054682',
         8e-9,    50000,  palette_rings,            'deep6_rings_munafo.png'),
        ('deep7 → image-12',
         '-1.7686678628374888126274', '0.0016455805468202094303',
         7e-17,   20000,  palette_turquoise_orange, 'deep7_turquoise_munafo.png'),
    ]

    use_gpu = os.environ.get('LP_GPU', '0') == '1'
    if use_gpu:
        print('[engine] GPU (torch + ROCm/CUDA)', flush=True)
        renderer = lambda c_re, c_im, radius, size, mi: render_perturbation_gpu(
            c_re, c_im, radius, size, mi, want_dem=True,
        )
    else:
        print('[engine] CPU (numpy)', flush=True)
        renderer = lambda c_re, c_im, radius, size, mi: render_perturbation(
            c_re, c_im, radius, size, mi, **OPTS,
        )

    for label, c_re, c_im, radius, max_iter, base_palette, name in renders:
        print(f'{label} — radius {radius:g} (NMax {max_iter})', flush=True)
        r = renderer(c_re, c_im, radius, SIZE, max_iter)
        palette = munafo_ordinary(base_palette, radius, SIZE)
        save(r, palette, name, SIZE)

    print('\ndone', flush=True)
