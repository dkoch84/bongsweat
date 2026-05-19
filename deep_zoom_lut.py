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
        if abs(Z) > 1e10:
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

    n_pix = d * d
    iters_flat = np.full(n_pix, max_iter, dtype=np.int32)
    glitched_flat = np.zeros(n_pix, dtype=bool)
    last_z_abs_flat = np.zeros(n_pix, dtype=np.float64)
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
        escaped = mag2 > 4.0
        if escaped.any():
            esc_idx = active_idx[escaped]
            iters_flat[esc_idx] = n + 1
            last_z_abs_flat[esc_idx] = z_mag[escaped]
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
    """Image #3 ref — yellow bg, orange/magenta/lavender/cyan-green swirls."""
    return _palette_lut(smooth, max_iter, [
        (240, 220, 100),  # 0 yellow (dominant bg)
        (240, 160,  60),  # 1 orange
        (220,  60, 150),  # 2 magenta
        (240, 180, 220),  # 3 pink-lavender
        (140, 220, 200),  # 4 cyan-green
        (100, 180, 140),  # 5 deeper green
    ], period=18.0)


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


def palette_orange_green(smooth, max_iter):
    """Image #5 ref — orange dominant, yellow-green rings, cyan inner."""
    return _palette_lut(smooth, max_iter, [
        (240, 130,  50),  # 0 orange (dominant bg)
        (240, 180,  80),  # 1 lighter orange
        (240, 220, 100),  # 2 yellow
        (180, 200, 100),  # 3 yellow-green
        ( 90, 180, 200),  # 4 cyan
        ( 50, 220, 220),  # 5 bright cyan
    ], period=22.0)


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


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    SIZE = 300  # 600x600 output, faster validation

    # Original Munafo deep-zoom point (image 5 is centered with these coords).
    CENTER_RE = '-1.7686678628374888126274194700'
    CENTER_IM =  '0.0016455805468202094303259000'
    # Period-101 nucleus (for image 6 — the period-101 mini-Mandelbrot island).
    CENTER_101_RE = '-1.7686678629886755496535951786696732'
    CENTER_101_IM =  '0.0016455802751463287078587337896010178'

    # No layer wrappers — these are the LUT palettes from the "best yet" state.
    OPTS = dict(want_atom_domain=False, want_dem=False)

    print('Image #3 — zoom 5e-8 (NMax 50000)', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 5e-8, SIZE, 50000, **OPTS)
    save(r, palette_rainbow, 'deep3_rainbow.png', SIZE)

    print('\nImage #6 — Munafo center, radius 4e-9', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 4e-9, SIZE, 50000, **OPTS)
    save(r, palette_rings, 'deep6_rings.png', SIZE)

    print('\nImage #7 — radius 3e-17', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 3e-17, SIZE, 30000, **OPTS)
    save(r, palette_turquoise_orange, 'deep7_turquoise.png', SIZE)

    print('\nImage #4 — radius 6e-20', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 6e-20, SIZE, 50000, **OPTS)
    save(r, palette_magenta_cyan, 'deep4_magenta.png', SIZE)

    print('\nImage #5 — radius 2.7e-22 (NMax 200000)', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 2.7e-22, SIZE, 200000, **OPTS)
    save(r, palette_orange_green, 'deep5_orange.png', SIZE)

    # Zoom-in variants
    print('\n=== Zoom-in variants ===', flush=True)

    print('Image #3 zoom — radius 1.5e-8', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 1.5e-8, SIZE, 50000, **OPTS)
    save(r, palette_rainbow, 'deep3_rainbow_zoom.png', SIZE)

    print('Image #6 zoom — Munafo center, radius 2e-9', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 2e-9, SIZE, 50000, **OPTS)
    save(r, palette_rings, 'deep6_rings_zoom.png', SIZE)

    print('Image #7 zoom — radius 1.5e-17', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 1.5e-17, SIZE, 30000, **OPTS)
    save(r, palette_turquoise_orange, 'deep7_turquoise_zoom.png', SIZE)

    print('Image #4 zoom — radius 2e-20', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 2e-20, SIZE, 50000, **OPTS)
    save(r, palette_magenta_cyan, 'deep4_magenta_zoom.png', SIZE)

    print('Image #5 zoom — radius 8e-23', flush=True)
    r = render_perturbation(CENTER_RE, CENTER_IM, 8e-23, SIZE, 200000, **OPTS)
    save(r, palette_orange_green, 'deep5_orange_zoom.png', SIZE)

    print('\ndone', flush=True)
