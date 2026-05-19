# Render configs

Each JSON file in this directory captures the full set of parameters needed
to reproduce one render exactly. The PNG of the same name (e.g.
`deep7_v1.png`) is a snapshot of the image that config produces — keep them
in sync.

## Ranking

Configs marked `"status": "gold"` with a `"rank"` are the canonical "perfect"
renders. Lower rank = better (rank 1 is the best). Variants without `status`
or `rank` are exploratory and may be deleted at any time.

Some gold configs include `"palette_locked": true` or `"center_locked":
true` — the corresponding parameter is user-approved and must not be
changed. A fully-locked config has both flags set and only resolution /
NMax may vary in re-renders.

Current gold standards:

| rank | config            | targets       | palette_locked | center_locked |
|------|-------------------|---------------|----------------|---------------|
| 1    | `deep7_v1.json`   | image-12.png  | no             | no            |
| 2    | `deep6_v1.json`   | image-11.png  | **yes**        | **yes**       |
| 3    | `deep5_v1.json`   | image-9.png   | **yes**        | **yes**       |

## Active candidates (iterating)

- **deep7** → image-12 (gold; iterate only to surpass v1)

## Archived (back burner)

Marked `"status": "archived"`. Not being iterated; state preserved so the
render can be exactly reproduced when we return to it.

| config                    | targets       | notes |
|---------------------------|---------------|-------|
| `deep3_archived.json`     | image-8.png   | narrow-rings palette, sqrt scaling |
| `deep4_archived.json`     | image-10.png  | LUT-cyclic magenta/purple/cyan; ~3% glitch rate |

## Reproduce an image from a config

From the project root:

```bash
SDL_VIDEODRIVER=dummy python -c "
import sys, json
sys.path.insert(0, 'munafo_work')
from deep_zoom_munafo import render_from_config
render_from_config(json.load(open('munafo_work/configs/deep3_v1.json')))
"
```

Output lands in `/tmp/lp_deep/<output>` (where `<output>` is the config's
`output` field). To refresh the snapshot beside the config:

```bash
cp /tmp/lp_deep/deep3_v1.png munafo_work/configs/deep3_v1.png
```

## Config schema

```jsonc
{
  "name": "deep3_v1",                 // human label
  "description": "...",               // free-form notes
  "target_reference": "image-8.png",  // reference we're matching (optional)

  "center_re": "-1.7686678628...",    // mpmath-precision strings — keep as strings
  "center_im":  "0.00164558...",      // so trailing digits aren't lost

  "radius":   4.5e-7,                 // half-width of the view in c-space
  "size":     600,                    // half-resolution; image is 2*size × 2*size
  "max_iter": 50000,                  // perturbation iteration cap

  "palette": {                        // dispatched by "type" — see below.
                                      // "type" defaults to "narrow_rings".
    "type": "narrow_rings",
    "background":  [185, 140, 225],   // dominant field color (RGB 0..255)
    "ring_colors": [                  // cycled per ring as smooth grows
      [240, 220,  80],
      [230,  70,  70],
      [240, 140,  60],
      [220,  80, 180],
      [ 80, 220, 100]
    ],
    "period":       0.4,              // band spacing in the scaled smooth axis
    "phase_smooth": 200.0,            // raw smooth value mapped to t=0
    "ring_width":   0.25,             // ring half-width as fraction of a band
                                      //   0.5 = bands fully blend (no flat bg)
                                      //   0.25 = ring covers half, bg the rest
                                      //   0.1  = narrow rings, bg dominates
    "scaling":      "sqrt"            // "sqrt" — rings stay visually-spaced near boundary
                                      // "linear" — equal smooth-iter spacing
  },

  "overlay": {                        // passed to munafo_ordinary(...)
    "bin_strength": 0.12,             // ±fraction of 255 added per pixel from binary decomposition
    "dem_strength": 0.3               // max darkness of DEM boundary lines (0..1)
  },

  "output":   "deep3_v1.png",         // file written under /tmp/lp_deep/
  "snapshot": "deep3_v1.png"          // file co-located with this config
}
```

## Palette types

`palette.type` selects which factory builds the base palette. New types are
added by registering them in `PALETTE_FACTORIES` in `deep_zoom_munafo.py`.

### `narrow_rings` (default)

Flat `background` color with narrow rainbow rings cycling at multiples of
`period` in the `scaling`-transformed smooth axis. Used by **deep3** to put
narrow rainbow accents on a lavender field.

Fields: `background`, `ring_colors`, `period`, `phase_smooth`, `ring_width`,
`scaling`. (Documented inline in the schema above.)

### `lut_cyclic`

Linearly-interpolated cyclic palette through a list of `stops`, repeating
every `period` smooth-iter units. The classic LUT approach — gives smooth
rainbow bands rather than a single dominant field color. Used by **deep6**.

```jsonc
"palette": {
  "type": "lut_cyclic",
  "stops": [                          // list of RGB triples
    [240, 200,  80],
    [240, 160,  60],
    ...
  ],
  "period": 20.0                      // smooth-iter units per full cycle
}
```

## Adding a new config

1. Tune parameters in a one-off render until the image looks right.
2. Write the parameter values into a new `*.json` here (versioned: `_v1`,
   `_v2`, ...). Bump the version rather than overwriting — earlier configs
   should keep reproducing their snapshots.
3. Run the reproduce command above.
4. `cp /tmp/lp_deep/<output> munafo_work/configs/<snapshot>` to commit the
   PNG alongside the config.

## Notes

- Resolution does **not** change colors — `size` only subdivides into more
  pixels. The same `smooth` value at the same (x, y) in c-space produces the
  same color regardless of `size`. (DEM line width *does* shrink with higher
  `size` because the pixel-radius cutoff is in c-space.)
- The reference orbit is computed at mpmath precision derived from `radius`
  (`max(30, -log10(radius) + 25)` digits). Center coordinates must be passed
  as strings to preserve all digits.
- The math is in `deep_zoom_munafo.py`. `palette_narrow_rings` is the
  factory used by configs; `munafo_ordinary` adds binary-decomposition
  texture + DEM lines on top of any base palette.
