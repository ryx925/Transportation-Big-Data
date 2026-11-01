# Final visual review

All three final PNGs were inspected panel by panel and as complete figures. No clipping, broken Chinese glyphs, title/axis collisions or ambiguous units were observed. Final plot-area alignment and minimum 5 pt PDF glyph checks passed. Rendered collision checks: 0 FAIL, 0 WARN for every figure.

| Figure/panel | Evidence and statistical unit | Review |
|---|---|---|
| Learning a | All 435 checkpoints; mean found fraction ± between-scene SD over fixed 120 scenarios; one training seed | Curve, clipped 0–100% band, best-model marker, labels and x units consistent |
| Learning b | Same checkpoints/scenarios; actual mean-return selection criterion ± scenario SD | Same visual convention; marker corresponds to 3,472,776 steps; not a seed CI |
| Diagnostics a | Raw frequency over all 1,000 test episodes | No exclusions; mean line and median title checked against audited values |
| Diagnostics b | Per-scene normalized mean accounting components | Three components total 100%; no independent-treatment uncertainty claimed; 0.17% label remains legible despite narrow bar |
| Routes a–d | Four explicitly selected examples, not aggregate replicates | Same 960m scale, geometry and colors; all actual model paths and found/missed masks; source replay exact |

Three contained fill overlays in the diagnostic PDF are intentional numeric labels fully inside background accounting fills, not collisions. The source preflight's raster-export warning is reviewed separately in source.log; PNG 600 dpi and editable SVG are the requested display formats, not a journal TIFF submission bundle.

No delivered figure asserts an obstacle-only causal effect. Original highway comparison remains in the text with geography, density, starting-position and perception differences stated. All data and checkpoint selection are unchanged.
