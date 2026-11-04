# Final visual and quantitative QA

Both PNGs inspected as complete figures and panel by panel. Chinese glyphs,
axis units, titles, caption spacing, scales, legends and physical alignment
are legible and consistent. No clipping or text/graphic collisions observed.

- Comparison a: all 1,000 scenes, matched budgets 0..375, final values carried
  forward after termination. Means and between-scene sample SD, clipped to
  [0,100]. The SD is not a training-seed confidence interval.
- Comparison b: all 1,000 paired terminal differences. Includes the 152 exact
  ties and one positive difference; histogram count is asserted to total 1,000.
  Dashed zero line and the broad left tail remain visible.
- Routes a/b: same scenario 632, chosen by upper median DQN terminal recall,
  with deterministic scene-index tie breaking. Same disease layout, start,
  960 m scale and geometry. Black dots indicate true targets, without claiming
  they are all detected. The captions explicitly state this.

Alignment passed for both two-panel figures. Minimum exported PDF text is
7 pt. Source validation: 20 PASS, 1 WARN, 0 FAIL. The single warning is PNG
instead of TIFF: the requested result display uses 600 dpi PNG and editable
SVG, and is not a journal submission raster bundle. Both final rendered PDF
collision checks passed with 0 FAIL and 0 WARN. Six contained-fill overlays
in the comparison are intentional legend/band geometry; no text is obscured.

Baseline routes use only public road/feasible-region geometry. Original
Fields2Cover trajectories are not claimed. DQN was frozen, and no additional
model training or test-based route tuning was performed. All failed and
battery-exhausted episodes remain in the quantitative summaries.
