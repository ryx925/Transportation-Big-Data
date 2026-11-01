# Results figure contract

Backend: Python / Matplotlib, reusing the project's established plotting backend.
Export: 183 mm wide, editable SVG and 600-dpi PNG. Identical internal PDFs support glyph/collision QA; no PDF report is delivered.
Style-only inheritance: the existing project palette and typography. Statistical logic is implemented for the new urban experiment rather than transplanting the highway comparison.

1. Learning figure: one question, whether the policy improves during training. Validation found fraction and return give task progress and the actual checkpoint-selection criterion. Mean ± between-scenario SD, fixed n=120, one training seed. Band is not a confidence interval across training seeds. All 435 complete checkpoints retained.
2. Diagnostic figure: one question, why final discovery remains incomplete. Full 1,000-scene frequency distribution establishes heterogeneity; a mean accounting decomposition separates found, ever-visible but not found, and never-visible targets. Decomposition is an accounting identity, not an independent-treatment inference; no inferential error bars are claimed. Every test case is retained.
3. Route figure: one question, which behaviors accompany the aggregate result. Four complementary cases are predeclared from the full results: first immediate zero-discovery LAND, median discovery, highest discovery, and most invalid actions among battery-exhausted scenes. All panels use the same spatial scale and masks. Marker fill distinguishes found versus missed targets; overlaid coverage is the actual union of visibility masks.

Analysis boundaries: synthetic disease layouts, same urban geography, one training seed. Highway versus urban is descriptive context, not a same-map obstacle ablation; road geometry, target support/density distribution, starts, and occlusion differ. No p-values or causal obstacle-only effect are claimed.

QA: actual scenario arrays and saved trajectories reconstruct all coverage; density, cardinal movement, invalid/action accounting, source hashes and validation selection are checked. Four cases are replayed only for interpretation, using the original batched greedy protocol and frozen validation-selected model, and must exactly reproduce original metrics/paths. Source, final plot-area alignment, glyph floor, rendered collisions and visual inspection are required.
