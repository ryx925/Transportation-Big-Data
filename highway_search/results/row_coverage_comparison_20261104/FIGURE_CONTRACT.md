# Figure contract

Question: how does learned highway search trade discovery speed for complete
road coverage against a geometry-only row sweep on exactly matched episodes?

Quantitative grid: (a) mean discovery versus action budget, with between-scene
SD; (b) paired terminal discovery differences for all 1,000 scenes. The first
panel establishes search speed, the second shows the completion tradeoff.
No training-seed uncertainty or causal decomposition is claimed.

Separate image plate: one predeclared upper-median DQN recall scene, showing
both complete routes at the same physical scale and on the same true layout.
It explains route behavior, not aggregate significance. All quantitative
results use every episode, including failures and exhausted batteries.

Backend: existing Python/Matplotlib workflow. Existing project typography and
palette only; new data logic. Export 183 mm wide PNG at 600 dpi, editable SVG;
PDFs are internal QA files, not a requested report. Minimum text 7 pt.
Run final axes-alignment, source, PDF text and collision checks. Inspect every
panel and complete image before delivery.

Source mapping: per-scene curves -> 376 action budgets (0..375), pad final
fraction after termination; scene mean and sample SD, clipped display band
to [0,100]. Paired terminal difference -> (DQN - row) percentage points.
No exclusions, smoothing or interpolated synthetic observations.

The row baseline implements the paper's FoV-width boustrophedon principle
with corridor clipping, BFS connectors and geometric gap completion. It is
not the original Fields2Cover library's exact trajectory. The frozen DQN
uses the original selected checkpoint. Both retain the original simulator's
movement, observation noise, rewards, battery, and reset seeds. The row
planner accesses public road and feasible-region masks only.
