# Planned-route labels for DTLD (2026-10-23)

DTLD marks a lamp `relevant` when it serves the vehicle's planned route, but the
route itself is not annotated. This experiment infers the route per session and
derives counterfactual relevance for the other routes (left / straight / right),
as groundwork for an intent-conditioned relevance ablation.

## Cues

- **Pictograms.** A relevant arrow names the route; a comparable-size
  (h ≥ 0.6 × median relevant h) front-facing non-relevant arrow excludes its route.
  Votes are pooled over the session (one session = one intersection approach);
  a route is excluded if more than 20% of informative frames exclude it.
- **GPS.** Approach bearing over the last ~40 m vs. bearing from the last frame to
  the first frame of the next session in the same route folder. Used only when the
  gap is ≤ 20 s and ≤ 150 m. |turn| ≤ 25° → straight, 45–150° → left/right.

Confidence: `high` = pictograms give one route and GPS agrees; `medium` = one cue
decides; `low` = no cue narrows it to one route (defaults to straight);
`conflict` = the cues disagree, or the pictogram votes contradict each other.

## Counterfactual rule

For route r: lamps whose arrow serves r are relevant. If the annotator used one of
those arrows, circles keep their annotation (DTLD often marks arrow + circle).
If r has its own head that the annotator did not use, the circles serve another
route and become non-relevant. With no arrow for r, the circles serve it.
Relevant lamps outside the front-facing vehicle group (pedestrian, unknown
pictogram, …) keep their annotation. Applied to the inferred route, the rule
reproduces the annotator's relevant set in 26,867 / 26,940 train frames and
11,871 / 11,899 test frames where it applies (`rule_ok`).

## Results (current heuristics)

| | Train | Test |
|:--|--:|--:|
| Sessions | 1,478 | 632 |
| Sessions where the route changes ≥1 frame's label | 336 | 159 |
| Frames where the route changes the label | 3,767 | 1,722 |
| Pictogram vs GPS agreement (both available) | 70 / 88 | 38 / 45 |

Only the 495 sessions where the route matters need review; the others are
label-invariant to the route.

## Files

- `route_labels.py` → `datasets/DTLD_route/route_frames.json` (per frame: route,
  confidence, `rule_ok`, `route_matters`, counterfactual relevant ids and class per
  route) and `route_sessions.json` (per session: cues and decision).
- `make_review.py` + `review_template.html` → `datasets/DTLD_route/review.html`,
  a self-contained review page (images load from `../DTLD_jpg/`). Generated
  outputs stay under the git-ignored `datasets/`.

## Review loop

```sh
python experiments/route_labels_20261023/route_labels.py
python experiments/route_labels_20261023/make_review.py
# open datasets/DTLD_route/review.html, review, "Export reviews"
python experiments/route_labels_20261023/route_labels.py --overrides route_review_export.json
```

If the browser blocks local images, serve the folder:
`python -m http.server 8765 --directory datasets` → http://127.0.0.1:8765/DTLD_route/review.html.
Reviews autosave in the browser; export regularly. Sessions are ordered
conflict → low → medium → high.
