# Planned routes of the DTLD sessions (2026-10-23)

DTLD marks a lamp `relevant` when it serves the route the vehicle drives, but the route itself is not annotated. The
scripts of this folder infer it for every session, and a manual review confirms or corrects it.

**What the repository uses of it.** For the reviewed route, the rule of German intersections must give back the lamps
the annotators marked. The frames where it does not (`rule_ok` false after the review: 484 of train, 217 of test) are
listed in [`splits/dtld_route_review.json`](../../splits/dtld_route_review.json), and the route labels of the baseline M
([`dtsu/labels_dtld.py`](../../dtsu/labels_dtld.py)) leave them out as label quality control.

## How the route is inferred

- **Pictograms.** A relevant arrow names the route. A front-facing arrow that is not relevant and of comparable size
  (at least 0.6 times the median height of the relevant lamps) excludes its route. The votes are pooled over the session
  (one session is one approach to an intersection); a route is excluded when more than 20% of the informative frames
  exclude it.
- **GPS.** The heading over the last 40 m or so of a session against the direction from its last frame to the first
  frame of the next session in the same folder, used only when the gap is at most 20 s and 150 m. A turn of up to 25°
  means straight, one of 45° to 150° left or right.

The confidence is `high` when the pictograms give one route and GPS agrees, `medium` when one cue decides, `low` when
none narrows it to one route (straight is then assumed), and `conflict` when the cues disagree or the pictogram votes
contradict each other.

## The rule for the other routes

For every route of a frame, the relevant lamps are derived again:
- lamps whose arrow serves the route are relevant; if the annotator used one of them, the circles keep their annotation
  (DTLD often marks an arrow and a circle together);
- if the route has its own arrow and the annotator did not use it, the circles serve another route;
- without an arrow for the route, the circles serve it;
- relevant lamps outside the front-facing vehicle signals (pedestrian, unknown pictogram) keep their annotation.

Applied to the inferred route, before the review, the rule gives back the annotated lamps in 26,867 of 26,940 train
frames and 11,871 of 11,899 test frames where it applies.

| Before the review | Train | Test |
|:--|--:|--:|
| Sessions | 1,478 | 632 |
| Sessions where the route changes the label of at least one frame | 336 | 159 |
| Frames where the route changes the label | 3,767 | 1,722 |
| Pictograms and GPS agree, of the sessions where both decide | 70 / 88 | 38 / 45 |

Only the 495 sessions where the route matters were reviewed.

## Files

| File | Contents |
|---|---|
| `route_labels.py` | writes `datasets/DTLD_route/route_frames.json` (per frame: route, confidence, `rule_ok`, the relevant lamps of every route) and `route_sessions.json` (per session: cues and decision) |
| `make_review.py`, `review_template.html` | build the review page `datasets/DTLD_route/review.html`; it loads the images from `datasets/DTLD_jpg/` |
| `route_review_export.json` | the review, as exported from that page |

```bash
python annotations/route_labels_20261023/route_labels.py        # infer the routes
python annotations/route_labels_20261023/make_review.py         # build the page, review the sessions, export
python annotations/route_labels_20261023/route_labels.py \
    --overrides annotations/route_labels_20261023/route_review_export.json    # apply the review
```

If the browser blocks local images, serve the folder with `python -m http.server 8765 --directory datasets` and open
<http://127.0.0.1:8765/DTLD_route/review.html>.
