# Example frames

R (left) and the baseline M (right) on the same crop of the same frame. The frames were drawn at random (seed 0), without
looking at the output of either model, by

```bash
python scripts/make_examples.py --without-dtld --out docs/examples
```

Thick boxes are the lights a model uses for its decision, thin ones the lights it ignores, white ones the labelled
lights. R writes the pictogram it reads on each light, M the maneuvers it assigns to it (S, L, R). Below each crop are
the color each model gives to every maneuver and the ground truth; LISA and S2TLD have no labels per maneuver, VZC-TLD
one stop or go label per image.

| File | Source | Terms |
|---|---|---|
| `00.jpg`, `01.jpg` | OpenLane-V2, subset A (Argoverse 2), val | CC BY-NC-SA 4.0 |
| `02.jpg`, `03.jpg` | OpenLane-V2, subset B (nuScenes), val | CC BY-NC-SA 4.0 |
| `04.jpg`, `05.jpg` | LISA Traffic Light Dataset, test, day and night | CC BY-NC-SA 4.0 |
| `06.jpg` | S2TLD, 1920 × 1080 | MIT |
| `07.jpg` | VZC-TLD | CC BY-NC 4.0 |
| `examples_in_distribution.jpg` | `00` to `03` on one sheet | |
| `examples_out_distribution.jpg` | `04` to `07` on one sheet | |

The frames are cropped and resized, and the predictions are drawn on them; the copyright stays with the providers of the
datasets ([`DATA_LICENSES.md`](../../DATA_LICENSES.md)). DTLD, the fifth test set, is left out because its terms do not
allow its images to be passed on.
