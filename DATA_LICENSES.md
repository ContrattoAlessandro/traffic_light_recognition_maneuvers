# Licenses of the data

The [MIT license](LICENSE) covers the code of this repository. No dataset is redistributed here, but the files below
derive from public datasets and follow the terms of their sources. Taken together they allow **non-commercial research
use only**, and the same holds for any model weights trained with this code on these datasets.

| Dataset | Terms | What derives from it in this repository |
|---|---|---|
| [OpenLane-V2](https://github.com/OpenDriveLab/OpenLane-V2) | data under CC BY-NC-SA 4.0; the images come from Argoverse 2 and nuScenes, whose terms also apply | the tune split, the pictogram labels, half of the junction audit, four example frames |
| [DTLD v2.0](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/driveu-traffic-light-dataset/) | own research and teaching only; the data may not be passed on to third parties | session and frame names in the splits, the reviewed routes, half of the junction audit; no image |
| [ATLAS](https://url.fzi.de/ATLAS) | CC BY-NC-SA 4.0 | session names of the held-out split |
| [BDD100K](https://bdd-data.berkeley.edu) | educational, research and not-for-profit use | nothing |
| [LISA Traffic Light Dataset](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset) | CC BY-NC-SA 4.0 | two example frames |
| [S2TLD](https://github.com/Thinklab-SJTU/S2TLD) | MIT | one example frame |
| [VZC-TLD](https://leotac.github.io/vzc-tld) | CC BY-NC 4.0 | one example frame |

- **Splits and hand labels** (`splits/`, `annotations/`): names of sessions, segments and frames, the boxes of the
  lights that were labelled by hand, and our labels. They are of use only next to the original datasets, which have to
  be obtained from their providers.
- **Example frames** (`docs/examples/`): crops of single frames with the predictions of two models drawn on them.
- **Evaluation files** (`results/`): scores only.

Check the current terms with each provider before using the data; this page is a summary and not legal advice.
