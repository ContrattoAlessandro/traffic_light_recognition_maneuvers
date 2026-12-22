"""A trained run of R or of M applied to single images: the lights it finds and the color it gives every maneuver.

Used by the scripts that draw predictions (``scripts/make_examples.py``, ``scripts/run_video.py``). It decodes exactly
as the evaluation does, which reads cached detections instead (``dtsu.evaluation``, ``dtsu.moves_evaluation``).
"""

from dataclasses import dataclass

import torch

from . import factorized, model, moves
from .boxes import suppress, to_xyxy
from .rules import LAMP_COLORS, PICTOGRAMS, junction_rule, us_rule

MOVE_LETTERS = {"straight": "S", "left": "L", "right": "R", "uturn": "U", "generic": "G"}


@dataclass(frozen=True)
class Light:
    """A detected light. R reads its pictogram, M the maneuvers it governs."""

    box: list  # xyxy, in pixels of the image
    color: str
    score: float
    used: bool  # the decoder reads it: it belongs to the junction ahead (R) or is relevant (M)
    picto: str | None = None  # R
    moves: frozenset | None = None  # M; None for an irrelevant light

    def letters(self):
        """The maneuvers M assigns to a relevant light, e.g. "L+S" (G: every maneuver, a light without arrows)."""
        return "+".join(MOVE_LETTERS[m] for m in sorted(self.moves))


class Predictor:
    """A run at one epoch and score threshold. The run's settings tell whether it is a factorized model or M."""

    def __init__(self, run, epoch, threshold, device="cuda"):
        self.threshold, self.device, self.resolution = threshold, device, model.run_args(run)["resolution"]
        self.is_m = moves.is_moves_run(run)
        self.names = moves.class_names(run) if self.is_m else None
        self.net = (moves if self.is_m else model).load_model(run, epoch, device)

    def lights(self, images):
        """Per RGB image (PIL), the lights above the threshold after NMS, highest score first."""
        x = torch.stack([model.to_input(im, self.resolution) for im in images]).to(self.device)
        if self.is_m:
            cls, score, boxes = moves.detect(self.net, x, len(self.names))
            read = self._read_m(cls)
        else:
            score, probs, boxes = factorized.detect(self.net, x)
            read = self._read_r(probs["picto"].argmax(-1), probs["color"].argmax(-1), probs["junction"] > 0.5)
        out = []
        for i, im in enumerate(images):
            k = torch.nonzero(score[i] > self.threshold).flatten()
            xyxy = to_xyxy(boxes[i][k], im.size)
            keep = suppress(xyxy, score[i][k])
            out.append(
                [
                    Light(box, score=float(score[i][q]), **read(i, q))
                    for q, box in zip(k[keep].tolist(), xyxy[keep].tolist(), strict=True)
                ]
            )
        return out

    @staticmethod
    def _read_r(picto, color, junction):
        return lambda i, q: {
            "picto": PICTOGRAMS[int(picto[i, q])],
            "color": LAMP_COLORS[int(color[i, q])],
            "used": bool(junction[i, q]),
        }

    def _read_m(self, cls):
        def read(i, q):
            governed, color = moves.parse_class(self.names[int(cls[i, q])])
            return {
                "moves": None if governed is None else frozenset(governed),
                "color": color,
                "used": governed is not None,
            }

        return read

    def maneuvers(self, lights, rule, side="right"):
        """The lights of one image -> {maneuver: color}, by the US rule ("us", for right- or left-hand traffic) or the
        German one ("junction"), as each model decodes them on OpenLane-V2 and on DTLD."""
        used = [x for x in lights if x.used]
        if self.is_m:
            return moves.assign_scored(
                [(x.moves, x.color, x.score) for x in used], side, "signal" if rule == "junction" else "dedicated"
            )
        read = [(x.picto, x.color, x.score) for x in used]
        return junction_rule(read) if rule == "junction" else us_rule(read, side)
