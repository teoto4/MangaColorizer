"""On-demand CPU masks from the same registered SAM as Fix. No session is cached here."""

import numpy as np
from . import press_stream_film as film, press_streak, press_pigment as pg, press_spatial
from .runtime import Registry, digest

VERSION = "three-prompts-1"


def _mask(om, decoder, feed, shape, coordinates, labels):
    import cv2

    values, scores = om.decode(decoder, feed, [coordinates], [labels], shape)
    if (
        values.shape[-2:] != (256, 256)
        or values.size != scores.size * 256 * 256
        or not (1 <= scores.size <= 8)
    ):
        raise ValueError("unexpected stream decoder outputs")
    if not np.isfinite(values).all() or not np.isfinite(scores).all():
        raise ValueError("nonfinite stream evidence")
    raw = values.reshape(-1, 256, 256)[int(scores.argmax())]
    if np.max(np.abs(raw)) > 65504:
        raise ValueError("invalid logit range")
    # Keep diagnostic and live logits on the same half precision grid.
    value = raw.astype("f2").astype("f")
    return cv2.resize(value, shape[::-1], interpolation=cv2.INTER_LINEAR) > 0


def _masks(om, decoder, feed, shape, anchor, stop):
    x, y, r, b = anchor["box"]
    point = anchor["point"]
    box = [[x, y], [r - 1, b - 1]]
    out = []
    for coords, labels in ((box + [point], [2, 3, 1]), (box, [2, 3]), ([point], [1])):
        pg._poll(stop)
        out.append(_mask(om, decoder, feed, shape, coords, labels))
    return out


def _session(path):
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 3
    options.log_severity_level = 3
    return rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.encoder = None
        self.decoder = None

    def _open(self):
        if self.model is not None:
            return
        model = Registry(self.root).resolve("mask")
        if (
            model.name != "sam2.1-tiny"
            or model.backend != "onnx"
            or model.version()["order"]
            != [f"sam2.1_hiera_tiny.{part}.onnx" for part in ("encoder", "decoder")]
        ):
            raise ValueError("unexpected mask model")
        model.verify()
        self.encoder, self.decoder = (_session(w.path) for w in model.weights)
        self.model = model

    def __call__(self, g, side, stop):
        anchors = press_streak.proposals(g, side, stop, cap=4)
        note = dict(anchors=anchors, tests=[], version=VERSION)
        if not anchors:
            return [], note
        # A vote cannot win simply because a competing query was skipped.
        if len(anchors) > 3 or press_spatial._free() < 2500 * 1024**2:
            raise ValueError("unsafe proposal budget")
        from pathlib import Path
        import object_mask as om

        self._open()
        note.update(
            weights=self.model.version(),
            runtime="CPUExecutionProvider",
            decoder=digest(Path(om.__file__)),
        )
        pg._poll(stop)
        feed = om.encode(self.encoder, g)
        outputs = []
        for i, anchor in enumerate(anchors):
            masks = _masks(om, self.decoder, feed, g.shape, anchor, stop)
            pg._poll(stop)
            hit = film.detect(g, *masks)
            note["tests"].append(dict(anchor=i, reason=hit["reason"], stats=hit["stats"]))
            if hit["reason"] == "shaded_film" and hit["core"].any():
                outputs.append(
                    dict(
                        confidence=hit["confidence"],
                        stats=hit["stats"],
                        rough=masks[0] & masks[1] & masks[2],
                        anchor=i,
                    )
                )
        pg._poll(stop)
        return outputs, note
