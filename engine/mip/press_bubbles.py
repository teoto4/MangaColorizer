"""One local, pinned, optional estimate of speech-balloon geometry.

Only the original grey scan enters the CPU graph. No URL processing or
runtime download. The mask is a conservative veto, not an instruction to
colour. See MODEL_REGISTRY.md for the source, weights and preprocessing.
"""

from hashlib import sha256
import cv2
import numpy as np
from .runtime import local

MODEL = '96f55109b4bc5435565ced0e3a71f39442d31746e1e49c5f532d0328e8a4fe40'
SIZE = 3752020


def _model(root):
    path = local(root, root / 'models/lettering/balloon.onnx')
    if not path.is_file():
        return None
    if path.stat().st_size != SIZE:
        raise ValueError('Некорректный размер модели облачков')
    data = path.read_bytes()
    if sha256(data).hexdigest() != MODEL:
        raise ValueError('Изменилась модель облачков')
    return data


def available(root):
    """Match the optional model without creating an inference session."""
    return _model(root) is not None


def _frame(gray):
    # Fit without stretching or changing the axes of a vertical caption.
    h, w = gray.shape
    scale = min(768 / w, 1024 / h)
    dx, dy = max(1, round(w * scale)), max(1, round(h * scale))
    l, t = (768 - dx) // 2, (1024 - dy) // 2
    area = np.s_[t : t + dy, l : l + dx]
    frame = np.full((1024, 768), 255, np.uint8)
    frame[area] = cv2.resize(
        gray, (dx, dy), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    return ((frame.astype('f') / 255.0 - 0.449) / 0.226)[None, :, :, None], area


def geometry(image, size):
    # Quantize the two observations once on the native network grid so they
    # can be replayed and compared without a second inference.
    if image.ndim != 3 or image.shape[2] != 2 or image.dtype != np.uint8:
        raise ValueError('Неверные данные облачков')
    maps = cv2.resize(image.astype('f') / 255, size, interpolation=cv2.INTER_LINEAR)
    ink, conf = maps.transpose(2, 0, 1)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink >= 0.5), connectivity=8)
    counts = stats[:, 4]
    c = np.bincount(ids.ravel(), weights=(ink + conf).ravel(), minlength=n)
    valid = (counts >= 60) & (c >= 1.2 * counts)
    valid[0] = False
    return valid[ids], ink, int(valid.sum())


def estimate(root, g, stop):
    if stop():
        raise InterruptedError('Проверка реплик остановлена')
    data = _model(root)
    if data is None:
        return None
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    net = rt.InferenceSession(data, sess_options=opts, providers=['CPUExecutionProvider'])
    frame, area = _frame(g)
    logits = net.run(['logits'], {'image': frame})[0]
    if logits.shape != (1, 1024, 768, 3) or not np.isfinite(logits).all():
        raise ValueError('Некорректная геометрия облачков')
    if stop():
        raise InterruptedError('Проверка реплик остановлена')
    raw = logits[0][area][:, :, (0, 2)]
    pixels = np.uint8(np.rint(255.0 / (1 + np.exp(-np.clip(raw, -40, 40)))))
    return pixels, dict(sha256=MODEL, runtime=rt.__version__, provider='CPUExecutionProvider')
