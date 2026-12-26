"""CPU-only HRNet. Share OpenCV from the main app with the same Python ABI."""
import json
import os
from pathlib import Path
import sys

ENGINE = Path(__file__).resolve().parent
RT = ENGINE / 'studio_runtime'


def main():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(RT / 'face'))
    sys.path.append(str(ENGINE / 'python/Lib/site-packages'))
    from importlib.metadata import version
    import cv2
    import numpy as np
    import torch
    from anime_face_detector._landmark import load_landmark_model
    if version('anime-face-detector') != '0.1.0':
        raise ValueError('Landmark package version mismatch')
    if sys.argv[1] == '--verify':
        return
    torch.set_num_threads(3)
    path = Path(sys.argv[1])
    cfg = json.loads((path / 'boxes.json').read_text('utf8'))
    model = load_landmark_model(str(RT / 'comfy/models/analysis/landmarks.safetensors'))
    output = []
    for item in cfg:
        image = cv2.imdecode(np.fromfile(path / item['image'], np.uint8), cv2.IMREAD_COLOR)
        points = model.detect(image, np.asarray([item['box']]))[0]
        output.append(points.tolist())
    (path / 'landmarks.json').write_text(json.dumps(output, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
