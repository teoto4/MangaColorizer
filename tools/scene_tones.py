"""Print comparable skin-light statistics for native MOSS renders. No edits."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"engine"))
from mip.scene_exposure import check
from mip.runtime import digest, local


def load(folder, file, expected, mode):
    path = local(folder, Path(file))
    with Image.open(path) as im:
        if im.mode != mode or im.format != 'PNG' or im.n_frames != 1 or im.width * im.height > 32_000_000:
            raise ValueError("Неверный формат проверки")
        pixels = np.array(im)
    if digest(path) != expected:
        raise ValueError("Файл изменился")
    return pixels


def compare(root, fields, renders):
    base = local(root/"Logs", Path(fields))
    guide = json.loads(local(base, Path("guide.json")).read_bytes())
    sha = guide["scan"]["sha256"]
    mask = guide["mask"]["sha256"]
    gray = load(base, "scan.png", sha, "L")
    labels = load(base, "labels.png", mask, "L")
    items = []
    for path in renders:
        directory = local(root/"Logs", Path(path))
        proof = json.loads(local(directory, Path("native.json")).read_bytes())
        if proof["source"] != sha:
            raise ValueError("Раскраска другой страницы")
        rgb = load(directory, "raw.png", proof["sha256"], "RGB")
        items.append(dict(sha256=proof["sha256"], result=check(gray, rgb, labels)))
    return dict(scan=sha, mask=mask, items=items)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Сравнить свет на маске. Пути относительно Logs")
    cli.add_argument("--guide", type=Path, required=True, help="Каталог с guide.json")
    cli.add_argument("renders", type=Path, nargs="+", help="Каталоги с native.json и raw.png")
    args = cli.parse_args()
    print(json.dumps(compare(ROOT, args.guide, args.renders), indent=2, allow_nan=False))
