"""Additional pinned vision pairs for offline experiments. No implicit downloads."""
import json
from pathlib import Path
import re
import shutil
import uuid

from . import portrait_judge
from .runtime import digest, local


def profile(root, name):
    cfg = json.loads(local(root, Path("Config/scene-models.json")).read_text("utf-8-sig"))
    if cfg["schema"] != 1 or name not in cfg["profiles"]:
        raise ValueError("Неизвестная модель анализа")
    spec = cfg["profiles"][name]
    if (not re.fullmatch(r"[\w.-]+/[\w.-]+", spec["repo"]) or ".." in spec["repo"]
            or not re.fullmatch("[0-9a-f]{40}", spec["commit"])):
        raise ValueError("Неизвестный источник")
    directory = local(root/"models", Path(spec["directory"]))
    for key in ("model", "vision"):
        row = spec[key]
        if (not re.fullmatch(r"[\w.-]+\.gguf", row["name"])
                or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or not 1 <= row["bytes"] <= 16*1024**3):
            raise ValueError("Неверное описание весов")
    return spec, directory


def verify(path, row):
    if (not path.is_file() or path.stat().st_size != row["bytes"]
            or digest(path) != row["sha256"]):
        raise ValueError("Проверьте файл "+path.name)


def files(root, name):
    server = local(root, portrait_judge.ENGINE)
    if digest(server) != portrait_judge.SERVER:
        raise ValueError("Изменилась сборка llama.cpp")
    spec, directory = profile(root, name)
    paths = {}
    for key in ("model", "vision"):
        path = local(directory, Path(spec[key]["name"]))
        verify(path, spec[key])
        paths[key] = path
    return server, paths, dict(hashes={k:spec[k]["sha256"] for k in paths})


def restore(root, name):
    from urllib.request import urlopen
    spec, directory = profile(root, name)
    directory.mkdir(exist_ok=True, parents=True)
    for key in ("vision", "model"):
        row = spec[key]
        target = local(directory, Path(row["name"]))
        if target.exists():
            verify(target, row)
            continue
        if shutil.disk_usage(directory).free < row["bytes"] + 20*1024**3:
            raise OSError("Недостаточно места")
        url = f'https://huggingface.co/{spec["repo"]}/resolve/{spec["commit"]}/{row["name"]}'
        temp = directory/(uuid.uuid4().hex+".part")
        with urlopen(url, timeout=120) as src, temp.open("xb") as dst:
            while block := src.read(4*1024**2):
                if dst.tell()+len(block) > row["bytes"]:
                    raise ValueError("Получен лишний блок данных")
                dst.write(block)
        verify(temp, row)
        if target.exists():
            raise FileExistsError(target)
        temp.rename(target)
    return files(root, name)
