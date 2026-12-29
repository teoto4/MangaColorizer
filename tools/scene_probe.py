"""Run offline scene analysis on an explicit sequence. No colour generation or promotion."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"), str(ROOT/"tools")]
import translate
from mip import scene_models, scene_notes, scene_detail
from mip import translation_models as models
from mip.runtime import local, digest


def main():
    parser = argparse.ArgumentParser(description="Сравнить локальное чтение сцен")
    parser.add_argument("--model", default="qwen35-9b",
                        choices=("qwen35-9b", "qwen3-vl-4b", "gemma4-12b", "qwen36-27b"))
    parser.add_argument("--folder", help="Каталог относительно input")
    parser.add_argument("--work", help="Ключ отдельного произведения, латиница")
    parser.add_argument("--pages", help="Номера по порядку, начиная с 1")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--colour-input", action="store_true")
    parser.add_argument("--samples", help="Локальный JSON с областями в Logs")
    parser.add_argument("--regions", help="Сравнить весь лист и выбранные фрагменты из JSON в Logs")
    parser.add_argument("--restore", action="store_true", help="Только восстановить веса")
    opts = parser.parse_args()
    if opts.restore:
        if opts.model == "qwen35-9b":
            parser.error("Базовая модель устанавливается в составе Character Studio")
        scene_models.restore(ROOT, opts.model)
        print("Проверены файлы", opts.model)
        return
    if not opts.folder or not opts.work or not opts.pages:
        parser.error("Нужны --work, --folder и --pages")
    book = local(ROOT/"input", Path(opts.folder))
    ordered = translate.choose(translate.images(book), opts.pages)
    refs = None
    if opts.samples:
        path = local(ROOT/"Logs", Path(opts.samples))
        data = json.loads(path.read_text("utf-8-sig"))
        if data.get("work") != opts.work:
            raise ValueError("Набор образцов относится к другой книге")
        refs = {int(k):v for k, v in data["pages"].items()}
    detail = []
    if opts.regions:
        if opts.samples or opts.colour_input or opts.independent:
            parser.error("Проверка деталей использует два вида одного серого листа без истории")
        data = json.loads(local(ROOT/"Logs", Path(opts.regions)).read_text("utf-8-sig"))
        if data.get("work") != opts.work:
            raise ValueError("Разметка относится к другой книге")
        for number, path in ordered:
            spec = data["pages"][str(number)]
            if spec["sha256"] != digest(path) or not spec["regions"]:
                raise ValueError("Разметка относится к другому листу")
            detail.append((path, spec["regions"]))
    profile = None if opts.model == "qwen35-9b" else opts.model
    with models.worker(ROOT, "vision", vision_profile=profile) as (run, stamp):
        if detail:
            print("Результат", scene_detail.compare(ROOT, detail, run, stamp))
            return
        out = scene_notes.study(ROOT, opts.work, ordered, run, stamp,
                                context=not opts.independent, gray=not opts.colour_input,
                                references=refs, log=lambda *a:print(*a, flush=True))
        print("Результат", out)


if __name__ == "__main__":
    main()
