"""Replay a verified story prompt with ONLY a different, locally trained adapter.

Use the studio runtime. No changes to the reading edition, its RAW, or a preset.
"""
import argparse
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tools")]
from mip.runtime import digest, fingerprint, local, local_gpu_job


def read(path):
    return json.loads(path.read_bytes())


def original(job, number):
    edition = read(local(job, Path("edition.json")))
    plan = local(job, Path("plan.json"))
    pages = read(plan)["pages"]
    if digest(plan) != edition["plan"] or not 1 <= number <= len(pages) == len(edition["pages"]):
        raise ValueError("Edition or page changed")
    page, row = pages[number - 1], edition["pages"][number - 1]
    name = f"{number:03}.png"
    scan = local(job, Path("scans") / name)
    raw = local(job, Path("Raw") / name)
    if (row["file"] != name or row["index"] != number or page["index"] != number
            or row != read(local(job, Path("proof") / f"{number:03}.json"))
            or page["action"] != "color" or row["action"] != "color" or page["size"] != row["size"]
            or row["source"] != page["sha256"] or page["scan"] != digest(scan) or row["sha256"] != digest(raw)):
        raise ValueError("Wrong baseline")
    tag = row["details"]["tag"]
    base = local(ROOT / "Logs/scene-moss", Path(tag))
    trial = read(local(base, Path("trial.json")))
    recipe = trial["recipe"]
    receipt = local(base, Path("native.json"))
    prior = read(receipt)
    if (trial["native"] != digest(receipt) or trial["sha256"] != row["sha256"]
            or prior["sha256"] != row["sha256"] or prior["size"] != page["size"]
            or prior["source"] != page["scan"] or recipe["source"] != page["scan"]
            or tag != fingerprint(recipe) or recipe["hint"] or recipe["fan"] or recipe["adapter"]
            or not page["prompt"].strip() or page["prompt"] == "comic"
            or recipe["prompt"] != page["prompt"] or prior["receipt"]["text"]["key"] != tag):
        raise ValueError("Expected a text-only scene baseline on the original grid")
    return scan, recipe, prior


def compare(prior, fresh, tag, strength, layers):
    for key in ("version", "size", "source", "padded", "padding", "model", "cache", "weights", "code"):
        if prior[key] != fresh[key]:
            raise ValueError("Native geometry or model changed: " + key)
    a, b = prior["receipt"], fresh["receipt"]
    for key in ("seed", "steps", "cfg", "sampler", "manifest", "layers"):
        if a[key] != b[key]:
            raise ValueError("Different solver: " + key)
    if (b["memory"]["loader"] != a["memory"]["loader"] or b["memory"]["author_layers"] != layers
            or not layers or b["memory"]["author_scale"] != strength
            or b["text"]["key"] != tag or b["text"]["sha256"] != a["text"]["sha256"]):
        raise ValueError("Prompt features or adapter mismatch")


def experiment(job, number, study, run, strength, dest):
    if not 0 < strength <= 1.5:
        raise ValueError("Invalid trial strength")
    scan, recipe, prior = original(job, number)
    from studio_anima import torch
    import moss_worker
    import moss_author_render
    import moss_scene_probe
    from mip import moss_native, moss_prompts, moss_author, moss_resident
    torch.set_num_threads(4)
    moss_author_render.check_native(prior)
    code = [Path(m.__file__) for m in (moss_worker, moss_native, moss_prompts, moss_author,
                                      moss_resident, moss_author_render)]
    if (recipe["implementation"] != {p.name: digest(p) for p in code}
            or recipe["script"] != digest(Path(moss_scene_probe.__file__))
            or recipe["text_environment"] != moss_prompts.key_for(ROOT, torch)):
        raise ValueError("Scene driver changed")
    proof, table = moss_author_render.adapter(study, run, None)
    if not table:
        raise ValueError("No adapter. Unadapted RAW must not be regenerated.")
    params = dict(version="story-fan/1", scene=fingerprint(recipe), reference=prior["sha256"],
                  code=digest(Path(__file__)), proof=proof, strength=strength, number=number)
    tag = fingerprint(params)
    if dest.exists():
        manifest = read(local(dest, Path("probe.json")))
        if (manifest["params"] != params or manifest["image"] != digest(local(dest, Path("raw.png")))
                or manifest["native"] != digest(local(dest, Path("native.json")))):
            raise ValueError("Another trial already exists here")
        compare(prior, read(dest / "native.json"), tag, strength, len(table))
        return manifest
    work = dest.with_name(".probe-" + uuid.uuid4().hex)
    work.mkdir(parents=True)
    with (torch.inference_mode(), moss_scene_probe.description(tag, recipe["prompt"]),
          moss_author_render.loader(table, strength, False)):
        moss_native.render(ROOT, scan, work, hot=prior["cache"]["hot"], full=True)
    fresh = read(work / "native.json")
    compare(prior, fresh, tag, strength, len(table))
    if digest(work / "raw.png") != fresh["sha256"] or digest(scan) != fresh["source"]:
        raise ValueError("Scan or result changed")
    report = dict(params=params, native=digest(work / "native.json"), image=fresh["sha256"],
                  elapsed=fresh["elapsed"], peak=fresh["receipt"]["peak_torch_mib"])
    moss_author_render.save(work / "probe.json", report)
    work.rename(dest)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("number", type=int)
    cli.add_argument("study", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("strength", type=float)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base = ROOT / "Logs"
    with local_gpu_job(ROOT):
        print("Verified", experiment(local(base, args.job), args.number, local(base, args.study),
                                     args.run, args.strength, local(base, args.output)), flush=True)
