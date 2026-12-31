"""CLI-only MOSS ablation. Never writes to production masks, prompt caches or editions."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"), str(ROOT/"tools")]
from mip.runtime import digest, fingerprint, local, local_gpu_job


def source(path):
    item = local(ROOT/"Logs", Path(path))
    if item.suffix.lower() != ".png" or not item.is_file():
        raise ValueError("Нужен проверочный PNG в Logs")
    return item


def description(key, msg):
    """Use a separate, read-only path for stock conditioning. Don't modify WORDS or disk state."""
    from mip import moss_prompts
    def custom(root, weights, torch, comfy):
        if msg == "comic":
            hit = moss_prompts.read_cache(root/"Logs/moss-prompts", moss_prompts.key_for(root, torch), torch)
            if not hit:
                raise ValueError("Сначала нужен штатный кэш comic")
            return hit
        head = comfy.sd.load_clip([weights["mossclip"]], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        entries = tuple(head.encode_from_tokens_scheduled(head.tokenize(moss_prompts.TEMPLATE.format(s)))
                        for s in (msg, ""))
        blob = moss_prompts.pack(entries, torch)
        from moss_hex import MAX_TOKENS
        tokens=entries[0][0][0].shape[1]
        if tokens>MAX_TOKENS:
            raise ValueError(f'MOSS encoder returned {tokens} tokens, limit {MAX_TOKENS}')
        if tokens<=512 and len(blob)<=moss_prompts.LIMIT:
            ready=moss_prompts.unpack(blob,torch)
        else:
            # Live conditioning only. Never increase the size accepted from
            # an external cache file or write these private embeddings to it.
            def cpu(t):
                if t is None:
                    return None
                x=t.detach().to(device='cpu',copy=True).contiguous()
                if not x.numel() or not torch.isfinite(x).all():
                    raise ValueError('Invalid live conditioning')
                return x
            ready=[]
            for branch in entries:
                tensor,info=branch[0]
                if (tensor.ndim!=3 or tensor.shape[0]!=1 or not tensor.is_floating_point()
                        or not 1<=tensor.shape[1]<=MAX_TOKENS or not 128<=tensor.shape[2]<=16384):
                    raise ValueError('Unexpected live MOSS text shape')
                ready.append([[cpu(tensor),{k:cpu(v) for k,v in info.items()}]])
            ready=tuple(ready)
        return ready,dict(mode="experiment",key=key,tokens=tokens,
                          sha256=hashlib.sha256(blob).hexdigest())
    return patch.object(moss_prompts, "conditioning", custom)


def experiment(scan, hint, prompt, fan):
    from moss_hex import check,MAX_CHARS
    if (not 0 <= fan <= 1 or not prompt.strip() or len(prompt) > MAX_CHARS
            or any(t in prompt for t in ("<|", "|>", "\0"))):
        raise ValueError("Недопустимый текст или коэффициент")
    if len(prompt)>1024:
        check(prompt)
    from studio_anima import torch
    import moss_worker
    import moss_author_render
    from moss_author_keep import verify
    from moss_guided_render import cue
    from mip import moss_native, moss_prompts, moss_author, moss_resident
    torch.set_num_threads(4)
    home = ROOT/"models/moss-author/author02-ready"
    meta, table = verify(home) if fan else (None, None)
    layers = len(table) if table else 0
    code = [Path(m.__file__) for m in (moss_worker, moss_native, moss_prompts, moss_author,
                                      moss_resident, moss_author_render)]
    recipe = dict(version="study/1", source=digest(scan), hint=digest(hint) if hint else None,
                  prompt=prompt, text_environment=moss_prompts.key_for(ROOT, torch),
                  fan=fan, adapter=meta["proof"]["sha256"] if meta else None,
                  script=digest(Path(__file__)), implementation={p.name:digest(p) for p in code})
    base = local(ROOT/"Logs", Path("scene-moss"))
    base.mkdir(exist_ok=True, parents=True)
    tag = fingerprint(recipe)
    dest = local(base, Path(tag))
    if dest.exists():
        doc = json.loads((dest/"trial.json").read_text("utf8"))
        if (doc["recipe"] != recipe or digest(dest/"raw.png") != doc["sha256"]
                or digest(dest/"native.json") != doc["native"]):
            raise ValueError("Изменился результат предыдущего опыта")
        return dest
    tmp = base/(".partial-"+uuid.uuid4().hex)
    tmp.mkdir()
    with (torch.inference_mode(), description(tag, prompt),
          moss_author_render.loader(table, fan, False),
          cue(scan, hint) if hint else nullcontext() as info):
        moss_native.render(ROOT, scan, tmp, hot=4, full=True)
    native = json.loads((tmp/"native.json").read_text("utf8"))
    rec = native["receipt"]
    if (native["source"] != recipe["source"] or digest(scan) != recipe["source"]
            or native["sha256"] != digest(tmp/"raw.png")
            or rec["memory"].get("author_layers", 0) != layers
            or rec["memory"].get("author_scale", 0) != fan
            or rec["seed"] != 7 or rec["cfg"] != 3 or rec["steps"] != 30 or rec["sampler"] != "er_sde"
            or (prompt != "comic" and rec["text"]["key"] != tag)
            or (hint and digest(hint) != recipe["hint"])):
        raise ValueError("Режим эксперимента изменился")
    report = dict(recipe=recipe, native=digest(tmp/"native.json"), sha256=native["sha256"],
                  elapsed=native["elapsed"], peak=rec["peak_torch_mib"], cue=info)
    (tmp/"trial.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description="Сравнить условия MOSS вне рабочих изданий")
    parser.add_argument("--scan", required=True, help="Серый PNG относительно Logs")
    parser.add_argument("--hint", help="Необязательный RGB PNG на той же сетке")
    parser.add_argument("--prompt", default="comic")
    parser.add_argument("--fan", type=float, default=0.)
    args = parser.parse_args()
    with local_gpu_job(ROOT):
        out = experiment(source(args.scan), source(args.hint) if args.hint else None, args.prompt, args.fan)
        print("SCENE_PROBE", out.name, flush=True)


if __name__ == "__main__":
    main()
