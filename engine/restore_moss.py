"""Offline I2I reconstruction worker. Only cropped monochrome tiles enter the model."""

from pathlib import Path
import gc, sys, os, time, json, re

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "engine"))
from mip.runtime import local_gpu_job, digest
from mip import moss_resident as mr, moss_native as mn, moss_prompts as mp

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
lorafile = root / "models/scan-restoration/moss_i2i_decensor_v2.safetensors"
adaphash = json.loads((root / "Config/scan-restore.json").read_bytes())[lorafile.name]


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


words = ("no bar censor, no mosaic censor, uncensored", "")
seed = 20
steps = 50


def log(*v):
    print(time.strftime("%H:%M:%S"), *v, flush=True)


def write(p, data):
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    q.replace(p)


def verify():
    m = json.loads((root / "Config/moss-probe.json").read_bytes())
    base, encoder = [root / "models/moss-probe" / m[k]["name"] for k in ("moss", "mossclip")]
    vfile = root / "models/flux2-vae.safetensors"
    vhash = next(
        x["sha256"]
        for x in json.loads((root / "artifacts.json").read_bytes())
        if x["kind"] == "model" and x["name"] == vfile.name
    )
    require(
        digest(lorafile) == adaphash and digest(vfile) == vhash and digest(base) == mr.BASE,
        "Invalid MOSS v2 state (digest)",
    )
    return base, encoder, vfile, vhash


def render(home):
    from studio_anima import torch, comfy, np, Image
    import comfy.lora, comfy.lora_convert, comfy.utils, comfy.model_management as mm
    import safetensors

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    device = mm.get_torch_device()
    require(device.type == "cuda", "Invalid MOSS v2 state (device)")

    def free():
        return torch.cuda.mem_get_info()[0] // 2**20

    def clear():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    raw = home / "raw"
    raw.mkdir(exist_ok=True)
    records = json.loads((home / "jobs.json").read_bytes())

    def todo(job):
        require(re.fullmatch(r"[0-9]{4}", job["name"]) and job["w"] == job["h"] == 1024, "Invalid tile")
        inp = home / "cases" / (job["name"] + ".png")
        require(digest(inp) == job["sha256"], "Invalid MOSS v2 state (digest)")
        proof = raw / (job["name"] + ".json")
        if not proof.exists():
            return True
        d = json.loads(proof.read_bytes())
        return not (
            d["input"] == job["sha256"]
            and d["output"] == digest(proof.with_suffix(".png"))
            and d["adapter"] == adaphash
            and d["seed"] == seed
            and d["script"] == digest(Path(__file__))
        )

    jobs = [j for j in records if todo(j)]
    if not jobs:
        log("All cases verified")
        return
    log("Start", len(jobs), "free MiB", free(), torch.cuda.get_device_name(0))
    require(free() > 11950, "For MOSS v2 free at least 11950 MiB of VRAM")
    start = time.perf_counter()
    base, encoder, vfile, vhash = verify()
    with safetensors.safe_open(str(lorafile), framework="pt", device="cpu") as src:
        meta = src.metadata() or {}
        log(
            "adapter",
            len(src.keys()),
            "reference",
            {
                k: v
                for k, v in meta.items()
                if k in ["ref_timestep", "ref_isolate", "ref_scale", "base_model"]
            },
        )
        require(
            meta.get("ref_isolate") in ["True", "1"]
            and float(meta["ref_timestep"]) == 0
            and len(src.keys()) == 756,
            "Invalid MOSS v2 state (meta)",
        )
    cache = home.parent / "vectors.safetensors"
    if cache.exists() and cache.with_suffix(".json").exists():
        check = json.loads(cache.with_suffix(".json").read_bytes())
        require(
            digest(cache) == check["sha"]
            and check["phrases"] == list(words)
            and check["encoder"] == mr.ENCODER,
            "Invalid MOSS v2 state (digest)",
        )
        pos, neg = mp.unpack(cache.read_bytes(), torch)
    else:
        log("Encoding fixed caption")
        head = mr._load_encoder(comfy, encoder, device)
        vectors = tuple(head.encode_from_tokens_scheduled(head.tokenize(word)) for word in words)
        data = mp.pack(vectors, torch)
        pos, neg = mp.unpack(data, torch)
        cache.write_bytes(data)
        write(cache.with_suffix(".json"), dict(sha=digest(cache), phrases=words, encoder=mr.ENCODER))
        del head, vectors, data
        clear()
    log("Conditioning", list(pos[0][0].shape), list(neg[0][0].shape), "free MiB", free())
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vfile), safe_load=True))
    vae.throw_exception_if_invalid()
    refs = {}
    for job in jobs:
        key = job["name"]
        with Image.open(home / "cases" / (key + ".png")) as im:
            require(im.size == (job["w"], job["h"]) and im.mode == "L", "Invalid MOSS v2 state (im)")
            a = torch.from_numpy(np.array(im.convert("RGB"), dtype="float32") / 255.0)[None]
        refs[key] = vae.encode(a).cpu()
        del a
    clear()
    log("References encoded", len(refs), "free MiB", free())
    if free() < 11500:
        raise RuntimeError("Insufficient memory remaining for native model")
    core = mr._load(base, device)
    weights = comfy.utils.load_torch_file(str(lorafile), safe_load=True)
    mapping = comfy.lora.model_lora_keys_unet(core.model, {})
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(weights), mapping)
    model = core.clone()
    applied = model.add_patches(patches, 1.0)
    merged = mr._fold(model, applied)
    require(len(applied) == 252 and merged == 168, "Invalid MOSS v2 state (len)")
    del core, weights, patches, mapping
    counts = [0, 0]

    def skip(block, extra):
        cond = block["transformer_options"].get("cond_or_uncond", [])
        if cond and all(x == 1 for x in cond):
            counts[1] += 1
            return {"img": block["img"]}
        result = extra["original_block"](block)
        counts[0] += 1
        if 1 in cond:
            for tag, x, z in zip(cond, block["img"].chunk(len(cond)), result["img"].chunk(len(cond))):
                if tag == 1:
                    z.copy_(x)
            counts[1] += 1
        return result

    model.set_model_patch_replace(skip, "dit", "single_block", 22)
    log("Ready", len(applied), "patches", merged, "weights, free MiB", free())
    settings = dict(
        adapter=adaphash,
        base=mr.BASE,
        encoder=mr.ENCODER,
        vae=vhash,
        seed=seed,
        steps=steps,
        cfg=3.0,
        scheduler="normal",
        sampler="er_sde",
        skip_block=22,
        strength=1.0,
        denoise=1.0,
        conditioning=words,
        native=True,
        backend="local ComfyUI without Spectrum acceleration",
        layers=len(applied),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        script=digest(Path(__file__)),
    )
    write(home / "params.json", settings)
    for i, job in enumerate(jobs, 1):
        key = job["name"]
        now = time.perf_counter()
        counts[:] = [0, 0]
        ref = refs.pop(key)
        latent = torch.zeros_like(ref)
        torch.manual_seed(seed)
        noise = comfy.sample.prepare_noise(latent, seed)

        def add(branch, ref=ref):
            return [
                [a, dict(info, reference_latents=[ref], reference_latents_method="ref_kv")]
                for a, info in branch
            ]

        torch.cuda.reset_peak_memory_stats()
        log("Sampling", i, "of", len(jobs), key, "free MiB", free())
        with (
            mn.stream_references(torch, 4) as stat,
            mr.shared_reference(model.model.diffusion_model, torch, enabled=True) as calls,
        ):
            out = comfy.sample.sample(
                model,
                noise,
                steps,
                3.0,
                "er_sde",
                "normal",
                add(pos),
                add(neg),
                latent,
                denoise=1.0,
                seed=seed,
                disable_pbar=True,
                callback=lambda step, *x: log(
                    key, step + 1, "steps", round(time.perf_counter() - now, 2), "s"
                )
                if step in [0, 9, 24, 39, 49]
                else None,
            ).cpu()
        require(
            min(counts) >= 48 and stat["shape"][3] == job["w"] * job["h"] // 256 and calls["calls"] > 0,
            "Invalid MOSS v2 state (min)",
        )
        decoded = vae.decode(out)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        rgb = np.uint8(np.clip(decoded[0].cpu().numpy() * 255 + 0.5, 0, 255))
        require(rgb.shape == (job["h"], job["w"], 3) and np.std(rgb) > 5, "Invalid MOSS v2 state (rgb)")
        path = raw / (key + ".png")
        Image.fromarray(rgb).save(path)
        peak = torch.cuda.max_memory_allocated() // 2**20
        write(
            path.with_suffix(".json"),
            dict(
                settings,
                input=job["sha256"],
                output=digest(path),
                time_seconds=round(time.perf_counter() - now, 3),
                peak_torch_mib=peak,
                stats=stat,
                reference_calls=calls["calls"],
                hits=calls["hits"],
                branches=counts,
            ),
        )
        log(
            "Saved",
            key,
            "seconds",
            round(time.perf_counter() - now, 1),
            "peak torch MiB",
            peak,
            "free",
            free(),
        )
        del out, decoded, ref, latent, noise
        gc.collect()
        mm.soft_empty_cache()
    log("Finished in", round(time.perf_counter() - start, 1), "s")


if __name__ == "__main__":
    require(len(sys.argv) == 2 and re.fullmatch("[a-f0-9]{64}", sys.argv[1]), "Invalid restore job")
    home = (root / "Logs/restore-v1" / sys.argv[1]).resolve()
    require(home.parent == (root / "Logs/restore-v1").resolve() and home.is_dir(), "Missing job")
    sys.argv = sys.argv[:1]
    with local_gpu_job(root):
        from studio_anima import torch

        with torch.inference_mode():
            render(home)
