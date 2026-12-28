"""One-off native SDXL controls for a paired study. No dependency on ComfyUI server or remote code."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local, local_gpu_job
from mip.cloth_book import ensure
from moss_side_trial import checked_model, read, save, source

WEIGHTS = {
    'pony': '67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2acc98f090a29b0b3',
    'hard': '00dadad3b1746485b07379550f9ea904653d7dc0cf41ea0f70ddf38abddcf23d',
    'color': '30f12c7cb2103c4f07baa862b1f9b1d1e5bd082895d2b4640c26a1c1edfef9e0',
    'recolor': 'caca3ae9420cd0fb34f3eb38a5aad8f5e2d7610c6711b0953d4fd37de706dbb2',
    'anime0': '5749ca40e07b8652cb35f4bf04a160c3cd111c52dce72770014ce8136672a78b',
    'anime1': '69c2b7c4c515ec13923f2de865017d3175895f3e970c084aa95d47c6c1403150',
    'anime2': '755bf29414691031321439e15575c3096ddaafd59222cd4ac3be6c2fa841cf65',
    'anime3': 'e9dfb0b20a966b41d441af27f17d2e4b8848ff308c9171250a300043248ad916',
}
TRIGGERS = {'hard': 'fcomichardcore', 'color': 'fcomic_1to1000_pony'}
SEED = 7


def settings(family, variant, steps, denoise, control):
    ensure(family in ('pony', 'anime') and (variant == family or
           (family == 'pony' and variant in TRIGGERS)), 'Wrong XL family')
    ensure(1 <= steps <= 50 and 0 < denoise <= 1 and 0 < control <= 2, 'Invalid parameters')
    names = (['pony'] if family == 'pony' else ['anime'+str(i) for i in range(4)]) + ['recolor']
    prompt = ('manga colorization, fully colored Japanese comic page, (comic:1.25), '
              'multiple panels, adult characters, vivid natural colors, consistent skin tones, '
              'detailed anime shading, fine ink lines, white speech bubbles, screentones, highlights')
    if family == 'pony':
        prompt = 'score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up, source_anime, '+prompt
    if variant in TRIGGERS:
        names.append(variant)
        prompt = TRIGGERS[variant]+', '+prompt
    return dict(model=family, variant=variant, files={k:WEIGHTS[k] for k in names},
                strength=.75 if variant in TRIGGERS else 0., steps=steps, denoise=denoise,
                seed=SEED, sampler='euler', scheduler='normal', control=control,
                clip_skip=-2, cfg=6., positive=prompt,
                negative='photorealistic, photo, 3d, monochrome, greyscale, extra limbs, bad anatomy, '
                         'extra faces, child, teenager, blurry, low quality, oversaturated',
                code=digest(Path(__file__)), init='author hint', condition='native gray')


def pad_size(w, h):
    ensure(min(w, h) >= 320 and max(w, h) <= 2352, 'Unexpected image size')
    x, y = ((n+31)//32*32 for n in (w, h))
    ensure(x*y <= 1376*1920, 'Beyond tested XL budget')
    return x, y


def load(family, names):
    from studio_anima import comfy, torch
    import comfy.controlnet
    files = {k:str(checked_model(k, WEIGHTS[k])) for k in names}
    if family == 'pony':
        model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(files['pony'], disable_dynamic=True)
    else:
        model = comfy.sd.load_diffusion_model(files['anime0'], disable_dynamic=True)
        clip = comfy.sd.load_clip([files['anime1'], files['anime2']], disable_dynamic=True)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(files['anime3'], safe_load=True))
    vae.throw_exception_if_invalid()
    controller = comfy.controlnet.load_controlnet(files['recolor'], model=model,
                                                 model_options={'dtype':torch.float16})
    ensure(controller is not None, 'Missing XL ControlNet')
    return model, clip, vae, controller, files


def branch(model, clip, files, cfg):
    from studio_anima import comfy
    variant = cfg['variant']
    applied = {}
    if variant in TRIGGERS:
        lora = comfy.utils.load_torch_file(files[variant], safe_load=True)
        strength = cfg['strength']
        model, clip = comfy.sd.load_lora_for_models(model, clip, lora, strength, strength)
        applied = dict(model=len(model.patches), clip=len(clip.patcher.patches))
        ensure(all(applied.values()) and sum(applied.values())*3 == len(lora), 'Incomplete XL adapter')
    clip.clip_layer(cfg['clip_skip'])
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(cfg['positive']))
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(cfg['negative']))
    return model, positive, negative, applied


def native(paths, dest, cfg, model, vae, controller, positive, negative):
    from studio_anima import torch, Image, np, comfy
    with Image.open(paths['scan']) as scan, Image.open(paths['hint']) as hint:
        w, h = scan.size
        x, y = pad_size(w, h)
        ensure(scan.mode == 'L' and hint.mode == 'RGB' and hint.size == (w, h), 'Grid mismatch')

        def tensor(pic):
            data = np.pad(np.array(pic.convert('RGB')), ((0,y-h),(0,x-w),(0,0)), mode='edge')
            return torch.from_numpy(data.astype('f')/255.)[None]

        condition, start = tensor(scan), tensor(hint)
    latent = vae.encode(start)
    ensure(list(latent.shape) == [1,4,y//8,x//8], 'Source was rescaled')
    guide = controller.copy().set_cond_hint(condition.movedim(-1, 1), cfg['control'], (0., 1.), vae=vae)

    def bind(values):
        return [[v, dict(meta, control=guide, control_apply_to_uncond=False,
                         width=x, height=y, target_width=x, target_height=y)] for v, meta in values]

    noise = comfy.sample.prepare_noise(latent, cfg['seed'])
    with torch.inference_mode():
        sample = comfy.sample.sample(model, noise, cfg['steps'], cfg['cfg'], cfg['sampler'],
                                     cfg['scheduler'], bind(positive), bind(negative), latent,
                                     denoise=cfg['denoise'], seed=cfg['seed'])
        output = vae.decode(sample)
    ensure(tuple(output.shape) == (1,y,x,3) and torch.isfinite(output).all(), 'Bad VAE output')
    pixels = output[0,:h,:w].cpu().numpy()
    ensure(float(pixels.std()) > .03, 'Blank output')
    with (dest/'raw.png').open('xb') as f:
        Image.fromarray(np.uint8(np.rint(pixels.clip(0, 1)*255))).save(f, format='PNG')
    return dict(size=[w,h], padded=[x,y], sha256=digest(dest/'raw.png'))


def run(cli):
    rows = []
    for group in cli.page:
        guide, prior, dest = (local(ROOT/'Logs', p) for p in group)
        paths, old, _, _ = source(guide, prior)
        rows.append((paths, old, dest))
    tasks = {}
    for variant in cli.variants:
        cfg = settings(cli.family, variant, cli.steps, cli.denoise, cli.control)
        for paths, old, home in rows:
            dest = home/variant
            spec = dict(config=cfg, scan=old['scan'], hint=old['hint'], source=old['source'])
            if (dest/'trial.json').is_file():
                proof = read(dest/'trial.json')
                ensure(proof['recipe'] == spec and proof['sha256'] == digest(dest/'raw.png'),
                       'Different trial in directory')
                print('Reuse', dest)
            else:
                ensure(not dest.exists(), 'Preserve incomplete trial and choose another directory')
                tasks.setdefault(variant, []).append((paths, dest, spec))
    if not tasks:
        return
    from studio_anima import torch
    import comfy.model_management as mm
    ensure(0 <= cli.reserve_mib <= 10000, 'Invalid reserve')
    mm.EXTRA_RESERVED_VRAM = max(mm.EXTRA_RESERVED_VRAM, cli.reserve_mib * 2**20)
    mm.DISABLE_SMART_MEMORY = True
    torch.set_num_threads(4)
    with local_gpu_job(ROOT), torch.inference_mode():
        tick = time.perf_counter()
        names = {k for group in tasks.values() for _, _, s in group for k in s['config']['files']}
        base, clip, vae, controller, files = load(cli.family, sorted(names))
        print('Ready', cli.family, round(time.perf_counter()-tick, 2), flush=True)
        for variant, group in tasks.items():
            model, positive, negative, applied = branch(base, clip, files, group[0][2]['config'])
            for paths, dest, spec in group:
                if (dest.parent/'STOP').exists() or (dest.parent.parent/'STOP').exists():
                    return
                print('Begin', dest, applied, flush=True)
                dest.mkdir(parents=True, exist_ok=False)
                save(dest/'settings.json', spec)
                torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                receipt = native(paths, dest, spec['config'], model, vae, controller, positive, negative)
                receipt.update(elapsed=round(time.perf_counter()-tick, 3), reserve_mib=cli.reserve_mib,
                               peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                               recipe=spec, applied=applied)
                save(dest/'trial.json', receipt)
                print('Done', dest, receipt['elapsed'], receipt['peak_mib'], flush=True)
            del model, positive, negative


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('pony', 'anime'))
    parser.add_argument('--variants', nargs='+', required=True)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--denoise', type=float, default=.65)
    parser.add_argument('--control', type=float, default=1.)
    parser.add_argument('--reserve-mib', type=int, default=3000)
    parser.add_argument('--page', nargs=3, type=Path, action='append', required=True,
                        metavar=('GUIDE','PRIOR','DEST'))
    run(parser.parse_args())
