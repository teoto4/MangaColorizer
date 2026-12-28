"""One private native-grid Qwen Image 2.1 edit for comparison. No external API or output resampling."""
from pathlib import Path
import argparse
import gc
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local, local_gpu_job
from mip.cloth_book import ensure
from moss_side_trial import checked_model, read, save, source
from moss_xl_trial import pad_size

WEIGHTS = {
    'qwen0': 'cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d',
    'qwen1': '8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f',
    'qwen2': 'bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9',
}
PROMPT = ('Colorize this exact black-and-white Japanese manga page of illustrated adult characters. '
          'Preserve every original panel, pose, face, limb, object and ink outline. Keep the existing '
          'pixelation, text, speech balloons, black ink, white margins, sound effects and highlights '
          'intact. Add rich natural anime colors to the existing drawing with soft cel shading and '
          'consistent tones for skin, hair and objects between panels. Keep the original resolution, '
          'framing, screentones and two-dimensional hand-drawn style. Apply color only.')


def generate(path, files, cfg, dest, reserve):
    from studio_anima import torch, Image, np, comfy
    import comfy.model_management as mm
    mm.DISABLE_SMART_MEMORY = True
    mm.EXTRA_RESERVED_VRAM = max(mm.EXTRA_RESERVED_VRAM, reserve * 2**20)

    def unload():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def get_vae():
        net = comfy.sd.VAE(sd=comfy.utils.load_torch_file(files['qwen2'], safe_load=True))
        net.throw_exception_if_invalid()
        return net

    with Image.open(path) as im:
        w, h = im.size
        x, y = pad_size(w, h)
        a = np.pad(np.array(im.convert('RGB')), ((0,y-h),(0,x-w),(0,0)), mode='edge')
        pixels = torch.from_numpy(a.astype('f')/255.)[None]
    torch.set_num_threads(4)
    start = time.perf_counter()
    # Follow the TextEncodeQwenImage21 edit path. CFG 1 omits the unused negative encode.
    vae = get_vae()
    ref = vae.encode(pixels).cpu()
    ensure(list(ref.shape) == [1,64,y//16,x//16], 'Resized reference')
    del vae
    unload()
    print('VAE', ref.shape, round(time.perf_counter()-start, 2), flush=True)
    clip = comfy.sd.load_clip([files['qwen1']], clip_type=comfy.sd.CLIPType.QWEN_IMAGE, disable_dynamic=True)
    tokens = clip.tokenize(cfg['prompt'], images=[pixels], keep_vision=False, prevent_empty_text=True)
    text = clip.encode_from_tokens_scheduled(tokens)
    positive = [[vec.cpu(), dict(settings, reference_latents=[ref])] for vec, settings in text]
    del clip, tokens, text, pixels
    unload()
    print('Conditioned', round(time.perf_counter()-start, 2), flush=True)
    model = comfy.sd.load_diffusion_model(files['qwen0'], disable_dynamic=True)
    model.model_options['transformer_options']['qwen_image21_cache'] = {'device':'cpu','dtype':'default'}
    latent = torch.zeros_like(ref)
    noise = comfy.sample.prepare_noise(latent, cfg['seed'])
    tick = time.perf_counter()
    pred = comfy.sample.sample(model, noise, cfg['steps'], 1., 'euler', 'simple', positive,
                               positive, latent, denoise=1., seed=cfg['seed']).cpu()
    seconds = time.perf_counter()-tick
    del model, latent, noise, ref, positive
    unload()
    output = get_vae().decode(pred)
    ensure(list(output.shape[:3]) == [1,y,x] and output.shape[-1] in (3,4) and
           torch.isfinite(output).all(), 'Unexpected image')
    color = output[0,:h,:w,:3].cpu().numpy()
    ensure(float(color.std()) > .03, 'Blank decoding')
    with (dest/'raw.png').open('xb') as f:
        Image.fromarray(np.uint8(np.rint(color.clip(0,1)*255))).save(f, format='PNG')
    return dict(size=[w,h], padded=[x,y], sha256=digest(dest/'raw.png'), reserve=reserve,
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                sample_s=round(seconds, 3), elapsed=round(time.perf_counter()-start, 3))


def run(guide, prior, dest, reserve):
    ensure(0 <= reserve <= 10000, 'Invalid reserve')
    paths, old, _, _ = source(guide, prior)
    cfg = dict(model='Qwen-Image-2.1', scan=old['scan'], source=old['source'], files=WEIGHTS,
               seed=7, steps=25, sampler='euler', scheduler='simple', cfg=1.,
               prompt=PROMPT, script=digest(Path(__file__)))
    if (dest/'trial.json').is_file():
        last = read(dest/'trial.json')
        ensure(last['recipe'] == cfg and last['sha256'] == digest(dest/'raw.png'), 'Stale receipt')
        print('Reuse', dest)
        return
    files = {k:str(checked_model(k, v)) for k, v in WEIGHTS.items()}
    from studio_anima import torch
    with local_gpu_job(ROOT), torch.inference_mode():
        dest.mkdir(exist_ok=False, parents=True)
        save(dest/'settings.json', cfg)
        rec = generate(paths['scan'], files, cfg, dest, reserve)
        print(rec, flush=True)
        save(dest/'trial.json', dict(rec, recipe=cfg))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('guide', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--reserve-mib', type=int, default=3000)
    args = parser.parse_args()
    run(*(local(ROOT/'Logs', p) for p in (args.guide, args.prior, args.dest)), args.reserve_mib)
