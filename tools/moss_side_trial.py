"""Paired native colour trials in a private Studio worker. Never alters the author profile."""
import argparse
from pathlib import Path
import json
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local, local_gpu_job
from mip.cloth_book import ensure

CACHE = ROOT/'models/colour-candidates/anatomy28'
# Only for illustrated scans. The normal application does not load these adapters.
ADAPTERS = {
    'seinen': '6661f88183757c7be9044578d3907335d6abe83a736995bd502b78db2c5b83cf',
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def checked_model(name, expected):
    path = local(ROOT/'models', CACHE/(name+'.safetensors'))
    ensure(digest(path) == expected, 'Unexpected weights for '+name)
    return path


def source(guide, directory):
    card = read(guide/'guide.json')
    old = read(directory/'accepted.json')
    native = read(directory/'native.json')
    plan = read(directory.parent/'setup.json')
    ensure(old['guide'] == digest(guide/'guide.json') and
           card['setup'] == digest(guide.parent/'setup.json') == plan['guide'] and
           digest(directory.parent/'setup.json') == old['setup'] and
           not old.get('constraint') and old['index'] == card['index'] and
           old['native'] == digest(directory/'native.json') and
           old['raw'] == digest(directory/'raw.png') == native['sha256'] and
           native['source'] == old['scan'], 'Wrong control or nontrivial sampler policy')
    result = {}
    for key in ('scan', 'hint', 'source'):
        path = local(ROOT/('input' if key == 'source' else 'Logs'), ROOT/card[key]['file'])
        ensure(digest(path) == card[key]['sha256'] == old[key], 'Source mismatch')
        result[key] = path
    return result, old, native, plan


def add_layer(model, path, scale):
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    from mip import moss_resident
    lora = comfy.utils.load_torch_file(str(path), safe_load=True)
    ensure(len(lora) == 504, 'Expected 252 pairs')
    keys = comfy.lora.model_lora_keys_unet(model.model, {})
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), keys)
    applied = model.add_patches(patches, scale)
    return moss_resident._fold(model, applied)


def stream_blocks(dit, count):
    """Keep immutable BF16 projections for selected blocks on the host during sampling.

    The private worker owns the model. Install after the patcher moves the model to CUDA,
    before the first reference pass. A block always executes on the original device.
    """
    import torch
    ensure(0 < count <= 26 and len(dit.layers) == 42, 'Invalid streaming budget')
    stats = dict(blocks=count, installs=0, calls=0, bytes=0)

    def install(module, inputs):
        if stats['installs']:
            return
        stats.update(installs=1)
        for layer in module.layers[:count]:
            host = []
            for proj in layer.proj.values():
                weight = proj.weight
                ensure(weight.is_cuda and weight.dtype == torch.bfloat16, 'Expected BF16 on GPU')
                tensor = torch.nn.Parameter(weight.detach().cpu(), requires_grad=False)
                stats['bytes'] += tensor.numel()*tensor.element_size()
                host.append((proj, tensor))
                proj.weight = tensor
                del weight

            def push(block, values, group=host):
                stats['calls'] += 1
                for proj, tensor in group:
                    proj.weight = torch.nn.Parameter(tensor.to(values[0].device), requires_grad=False)

            def pop(block, values, result, group=host):
                for proj, tensor in group:
                    proj.weight = tensor

            layer.register_forward_pre_hook(push)
            layer.register_forward_hook(pop, always_call=True)
        torch.cuda.empty_cache()
        print('Stream', stats, flush=True)

    original = dit.preprocess_refs

    def prepare(*args, **kwargs):
        install(dit, ())
        return original(*args, **kwargs)

    dit.preprocess_refs = prepare
    dit.register_forward_pre_hook(install)
    return stats


def run(guide, prior, dest, kind, scale, host_blocks=0):
    from moss_author_render import loader, compare_native, torch, moss_resident
    from moss_guided_render import cue, prompt_source, verify
    ensure(kind in ADAPTERS and 0 < scale <= 1 and 0 <= host_blocks <= 26, 'Invalid trial')
    author = ROOT/'models/moss-author/author02-ready'
    spec, tables = verify(author)
    weight = checked_model(kind, ADAPTERS[kind])
    paths, old, native, plan = source(guide, prior)
    ensure(spec['proof'] == plan['proof'] and plan['strength'] == 1, 'Author changed')
    recipe = dict(extra=kind, strength=scale, sha256=ADAPTERS[kind],
                  script=digest(Path(__file__)), prior=digest(prior/'accepted.json'),
                  author=plan['proof'], guide=old['guide'], reference=old['hint'], host_blocks=host_blocks)
    if (dest/'trial.json').is_file():
        record = read(dest/'trial.json')
        ensure(record['recipe'] == recipe and digest(dest/'raw.png') == record['raw']
               and digest(dest/'native.json') == record['native'], 'Different or damaged trial')
        print('Reuse', dest)
        return
    dest.mkdir(exist_ok=False, parents=True)
    save(dest/'settings.json', recipe)
    torch.set_num_threads(4)
    start = time.perf_counter()
    with local_gpu_job(ROOT), torch.inference_mode(), prompt_source(author, spec.get('portable')), \
            loader(tables, 1., False), cue(paths['scan'], paths['hint']) as info:
        base_load = moss_resident.load

        def extend(*args, **kwargs):
            model, note = base_load(*args, **kwargs)
            count = add_layer(model, weight, scale)
            if host_blocks:
                note.update(stream=stream_blocks(model.model.diffusion_model, host_blocks))
            print('Extra', kind, scale, count, flush=True)
            return model, dict(note, extra=kind, extra_strength=scale, extra_targets=count)

        with patch.object(moss_resident, 'load', extend):
            data = compare_native(None, dest, paths['scan'], native)
    if host_blocks:
        stream = data['receipt']['memory']['stream']
        ensure(stream['installs'] == 1 and stream['calls'] >= host_blocks * 30, 'Streaming not active')
    ensure(info == [old['cue']] and data['receipt']['memory']['extra_targets'] == 168 and
           digest(dest/'raw.png') == data['sha256'], 'Missing adapter or different guide')
    save(dest/'trial.json', dict(recipe=recipe, elapsed=round(time.perf_counter()-start, 3),
                                 raw=data['sha256'], native=digest(dest/'native.json')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('guide', type=Path)
    cli.add_argument('prior', type=Path)
    cli.add_argument('dest', type=Path)
    cli.add_argument('kind', choices=ADAPTERS)
    cli.add_argument('--strength', type=float, required=True)
    cli.add_argument('--host-blocks', type=int, default=0)
    opts = cli.parse_args()
    run(*(local(ROOT/'Logs', p) for p in (opts.guide, opts.prior, opts.dest)),
        opts.kind, opts.strength, opts.host_blocks)
