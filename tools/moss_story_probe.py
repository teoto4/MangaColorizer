"""Isolated native MOSS experiments. One page per process, no production switch."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moss_scene_probe as scene
from mip.runtime import digest, fingerprint, local, local_gpu_job

ROOT = scene.ROOT


def instruction(page, arm):
    """C and D have identical text. A and H isolate the effect of guidance alone."""
    if arm not in ('A', 'B', 'C', 'D', 'H'):
        raise ValueError('Unknown experiment arm')
    fields = ['comic']
    for key in (() if arm in ('A', 'H') else ('palette',) if arm == 'B' else ('palette', 'story')):
        value = page[key]
        if not isinstance(value, str) or not value.strip() or any(x in value for x in ('<|', '|>', '\0')):
            raise ValueError('Invalid prompt component')
        fields.append(value.strip())
    message = '. '.join(fields[:2]) + ((' ' + fields[2]) if len(fields) == 3 else '')
    if len(message) > 1024:
        raise ValueError('Split the description explicitly. Truncation would invalidate the comparison.')
    return message, 5 if arm in ('D', 'H') else 3


@contextmanager
def sampler_trace(module, guidance):
    """Intercept exactly the known MOSS call, only in this short-lived CLI process."""
    if guidance not in (3, 5):
        raise ValueError('Unsupported guidance')
    original = module.sample
    calls = []

    def tracked(model, noise, steps, cfg, sampler, schedule, positive, negative, latent, **kwargs):
        if (calls or (steps, cfg, sampler, schedule) != (30, 3, 'er_sde', 'simple')
                or kwargs.get('denoise') != 1 or kwargs.get('seed') != 7):
            raise ValueError('Unexpected MOSS sampler contract')
        calls.append(dict(worker_cfg=cfg, effective_cfg=guidance, seed=7, steps=steps,
                          sampler=sampler, schedule=schedule, positive=list(positive[0][0].shape),
                          negative=list(negative[0][0].shape)))
        return original(model, noise, steps, guidance, sampler, schedule,
                        positive, negative, latent, **kwargs)

    with patch.object(module, 'sample', tracked):
        yield calls
        if len(calls) != 1:
            raise ValueError('Missing sampler receipt')


def read(file):
    return json.loads(file.read_bytes())


def run(scan, prompt, cfg, job=None, name=None, scale=0.):
    if (job is None) != (name is None) or (not 0 < scale <= 1 if name else scale != 0):
        raise ValueError('A study needs its own adapter, run and strength')
    if cfg == 3 and not name:
        return scene.experiment(scan, None, prompt, 0.)
    from studio_anima import torch, comfy
    import comfy.sample
    import moss_worker
    import moss_author_render as author
    from mip import moss_native, moss_prompts, moss_author, moss_resident
    torch.set_num_threads(4)
    proof, tables = author.adapter(job, name, 0) if name else (None, None)
    if name:
        split = read(job/'set.json')['split']
        fit = {row['sha256'] for key in ('train', 'validation') for row in split[key]}
        holdout = {row['sha256'] for row in split['test']}
        if fit & holdout or digest(scan) not in holdout:
            raise ValueError('Expected an independent held-out scan')
    modules = (scene, moss_worker, author, moss_native, moss_prompts, moss_resident, moss_author, comfy.sample)
    recipe = dict(version='story/1', source=digest(scan), prompt=prompt, cfg=cfg,
                  text_environment=moss_prompts.key_for(ROOT, torch), scale=scale,
                  adapter=proof, script=digest(Path(__file__)),
                  implementation={m.__name__: digest(Path(m.__file__)) for m in modules})
    tag = fingerprint(recipe)
    base = local(ROOT/'Logs', Path('scene-moss'))
    base.mkdir(exist_ok=True, parents=True)
    dest = local(base, Path(tag))
    if dest.exists():
        doc = read(dest/'trial.json')
        if (doc['recipe'] != recipe or digest(dest/'raw.png') != doc['sha256']
                or digest(dest/'native.json') != doc['native'] or doc['sampler']['effective_cfg'] != cfg):
            raise ValueError('Study result changed')
        return dest
    tmp = base/('.partial-' + uuid.uuid4().hex)
    tmp.mkdir()
    with (torch.inference_mode(), scene.description(tag, prompt),
          author.loader(tables, scale, False), sampler_trace(comfy.sample, cfg) as calls):
        moss_native.render(ROOT, scan, tmp, hot=4, full=True)
    native = read(tmp/'native.json')
    rec = native['receipt']
    if (native['source'] != recipe['source'] or digest(scan) != recipe['source']
            or native['sha256'] != digest(tmp/'raw.png')
            or rec['memory'].get('author_layers', 0) != (len(tables) if tables else 0)
            or rec['memory'].get('author_scale', 0) != scale or rec['cfg'] != calls[0]['worker_cfg']
            or (prompt != 'comic' and rec['text']['key'] != tag)):
        raise ValueError('Unexpected study inputs')
    # Preserve the worker's unchanged default in native.json. trial.json records the actual sampler call.
    report = dict(recipe=recipe, native=digest(tmp/'native.json'), sha256=native['sha256'],
                  elapsed=native['elapsed'], peak=rec['peak_torch_mib'], sampler=calls[0])
    with (tmp/'trial.json').open('x', encoding='utf8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path, help='Local JSON under Logs, keyed by scan stem')
    parser.add_argument('page', help='PNG stem, same folder as protocol')
    parser.add_argument('arm', choices=['A', 'B', 'C', 'D', 'H'])
    parser.add_argument('--study', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--scale', type=float, default=0.)
    args = parser.parse_args()
    protocol = local(ROOT/'Logs', args.protocol)
    scan = local(protocol.parent, Path(args.page + '.png'))
    prompt, cfg = instruction(read(protocol)[args.page], args.arm)
    job = local(ROOT/'Logs', args.study) if args.study else None
    with local_gpu_job(ROOT):
        out = run(scene.source(scan), prompt, cfg, job, args.run, args.scale)
    print('SCENE_PROBE', out.name, flush=True)


if __name__ == '__main__':
    main()
