"""One native pass per held-out page of a locked print study. Run in Studio Python."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local, local_gpu_job
from moss_author_render import read, save, checked, require, adapter, loader, torch, Image, moss_native
import moss_cloth_maps as maps


def ref(path):
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=digest(path))


def pin(path, data):
    if path.exists():
        require(read(path) == data, 'Locked run changed')
    else:
        save(path, data)


def freeze(study, out):
    lock = read(study/'locked-pilot.json')
    data = read(checked(lock['verified'], study))
    require(data['schema'] == 'moss-print-pairs-1' and lock['correction'] == 'balanced',
            'Expected the locked print pilot')
    for key in ('method', 'feature'):
        checked(lock[key], ROOT/'tools')
    manifest = read(checked(data['spec'], study))
    rows = data['split']['test']
    block = {f['sha256'] for key in ('train', 'validation') for f in data['split'][key]}
    require(rows and rows == manifest['split']['test'] and not manifest['overlap']['matches'] and
            len({f['sha256'] for f in rows}) == len(rows) and
            not block.intersection(f['sha256'] for f in rows), 'Test split overlap')
    policy = read(study/'prints-train/0.json')['spec']
    require(policy['engine'] == digest(Path(maps.__file__)) and
            policy['worker'] == lock['feature']['sha256'] and
            policy['data'] == lock['verified']['sha256'], 'Feature pipeline mismatch')
    profile = checked(policy['profile'], ROOT/'models').parent
    head = model = None
    samples = []
    for index, row in enumerate(rows):
        if (out/'STOP').exists():
            return
        src = checked(row, study/'pages')
        here = out/str(index)
        here.mkdir(exist_ok=True)
        gray = here/'scan.png'
        with Image.open(src) as orig:
            scan = orig.convert('RGB').convert('L')
        moss_native.full_geometry(*scan.size)
        if not gray.exists():
            with gray.open('xb') as f:
                scan.save(f, format='PNG')
        with Image.open(gray) as saved:
            require(saved.size == scan.size and saved.mode == 'L' and
                    saved.tobytes() == scan.tobytes(), 'Mismatched scan')
        field = here/'fields.npz'
        proof = here/'fields.json'
        if not proof.exists():
            if model is None:
                head, model = maps.load_head(profile), maps.dino_model()
            values = maps.field(model, scan, head)
            require(all(maps.np.isfinite(arr).all() for arr in values.values()), 'Invalid features')
            with field.open('xb') as f:
                maps.np.savez(f, **values)
        sample = dict(index=index, source=row, size=list(scan.size), scan=ref(gray), field=ref(field))
        pin(proof, dict(spec=policy, sample=sample))
        samples.append(sample)
        print('Gray + fields', index, scan.size, flush=True)
    pin(out/'plan.json', dict(study=ref(study/'locked-pilot.json'), script=ref(Path(__file__)),
                              loader=ref(ROOT/'tools/moss_author_render.py'), driver=ref(Path(moss_native.__file__)),
                              policy=policy, samples=samples))


def run(study, out):
    plan = read(out/'plan.json')
    require(plan['study'] == ref(study/'locked-pilot.json') and
            plan['script'] == ref(Path(__file__) ) and plan['loader'] == ref(ROOT/'tools/moss_author_render.py')
            and plan['driver'] == ref(Path(moss_native.__file__)), 'Generation recipe changed')
    lock = read(study/'locked-pilot.json')
    proof, tables = adapter(study, Path(lock['run']), lock['weights']['step'])
    require(proof == lock['weights'] and tables, 'Adapter differs from the locked pilot')
    with loader(tables, lock['strength'], False):
        for row in plan['samples']:
            if (out/'STOP').exists():
                print('Stopped between pages')
                return
            scan = checked(row['scan'], out)
            pos = row['index']
            folder = out/str(pos)/'render'
            native = folder/'native.json'
            if not native.exists():
                folder.mkdir(exist_ok=False)
                print('Start', pos, time.strftime('%H:%M:%S'), flush=True)
                moss_native.render(ROOT, scan, folder, hot=4, full=True)
            data = read(native)
            info = data['receipt']
            require(data['sha256'] == digest(folder/'raw.png') and data['source'] == row['scan']['sha256']
                    and data['size'] == row['size'] and info['memory']['author_layers'] == len(tables)
                    and info['memory']['author_scale'] == lock['strength'], 'Bad receipt')
            pin(folder/'accepted.json', dict(plan=ref(out/'plan.json'), raw=ref(folder/'raw.png'),
                proof=ref(native), adapter=proof, index=pos))
            print('Accepted', pos, time.strftime('%H:%M:%S'), data['elapsed'], info['peak_torch_mib'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('mode', choices=['freeze', 'run'])
    args = cli.parse_args()
    torch.set_num_threads(4)
    destination = local(ROOT/'Logs', args.output)
    destination.mkdir(exist_ok=True, parents=True)
    with local_gpu_job(ROOT), torch.inference_mode():
        (freeze if args.mode == 'freeze' else run)(local(ROOT/'Logs', args.study), destination)
