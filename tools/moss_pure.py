"""An explicitly requested, unhinted MangaColorist pass on the original monochrome scan."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip import moss_native as native
from mip.cloth_book import child, ensure
from mip.runtime import digest, fingerprint, local, local_gpu_job

# Revision 5510387 used the exact same sampler and original 16px pad. The next
# revision added a larger permitted input grid without changing the old branch.
LEGACY_NATIVE = '13d2413e2ded0a64812fd6d93d4cfd00696fa4134164fe1db71298de8fe61f26'


def recipe():
    from moss_book_reuse import environment
    env = environment()
    return dict(mode='moss-pure-1', seed=7, steps=30, cfg=3, sampler='er_sde',
                driver=env['native'], weights=env['weights'], loader=env['loader'],
                implementation=env['implementation'],
                text={k:env['text'][k] for k in ('key','sha256')})


def verify(info, spec, sha, size):
    header = info['receipt']
    memory = header['memory']
    w,h = native.full_geometry(*size)
    if info['version'] == native.VERSION:
        ensure((w,h)==native.geometry(*size),'Несовместимый размер старого скана.')
    old = info['version']==native.VERSION and info['code']==LEGACY_NATIVE
    ensure(info['version'] in (native.VERSION,native.FULL_VERSION) and
           info['size']==size and info['padded']==[w,h] and info['source']==sha and
           info['padding']=='edge-right-bottom' and info['weights']==spec['weights'] and
           info['model']==spec['implementation'] and (info['code']==spec['driver'] or old) and
           info['cache']['shape']==[1,42,2,w*h//256,3072], 'Другая сетка или сборка MOSS.')
    ensure(header['manifest']==spec['weights']['model'] and header['layers']==252 and
           all(header[k]==spec[k] for k in ('seed','steps','cfg','sampler')) and
           all(header['text'][k]==v for k,v in spec['text'].items()) and
           'second' not in header and 'adapter' not in header and
           memory['mode']=='moss-resident-1' and memory['loader']==spec['loader'] and
           memory['layers']==252 and not any(k.startswith(('author','extra')) for k in memory),
           'Ожидался MOSS с MangaColorist без авторских адаптеров.')


def inspect(folder, spec, scan, sha, size):
    from moss_author_set import entry, read
    from moss_book_reuse import padded
    mark = child(folder,'native.json')
    doc = read(mark)
    verify(doc,spec,sha,size)
    raw = entry(child(folder,'raw.png'))
    ensure(raw['sha256']==doc['sha256'] and digest(scan)==sha, 'Изменён вход или RAW Pure MOSS.')
    padded(folder,doc,scan)
    return dict(raw=raw,record=entry(mark),seconds=doc['elapsed'],peak=doc['receipt']['peak_torch_mib'])


def archive(root, wanted):
    """Only index the unhinted native library. Never accept a PNG by its filename."""
    from moss_author_set import read
    hits = {}
    locations = [root/'Logs/fusion27/library/donors',root/'Logs/fusion27/library/parts']
    for location in locations:
        if not location.is_dir():
            continue
        for path in sorted(location.glob('*/*/native/native.json')):
            try:
                path = local(root/'Logs',path)
                sha = read(path)['source']
                if sha in wanted:
                    hits.setdefault(sha,[]).append(path.parent)
            except (OSError,ValueError,TypeError,KeyError):
                continue
    return hits


def recover(dest,spec,scan,sha,size):
    """A power cut can leave a complete native run just before the final rename."""
    if dest.exists() or not dest.parent.is_dir():
        return
    valid = []
    for folder in dest.parent.glob('.partial-'+dest.name+'-*'):
        if not (folder/'native.json').is_file():
            continue
        folder = child(dest.parent,folder.name)
        try:
            data = inspect(folder,spec,scan,sha,size)
        except (ValueError,OSError,TypeError,KeyError):
            continue
        valid.append((data['raw']['sha256'],folder))
    if valid:
        ensure(len({sha for sha,_ in valid})==1,'Найдены разные полные версии Pure MOSS. Исходные данные сохранены.')
        valid[0][1].rename(dest)


def paint(flow, ready, cached_only, emit):
    """Under the volume lock. Published Original is never used as conditioning."""
    from moss_author_set import checked
    from moss_book_flow import Pause
    spec = recipe()
    name = 'pure-'+fingerprint(spec)[:18]
    run = child(flow.job,name)
    hits = archive(ROOT,{r['scan']['sha256'] for r in ready.values()})
    missing = []
    for i,rec in ready.items():
        if flow.poll():
            raise Pause()
        scan = checked(rec['scan'],flow.job)
        sha = rec['scan']['sha256']
        size = flow.rows[i]['scan']['size']
        dest = child(run,str(i))
        recover(dest,spec,scan,sha,size)
        if dest.exists():
            result = inspect(dest,spec,scan,sha,size)
        else:
            result = None
            for folder in hits.get(sha,[]):
                try:
                    result = inspect(folder,spec,scan,sha,size)
                    break
                except (ValueError,OSError,TypeError,KeyError) as err:
                    print('Пропускаю неподходящий архив Pure MOSS.',str(err)[:160],flush=True)
            if result is None:
                missing.append((i,scan,sha,size,dest))
                continue
        print('Pure MOSS · проверен кэш',flow.rows[i]['scan']['name'],flush=True)
        emit(i,result,spec)
    ensure(not (missing and cached_only),'Для части страниц нет Pure MOSS. Генератор не запускался.')
    for i,scan,sha,size,dest in missing:
        if flow.poll():
            raise Pause()
        run.mkdir(exist_ok=True)
        staged = child(run,'.partial-'+str(i)+'-'+uuid4().hex)
        paused = False
        print('Pure MOSS · скан без Fan ·',flow.rows[i]['scan']['name'],flush=True)
        flow.tracking = name,[i]
        try:
            flow.run('pure',scan.relative_to(ROOT/'Logs'),staged.relative_to(ROOT/'Logs'),studio=True)
        except Pause:
            if not (staged/'native.json').is_file():
                raise
            paused = True
        finally:
            flow.tracking = ()
        inspect(staged,spec,scan,sha,size)
        ensure(not dest.exists(),'Файл Pure MOSS уже существует.')
        staged.rename(dest)
        emit(i,inspect(dest,spec,scan,sha,size),spec)
        if paused:
            raise Pause()


if __name__ == '__main__':
    # Isolated process. In particular do not import the Fan loader, cue or regulator.
    source, output = (local(ROOT/'Logs', Path(x)) for x in sys.argv[1:])
    with local_gpu_job(ROOT):
        output.mkdir(exist_ok=False)
        native.render(ROOT,source,output,hot=6,full=True)
