"""Read-only, source-addressed lookup of local FLUX and MOSS donors."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import paint
import registration
from mip import moss_color, moss_native
from mip.runtime import digest, local


INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
           OverflowError, Image.DecompressionBombError)


def require(ok):
    if not ok:
        raise ValueError('Unverified archive entry')


def work_size(size):
    """Keep 1:1 if possible. Otherwise maximize a proportional input under the padded budget."""
    w,h=size
    try:
        moss_native.geometry(w,h)
        return size
    except ValueError:
        pass
    for side in range(min(max(w,h),2048),319,-1):
        trial=tuple(round(n*side/max(w,h)) for n in size)
        try:
            moss_native.geometry(*trial)
            return trial
        except ValueError:
            continue
    raise ValueError('Unsupported page shape')


class Archive:
    """Take a metadata snapshot. Verify the actual assets on each find()."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.logs = local(self.root, Path('Logs'))
        self.jobs = defaultdict(list)
        self.native = defaultdict(list)
        self.blocked = {}
        for folder, dirs, names in os.walk(self.logs):
            folder = Path(folder)
            dirs[:] = sorted(d for d in dirs if not (folder/d).is_junction())
            for name in ('selection.json', 'native.json', 'run.json', 'draft.json'):
                if name not in names:
                    continue
                try:
                    data = self._read(folder/name)
                    if name == 'native.json':
                        self.native[data['source']].append(folder)
                    elif name == 'selection.json':
                        for row in data:
                            try:
                                self.jobs[row['source']['sha256']].append((0, folder, row))
                            except INVALID:
                                continue
                    else:
                        key = data['source_hash']
                        proof = data.get('color_pass', {})
                        rank = 1 if 'moss' in proof and 'raw_sha256' in proof else 2 if proof else 3
                        self.jobs[key].append((rank, folder, data))
                        break
                except INVALID:
                    continue

    def _source(self, source):
        path = Path(source)
        if not path.is_absolute() and path.parts and path.parts[0].lower() == 'input':
            path = self.root/path
        return local(self.root/'input', path)

    def _path(self, path):
        require(local(self.logs, path) == path)
        return path

    def _read(self, path):
        require(self._path(path).stat().st_size <= 24 * 1024**2)
        return json.loads(path.read_bytes())

    def _entry(self, path, sha, mode='RGB', size=None):
        require(digest(self._path(path)) == sha)
        with Image.open(path) as image:
            require(image.format == 'PNG' and image.mode == mode and image.n_frames == 1)
            require(size is None or image.size == size)
        return dict(file=path.relative_to(self.root).as_posix(), sha256=sha)

    def _scan(self, path, sha, gray):
        scan = self._entry(path, sha, 'L', gray.shape[::-1])
        with Image.open(path) as image:
            require(np.array_equal(gray, np.asarray(image)))
        return scan

    def _moss(self, work, job, gray):
        proof = job['color_pass']['moss']
        report = work/'report.json'
        require(digest(self._path(report)) == proof['report_sha256'])
        info = self._read(report)
        require(info['source'] == job['source_hash'] and info['weights'] == proof['weights'])
        # A pinned historical worker is valid for archival reuse. No code is loaded from Logs.
        require(info['weights']['model'] == digest(self.root/'Config/moss-probe.json'))
        scan = self._scan(work/'scan.png', info['draft']['source'], gray)
        self._path(work/'raw.json')
        path = self._path(work/'raw.png')
        _, header = moss_color.load_raw(work, info['weights'], scan['sha256'])
        require(header == info['draft'] == proof['draft'])
        return dict(scan=scan, raw=self._entry(path, header['sha256']), origin='moss')

    def _native(self, folder, scan, gray):
        proof = self._read(folder/'native.json')
        size = gray.shape[::-1]
        require(proof['source'] == scan['sha256'] and proof['size'] == list(size))
        if proof['version']==moss_native.TILE_VERSION:
            rects=moss_native.tiles(*size)
            require(len(rects)>1 and [z['rect'] for z in proof['tiles']]==[list(box) for box in rects])
            for i,(rect,item) in enumerate(zip(rects,proof['tiles'])):
                l,t,r,b=rect
                sub=folder/str(i)
                tile=self._scan(sub/'scan.png',item['scan']['sha256'],gray[t:b,l:r])
                require(tile==item['scan'] and digest(self._path(sub/'native/native.json'))==item['receipt']['sha256'])
                self._native(sub/'native',tile,gray[t:b,l:r])
        else:
            require(proof['version'] in (moss_native.VERSION,moss_native.FULL_VERSION))
            geometry=moss_native.geometry if proof['version']==moss_native.VERSION else moss_native.full_geometry
            require(proof['padded']==list(geometry(*size)))
        require(proof['weights']['model'] == digest(self.root/'Config/moss-probe.json'))
        return self._entry(folder/'raw.png', proof['sha256'], size=size)

    def _stage(self, folder, job, gray):
        """Pre-review FLUX has no raw_sha256. Check the original sd.cpp output itself."""
        cfg = job['config']
        side = job['used_side']
        require(cfg['mode'] in ('chapter', 'balanced') and side in (1024, 1152, 1280, 1536))
        stage, score = folder/'stages', job['alignment']
        if side != cfg['long_side']:
            stage, score = stage/'retry', job['retry']
        size = paint.size(gray, side)
        with Image.open(self._path(stage/'source.png')) as ref:
            require(ref.mode == 'RGB' and ref.size == size)
            exact = Image.fromarray(gray).resize(size, Image.Resampling.LANCZOS).convert('RGB')
            require(ref.tobytes() == exact.tobytes())
        path = self._path(stage/'paint.png')
        sha = digest(path)
        with Image.open(path) as image:
            require(image.size == size and image.mode == 'RGB')
            params = image.info['parameters'].split(', ')
            require('Model: flux-2-klein-4b-Q8_0.gguf' in params and
                    f"Seed: {cfg['seed']}" in params and 'Steps: 4' in params and 'Sampler: Euler' in params)
            aligned, stats = registration.align(gray, np.asarray(image))
            require(stats['raw'] == score['raw'] and stats['selected'] == score['selected'])
        with Image.open(self._path(folder/'color.png')) as saved:
            require(np.array_equal(aligned, np.asarray(saved)))
        return self._entry(path, sha, size=size)

    def _selection(self, folder, row, gray, found, seen):
        if not str(row['folder']).isdecimal():
            seen.update(('flux', 'raw'))
            return
        page = self._path(folder/str(row['folder']))
        if (page/'flux').exists():
            seen.add('flux')
        if (page/'native').exists():
            seen.add('raw')
        if (page/'fit').exists():
            seen.add('raw')
        scan = self._scan(page/'scan.png', row['scan']['sha256'], gray)
        require(row['scan']['file'] == scan['file'] and row['size'] == list(gray.shape[::-1]))
        found.setdefault('scan', scan)
        if 'flux' not in found and (page/'flux').exists():
            receipt = self._read(page/'flux/flux.json')
            require(receipt['scan'] == scan['sha256'])
            size = None
            if 'params' in receipt:
                require(receipt['params']['model'] == 'flux-2-klein-4b-Q8_0')
                if receipt['params'].get('grid')=='flux-native-dgl-2':
                    size=gray.shape[::-1]
                    padded=tuple((s+31)//32*32 for s in size)
                    require(receipt['size']==list(size) and receipt['padded']==list(padded))
                    require(receipt['shapes']['source_shape']==[*padded,3,1])
                    require(receipt['shapes']['ref_shape']==receipt['shapes']['target_shape']==[padded[0]//16,padded[1]//16,128,1])
                    require(digest(self._path(page/'flux/native.dgl'))==receipt['graph']['sha256'])
                    for field,file in [('source','source.png'),('uncropped','padded.png')]:
                        image=self._entry(page/'flux'/file,receipt[field]['sha256'],size=padded)
                        require(image==receipt[field])
                    with Image.open(page/'flux/source.png') as im:
                        require(im.crop((0,0,*size)).tobytes()==Image.fromarray(gray).convert('RGB').tobytes())
                    with Image.open(page/'flux/padded.png') as im, Image.open(self._path(page/'flux/paint.png')) as final:
                        require(im.crop((0,0,*size)).tobytes()==final.tobytes())
                else:
                    size = paint.size(gray, receipt['params']['side'])
            layer = self._entry(page/'flux/paint.png', receipt['sha256'], size=size)
            require(receipt['file'] == layer['file'])
            found['flux'] = layer
        if 'raw' not in found and (page/'fit').exists():
            size=work_size(gray.shape[::-1])
            require(size != gray.shape[::-1])
            expected=Image.fromarray(gray).resize(size,Image.Resampling.LANCZOS)
            resized=self._scan(page/'proxy.png',row['proxy']['sha256'],np.asarray(expected))
            require(row['proxy']==resized)
            found['raw']=self._native(page/'fit',resized,np.asarray(expected))
            found['origin']='fit'

    def _job(self, folder, job, gray, found, seen):
        cp = job.get('color_pass', {})
        engine = job.get('color_generator')
        if cp.get('mode') == 'original' or job.get('fast') is True:
            return
        work = folder/'color-engine/moss'
        if 'raw' not in found and ('moss' in cp or (work/'raw.json').exists() or (work/'raw.png').exists()):
            seen.add('raw')
            try:
                require(job['personal_guidance'] is False and cp['page'] == job['source_hash'])
                found.update(self._moss(work, job, gray))
            except INVALID:
                pass
        if 'flux' in found or engine not in ('flux', None):
            return
        if engine == 'flux' or (folder/'stages/paint.png').exists() or (folder/'color.png').exists():
            seen.add('flux')
            require(job['fast'] is False and not job.get('personal_guidance'))
            if cp:
                require(job.get('personal_guidance') is False and engine == cp['generator'] == 'flux'
                        and cp['page'] == job['source_hash'])
                size = paint.size(gray, job['used_side']) if 'used_side' in job else None
                found['flux'] = self._entry(folder/'color.png', cp['raw_sha256'], size=size)
            else:
                found['flux'] = self._stage(folder, job, gray)

    def find(self, source: Path) -> dict:
        source = self._source(source)
        key = digest(source)
        found, seen = {}, set()
        candidates = sorted(self.jobs.get(key, ()), key=lambda item: item[0])
        if candidates:
            gray = paint.read(source)
            for rank, folder, job in candidates:
                try:
                    if rank == 0:
                        self._selection(folder, job, gray, found, seen)
                    else:
                        self._job(folder, job, gray, found, seen)
                except INVALID:
                    continue
                if 'raw' in found and 'flux' in found:
                    break
            if 'scan' in found:
                for folder in self.native.get(found['scan']['sha256'], ()):
                    seen.add('raw')
                    try:
                        found['raw'] = self._native(folder, found['scan'], gray)
                        found['origin'] = 'native'
                        break
                    except INVALID:
                        continue
            require(digest(source) == key)
        if 'raw' in found and 'flux' in found and found['raw']['sha256'] == found['flux']['sha256']:
            del found['flux']
        self.blocked[key] = seen.difference(found)
        if 'flux' in found:
            found.setdefault('origin', 'flux')
        return found if 'origin' in found else {}

    def suspect(self, source: Path) -> set[str]:
        """Donors with evidence of a prior attempt but no verifiable copy."""
        source = self._source(source)
        key = digest(source)
        if key not in self.blocked:
            self.find(source)
        return self.blocked[key].copy()
