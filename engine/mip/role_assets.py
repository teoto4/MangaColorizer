"""One pinned, opt-in Role Ref package. Never fetch anything during inference."""
import json
from pathlib import Path
import re

from .runtime import digest, local

ADAPTER = 'comfy/anima-role-ref-kv-v3.1.safetensors'
CODE = {'comfyui/'+k+'.py' for k in ('__init__','apply','hook','native','nodes','state')}
FILES = CODE | {ADAPTER,'comfyui/LICENSE','LICENSE-MODEL.txt','NOTICE.txt'}
MANIFEST = Path('Config/atelier-role.json')
FOLDER = Path('engine/studio_runtime/role-ref')


def specification(root):
    data = json.loads(local(root,MANIFEST).read_text('utf-8-sig'))
    if (data.get('source')!='AnticPan/Anima-Role-Ref-KV' or data.get('runtime')!='3.2.3'
            or data.get('adapter')!='3.1' or set(data.get('files',{}))!=FILES
            or not re.fullmatch('[a-f0-9]{40}',data['revision'])):
        raise ValueError('Неизвестный комплект Role Ref.')
    for row in data['files'].values():
        if not (0 < row['bytes'] <= 300_000_000 and re.fullmatch('[a-f0-9]{64}',row['sha256'])):
            raise ValueError('Некорректная запись Role Ref.')
    return data


def check_file(path, row):
    if not path.is_file() or path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:
        raise ValueError('Проверьте '+path.name+' через Restore-Studio.ps1 -Atelier -Role.')


def verify(root):
    spec = specification(root)
    folder = local(root,FOLDER)
    code = local(folder,Path('comfyui'))
    if {p.relative_to(folder).as_posix() for p in code.rglob('*.py')}!=CODE:
        raise ValueError('Проверьте комплект Role Ref через Restore-Studio.ps1 -Atelier -Role.')
    for key,row in spec['files'].items():
        check_file(local(folder,Path(key)),row)
    result = {'role-ref/'+k:r['sha256'] for k,r in spec['files'].items()}
    result[MANIFEST.name] = digest(root/MANIFEST)
    return result


def inputs(job, folder):
    """Distinguish a pose sample from an additional identity or style."""
    expected = job['geometry']
    first,gesture = (local(folder,Path(k+'.png')) for k in ('first','gesture'))
    if (job['engine']!='role31' or job['backbone']!='base' or job.get('body')
            or job.get('two_characters') or job.get('reference_mode')!='role'
            or job.get('refs')!=[str(first)] or job.get('width')!=1024 or job.get('height')!=1024
            or expected['first']==expected['gesture']
            or digest(first)!=expected['first'] or digest(gesture)!=expected['gesture']):
        raise ValueError('Не совпали образцы внешности и позы в задании.')
    return first,gesture


def receipt(job, evidence, output_sha):
    if (evidence.get('sha256')!=output_sha or evidence.get('role')!='3.1'
            or any(evidence.get(k)!=job['geometry'][k] for k in ('adapter','first','gesture'))
            or evidence.get('blocks')!=28 or evidence.get('hits')!=job['steps']
            or evidence.get('calls')!=job['steps'] or evidence.get('pose') is not True
            or evidence.get('identity') is not True):
        raise ValueError('Нет полного подтверждения переноса внешности и позы.')
    return evidence
