"""Private Role Ref worker. Apply one identity and one movement image independently."""
import importlib.util
import json
from pathlib import Path
import sys

from mip import role_assets as assets
from mip.runtime import digest, local

ROOT = Path(__file__).resolve().parents[1]


def _module(path):
    name = '_studio_role31'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name,path/'__init__.py',
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    module = sys.modules[name]
    if Path(module.__file__).resolve()!=path/'__init__.py' or module.__version__!='3.2.3':
        raise ValueError('Role Ref runtime changed')
    return module.apply


def apply(model,vae,pixels,job):
    import folder_paths

    folder = Path(job['output']).resolve().parent
    if not folder.is_relative_to((ROOT/'Logs').resolve()):
        raise ValueError('Unsupported reference directory')
    first,gesture = assets.inputs(job,folder)
    kit = local(ROOT,assets.FOLDER)
    weights = assets.verify(ROOT)
    adapter = local(kit,Path(assets.ADAPTER))
    if weights['role-ref/'+assets.ADAPTER]!=job['geometry']['adapter']:
        raise ValueError('Role Ref adapter changed')
    folder_paths.add_model_folder_path('loras',str(adapter.parent))
    if Path(folder_paths.get_full_path_or_raise('loras',adapter.name)).resolve()!=adapter:
        raise ValueError('Ambiguous Role Ref adapter')

    node = _module(local(kit,Path('comfyui')))
    stats = dict(job['geometry'],hits=0,role='3.1')
    original = node.RefState

    class MeasuredState(original):
        def kv(self,*args,**kwargs):
            result = super().kv(*args,**kwargs)
            if result is None or len(result)!=28:
                raise ValueError('Incomplete reference conditioning')
            stats['hits'] += 1
            stats.update(blocks=len(result),calls=self._calls,
                         pose=self.pose_latent is not None,identity=self.ref_latent is not None)
            return result

    # Serial worker. Bind the trace to this object only; other frames cannot reuse it.
    node.RefState = MeasuredState
    try:
        patched, = node.AnimaRoleRefKVApply().apply(
            model,vae,image=pixels(first),pose_image=pixels(gesture),adapter=adapter.name,
            strength=1.,inject='cond only',backend='native')
    finally:
        node.RefState = original
    return patched,stats


def receipt(path,job,stats):
    stats['sha256'] = digest(path)
    assets.receipt(job,stats,stats['sha256'])
    with path.with_suffix('.role.json').open('x',encoding='utf8') as stream:
        json.dump(stats,stream,indent=2)
