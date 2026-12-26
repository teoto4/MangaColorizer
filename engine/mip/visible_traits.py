"""Private CPU observations for originals and candidate drawings.

Only a small allow-list of appearance signals leaves this reader. The model
scores are not calibrated probabilities, identities or canonical colours.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .runtime import digest, local


VERSION = 'visible-traits-1'
REGISTRY = Path('Config/traits-weights.json')
# Pool interchangeable names only within a single visual observation.
APPEARANCE = {
    'shape': ('spiked_hair','hair_slicked_back','pompadour','messy_hair','curly_hair','wavy_hair',
              'straight_hair','braid','twin_braids','twin_tails','twintails','ponytail','side_ponytail',
              'hair_bun','double_bun','bob_cut','braided_ponytail','high_ponytail','crew_cut','bald',
              'drill_hair','flipped_hair','afro','hime_cut','mohawk','buzz_cut','big_hair','shaved_head',
              'bowl_cut','low_ponytail','wolf_cut'),
    'length': ('long_hair','short_hair','very_long_hair','medium_hair','absurdly_long_hair','very_short_hair'),
    'fringe': ('blunt_bangs','parted_bangs','forehead','swept_bangs','hair_between_eyes','sidelocks',
               'long_sidelocks','bangs','asymmetrical_bangs','hair_over_one_eye','ahoge'),
    'face': ('beard','facial_hair','stubble','moustache','mustache','goatee','freckles','scar','scar_on_face',
             'mole','mole_under_eye','thick_eyebrows','pointy_ears','eyepatch','glasses','rounded_eyewear',
             'sunglasses','hair_ornament','hoop_earrings','earrings','animal_ears','horns','hairclip','hair_ribbon'),
    'wear': ('shirt','collared_shirt','jacket','tank_top','suit','formal','dress','armor','cloak','hood',
             'sweater','hat','hat_bow','bow','choker','tie','necktie','necklace','jewelry','uniform',
             'maid_headdress','turtleneck','hoodie','hairband','scarf','face_mask','blindfold'),
}
EXTRA = ('red_hair','pendant','day','night','smile','tears','dark_skin')
SIGNALS = frozenset(k for group in APPEARANCE.values() for k in group).union(EXTRA)


def available(root):
    path = root/REGISTRY
    if not path.is_file():
        return False
    info = json.loads(path.read_text(encoding='utf-8-sig'))
    return all(local(root/'models/context',Path(info[k]['name'])).is_file() for k in ('visual','labels'))


def verify(root, cache):
    path = root/REGISTRY
    info = json.loads(path.read_text(encoding='utf-8-sig'))
    result = {}
    for key in ('visual','labels'):
        spec = info[key]
        target = local(root/'models/context',Path(spec['name']))
        st = target.stat()
        stamp = ('traits',str(target),st.st_size,st.st_mtime_ns,spec['bytes'],spec['sha256'])
        if stamp not in cache:
            if st.st_size!=spec['bytes'] or digest(target)!=spec['sha256']:
                raise ValueError(f'Изменился файл признаков {target.name}')
            cache[stamp] = True
        result[key] = target
    return result,dict(version=VERSION,registry=digest(path),model=info['visual']['sha256'],
                       labels=info['labels']['sha256'],code=digest(Path(__file__)))


def preprocess(art):
    """Match the evaluated WD path, including BGR and the order of resizes."""
    side = max(art.size)
    if side>8192 or min(art.size)<1:
        raise ValueError('Размер образца для признаков вне диапазона')
    im = ImageOps.pad(art.convert('RGB'),(side,side),method=Image.Resampling.BICUBIC,color='white')
    return np.float32(im.resize((448,448),Image.Resampling.BICUBIC))[...,::-1].copy()[None]


class Reader:
    def __init__(self,root,cache=None):
        import onnxruntime as rt
        paths,self.proof = verify(root,cache if cache is not None else {})
        with paths['labels'].open(encoding='utf-8-sig',newline='') as stream:
            tags = [r['name'] for r in csv.DictReader(stream)]
        if len(tags)!=10861 or not all(k in tags for k in EXTRA):
            raise ValueError('Словарь не соответствует модели признаков.')
        self.count = len(tags)
        self.index = {t:i for i,t in enumerate(tags) if t in SIGNALS}
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.log_severity_level = 3
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.net = rt.InferenceSession(str(paths['visual']),opts,providers=['CPUExecutionProvider'])
        self.key = self.net.get_inputs()[0].name

    def observe(self,image):
        data = self.net.run(None,{self.key:preprocess(image)})[0]
        if (data.shape!=(1,self.count) or not np.isfinite(data).all() or
                data.min()<0 or data.max()>1):
            raise ValueError('Некорректные наблюдения.')
        return {key:float(data[0,i]) for key,i in self.index.items()}

    def head(self,gray,box):
        """Drawings only. No generated colours, old corrections or other pages."""
        image = gray if isinstance(gray,Image.Image) else Image.fromarray(gray)
        l,t,r,b = box
        if not (0<=l<r<=image.width and 0<=t<b<=image.height):
            raise ValueError('Граница портрета вышла за пределы страницы.')
        dx,dy = round(.21*(r-l)),round(.32*(b-t))
        surround = [max(0,l-dx),max(0,t-int(.5*dy)),min(image.width,r+dx),min(image.height,b+dy)]
        a = self.observe(image.crop(box).convert('L'))
        c = self.observe(image.crop(surround).convert('L'))
        return {k:max(a[k],c[k]) for k in a}
