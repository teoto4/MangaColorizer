"""Local cache for the two fixed MOSS text embeddings. No page data or prose."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .runtime import digest, fingerprint, local


TEMPLATE = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSure,'
WORDS = ('comic', '')
LIMIT = 8 * 1024 * 1024
FIELDS = ('cond', 'pooled_output', 'attention_mask')


def key_for(root, torch):
    comfy = root/'engine/studio_runtime/comfy/comfy'
    sources = ['sd.py', 'sd1_clip.py', 'text_encoders/moss_image.py', 'text_encoders/qwen35.py']
    return fingerprint(dict(
        version=1, texts=[TEMPLATE.format(word) for word in WORDS],
        manifest=digest(root/'Config/moss-probe.json'), implementation=digest(Path(__file__)),
        torch=str(torch.__version__), cuda=str(torch.version.cuda),
        card=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        encoder=[digest(comfy/name) for name in sources]))


def pack(entries, torch):
    """Only allow tensors and explicit None. Reject any unrecognised conditioning."""
    from safetensors.torch import save
    table = {}
    if len(entries)!=2:
        raise ValueError('Two text branches required')
    for i,branch in enumerate(entries):
        if len(branch)!=1:
            raise ValueError('Unexpected conditioning schedule')
        cond,info = branch[0]
        if 'cond' in info:
            raise ValueError('Duplicate conditioning')
        for field,tensor in dict(info,cond=cond).items():
            if field not in FIELDS or (field=='cond' and tensor is None):
                raise ValueError('Unsupported text metadata')
            if tensor is not None and not torch.is_tensor(tensor):
                raise ValueError('Non-tensor text metadata')
            name = f'{i}.{field}'
            if tensor is None:
                table[name+'.none'] = torch.zeros(1,dtype=torch.uint8)
            else:
                table[name] = tensor.detach().cpu().contiguous().clone()
    return save(table)


def unpack(blob, torch):
    from safetensors.torch import load
    if not 0<len(blob)<=LIMIT:
        raise ValueError('Invalid text cache size')
    entries = [{},{}]
    for key,value in load(blob).items():
        fields = key.split('.')
        if (len(fields) not in (2,3) or fields[0] not in ('0','1') or fields[1] not in FIELDS or
                len(fields)==3 and fields[2]!='none'):
            raise ValueError('Invalid field in text cache')
        row = entries[int(fields[0])]
        name = fields[1]
        if name in row or not value.numel() or not torch.isfinite(value).all():
            raise ValueError('Invalid embedding in text cache')
        row[name] = None if len(fields)==3 else value
    result = []
    for row in entries:
        cond = row.get('cond')
        if (cond is None or cond.ndim!=3 or cond.shape[0]!=1 or not cond.is_floating_point()
                or not 1<=cond.shape[1]<=512 or not 128<=cond.shape[2]<=16384):
            raise ValueError('Invalid text sequence')
        result.append([[row.pop('cond'),row]])
    return tuple(result)


def read_cache(folder, key, torch):
    receipt = local(folder, Path(key+'.json'))
    data = local(folder, Path(key+'.safetensors'))
    if not (receipt.is_file() and data.is_file() and
            receipt.stat().st_size<=1024 and 0<data.stat().st_size<=LIMIT):
        return None
    proof = json.loads(receipt.read_text('utf8'))
    blob = data.read_bytes()
    if (proof.get('key')!=key or proof.get('sha256')!=hashlib.sha256(blob).hexdigest()):
        return None
    return unpack(blob,torch),dict(proof,mode='cache')


def store(folder,key,entries,torch):
    blob = pack(entries,torch)
    unpack(blob,torch)
    folder.mkdir(exist_ok=True,parents=True)
    proof = dict(key=key,sha256=hashlib.sha256(blob).hexdigest())
    # One GPU owner per workspace. An interrupted write is a cache miss next time.
    for suffix,data in [('.safetensors',blob),('.json',json.dumps(proof).encode('utf8'))]:
        target = local(folder,Path(key+suffix))
        pending = folder/(uuid4().hex+'.part')
        with pending.open('xb') as file:
            file.write(data)
        pending.replace(target)
    return dict(proof,mode='prepared')


def conditioning(root,weights,torch,comfy):
    """A read, key or format failure falls back to fresh in-memory conditioning."""
    key = None
    try:
        # The launcher has verified the pinned model digest. An arbitrary external
        # model passed to the probe must never share these fixed vectors.
        spec = json.loads((root/'Config/moss-probe.json').read_text('utf-8-sig'))['mossclip']
        pinned = local(root/'models/moss-probe',Path(spec['name']))
        if pinned!=Path(weights['mossclip']).resolve() or pinned.stat().st_size!=spec['bytes']:
            raise ValueError('Unpinned encoder')
        folder = local(root/'Logs',Path('moss-prompts'))
        key = key_for(root,torch)
        hit = read_cache(folder,key,torch)
        if hit:
            return hit
    except Exception as exc:
        print('MOSS text cache miss:',type(exc).__name__,flush=True)
    head = comfy.sd.load_clip([weights['mossclip']],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    entries = tuple(head.encode_from_tokens_scheduled(head.tokenize(TEMPLATE.format(word)))
                    for word in WORDS)
    if key:
        try:
            return entries,store(folder,key,entries,torch)
        except Exception as exc:
            print('MOSS text cache bypass:',type(exc).__name__,flush=True)
    return entries,dict(mode='fresh')
