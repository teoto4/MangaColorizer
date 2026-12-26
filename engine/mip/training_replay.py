"""Repeatable local training on the same host and runtime. No GPU imports here."""
import json


VERSION = 'same-runtime-1'
WORKSPACE = ':4096:8'


def configure(torch):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True,warn_only=False)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('Строгий режим воспроизводимости недоступен.')


def _unique(items):
    result = dict(items)
    if len(result)!=len(items):
        raise ValueError('Повторяющийся ключ в заголовке')
    return result


def order_header(partial,expected):
    """Sort metadata on a freshly written, unpublished safetensors checkpoint.

    The Rust serializer can reorder its string map between processes. Preserve
    the exact header length, tensor descriptor order and all payload bytes.
    """
    if partial.suffix!='.partial' or partial.is_symlink():
        raise ValueError('Expected a local temporary checkpoint')
    with partial.open('r+b') as f:
        n = int.from_bytes(f.read(8),'little')
        if not 0<n<=8*1024**2 or n+8>=partial.stat().st_size:
            raise ValueError('Invalid header length')
        raw = f.read(n)
        header = json.loads(raw,object_pairs_hook=_unique)
        if not isinstance(header,dict) or len(header)<2 or header.get('__metadata__')!=expected:
            raise ValueError('Incorrect checkpoint metadata')
        if not all(isinstance(s,str)for s in expected.values()):
            raise ValueError('Metadata values must be strings')
        header['__metadata__'] = dict(sorted(expected.items()))
        encoded = json.dumps(header,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        if len(encoded)>n or json.loads(encoded)!=header:
            raise ValueError('Unable to normalize safetensors header')
        f.seek(8)
        f.write(encoded.ljust(n,b' '))
