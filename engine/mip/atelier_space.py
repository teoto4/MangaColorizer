"""Spatial identity guidance for two SnapRef v3 character references.

Runs only inside one isolated, sequential Studio worker. The audit never uses
the requested order to decide who actually appeared where.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


VERSION = 'snap-duo-1'
BLOCKS = 28
GAIN = .965
SOFT = .055


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameters(job):
    refs = job['refs']
    if (job['engine']!='snap3' or job.get('two_characters') is not True or
            job.get('reference_mode') not in ('cs','char') or job.get('sides') not in ('left','right')
            or len(refs)!=2 or job['width']%16 or job['height']%16 or job.get('ref_end',1.)!=1.):
        raise ValueError('Ожидались два отдельных портрета в SnapRef 3.')
    sources = [_digest(p) for p in refs]
    if sources[0]==sources[1]:
        raise ValueError('Для расстановки нужны два разных портрета.')
    return dict(version=VERSION,code=_digest(__file__),refs=sources,
                width=job['width'],height=job['height'],first=job['sides'],
                seed=job['seed'],strength=GAIN,softness=SOFT)


def _maps(q,params):
    import torch

    h,w = params['height']//16,params['width']//16
    x = ((torch.arange(w,device=q.device)+.5)/w).repeat(h).view(1,1,-1,1)
    gain = GAIN if params['first']=='left' else -GAIN
    shift = gain*torch.tanh((.5-x)/SOFT)
    # The two positive multipliers sum to two and smoothly meet at the centre.
    return torch.log1p(shift),torch.log1p(-shift)


@contextmanager
def route(snap,job):
    record = parameters(job)
    tokens = job['width']*job['height']//256
    current = snap._set_attn_state
    normal = snap._rows_attention
    maps = {}
    counts = []
    sizes_seen = None

    def capture(dm,state):
        if state is not None and 'cache' in state:
            if state.get('rows') is not None:
                raise RuntimeError('Unexpected SnapRef row selection')
            counts.append(0)
            state = dict(state,rows=[0])
        return current(dm,state)

    def routed(q,k,v,kv,sizes,biases,rows,row_biases=None,sel=None,row_biases_t=None):
        nonlocal sizes_seen
        if not (counts and len(sizes)==len(biases)==2 and rows==[0] and
                row_biases is None and q.shape[:2]==(1,tokens)):
            raise RuntimeError('Unexpected SnapRef attention shape')
        if q.device not in maps:
            maps[q.device] = _maps(q,record)
        adjusted = [a+b for a,b in zip(biases,maps[q.device])]
        counts[-1] += 1
        if sizes_seen is None:
            sizes_seen = list(sizes)
        if list(sizes)!=sizes_seen:
            raise RuntimeError('SnapRef token layout changed')
        return normal(q,k,v,kv,sizes,adjusted,rows,row_biases,sel,row_biases_t)

    snap._set_attn_state = capture
    snap._rows_attention = routed
    try:
        yield record
        record.update(blocks=counts,tokens=tokens,reference_tokens=sizes_seen)
    finally:
        snap._set_attn_state = current
        snap._rows_attention = normal
        maps.clear()


def verify(job,record,sha):
    expected = parameters(job)
    dims = record.get('reference_tokens')
    if (any(record.get(k)!=v for k,v in expected.items()) or record.get('sha256')!=sha or
            record.get('blocks')!=[BLOCKS]*job['steps'] or
            record.get('tokens')!=job['width']*job['height']//256 or
            not isinstance(dims,list) or len(dims)!=2 or not all(type(v)==int and v>0 for v in dims)):
        raise ValueError('Не удалось проверить работу расстановки по сторонам кадра.')
    return record


def receipt(path,job,record):
    record['sha256'] = _digest(path)
    verify(job,record,record['sha256'])
    path.with_suffix('.spatial.json').write_text(json.dumps(record,indent=2),encoding='utf-8')


def observation(job,report):
    from .atelier_check import ownership

    seen = ownership(report,job['width'])
    wanted = [0,1] if job['sides']=='left' else [1,0]
    state = 'uncertain'
    if seen and len(seen)==2:
        state = 'consistent' if seen==wanted else 'reversed'
    return dict(status=state,expected=wanted,observed=seen)
