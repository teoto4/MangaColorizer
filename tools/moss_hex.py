"""MOSS B. Format resolved sRGB swatches, retaining the text plan separately."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import sys

from mip.cloth_book import ensure
from mip.moss_prompts import TEMPLATE

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'engine/studio_runtime'
ENCODER=RUNTIME/'comfy/comfy/text_encoders'
MAX_CHARS=5200
MAX_TOKENS=1024
VERSION='moss-hex/1'


@lru_cache(maxsize=1)
def tokenizer():
    # Use the exact offline tokenizer already shipped with the MOSS worker.
    # The desktop Python and Studio Python have different site-packages.
    spec=importlib.util.spec_from_file_location('mc_qwen_tokenizer',ENCODER/'tokenizer.py')
    module=importlib.util.module_from_spec(spec)
    extra=str(RUNTIME/'py/Lib/site-packages')
    sys.path.append(extra)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(extra)
    return module.Qwen2Tokenizer.from_pretrained(str(ENCODER/'qwen35_tokenizer'))


def count(text):
    return len(tokenizer().encode(TEMPLATE.format(text),add_special_tokens=False))


def valid(code):
    return isinstance(code,str) and bool(re.fullmatch(r'#[0-9A-Fa-f]{6}',code))


def check(text):
    ensure(isinstance(text,str) and text.startswith('comic. ') and len(text)<=MAX_CHARS
           and not any(k in text for k in ('<|','|>','\0','\r','\n')),
           'Некорректная команда MOSS.')
    tokens=count(text)
    ensure(tokens<=MAX_TOKENS,f'MOSS требует {tokens} токенов при лимите {MAX_TOKENS}.')
    return tokens


def compose(page,rows,*,group=False):
    """One position and owner label per group. No merging between panels."""
    from moss_priority import terms_for
    blocks={}
    for i,o in enumerate(rows):
        owner,_,at=terms_for(o)
        code=o['rgb']
        ensure(valid(code),'Нужен цвет #RRGGBB для '+o['part'])
        state='bare' if o.get('bare') else {
            'worn':'worn','raised':'raised','lowered':'lowered','pulled_aside':'pulled aside',
            'detached':'off the body, only'}.get(o['state'],'')
        clause=' '.join(filter(None,(o['part'],state,at)))
        materials=blocks.setdefault(o['panel'],{}).setdefault(owner,{})
        materials.setdefault((code,None if group else i),[]).append(clause)
    lines=['comic. Preserve ink and text. '+page['scene'].rstrip('.')+'.']
    for panel,people in blocks.items():
        chunks=[]
        for owner,colours in people.items():
            phrases=[code+' '+', '.join(clauses) for (code,_),clauses in colours.items()]
            chunks.append((owner+' ' if owner else '')+'; '.join(phrases))
        lines.append(page['frames'][panel-1]['where']+', '+'. '.join(chunks)+'.')
    return ' '.join(lines)


def fit(page,rows):
    from moss_priority import pack, AddressOverflow
    for group in (False,True):
        text=compose(page,rows,group=group)
        if len(text)<=MAX_CHARS and count(text)<=MAX_TOKENS:
            return text,['present']*len(rows),'hex-group' if group else 'hex'
    # Keep critical bindings on dense pages. Remove optional addresses
    # before dropping any material. All source observations stay in memory.
    coded=[dict(o,tone=o['rgb']) for o in rows]
    best=None
    for shared in (False,True):
        low,high=0,MAX_CHARS+1
        while low+1<high:
            limit=(low+high)//2
            result=pack(page,coded,limit,shared)
            if not result:
                low=limit
            elif count(result[0])>MAX_TOKENS:
                high=limit
            else:
                low=limit
                score=tuple(sum(o['priority']==n and s!='memory_only' for o,s in zip(rows,result[1]))
                            for n in range(1,6))+(result[1].count('present'),)
                if best is None or score>best[0]:
                    best=score,result
    if best:
        text,status,mode=best[1]
        return text,status,'hex-'+mode
    raise AddressOverflow(page,rows,MAX_CHARS)
