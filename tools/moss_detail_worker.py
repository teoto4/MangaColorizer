"""One bounded native prompt study. Run from detail_study on an approved published pair."""
import argparse
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest, fingerprint, local, local_gpu_job
from moss_scene_probe import description


def token_count(text):
    from mip.moss_prompts import TEMPLATE
    from transformers import Qwen2Tokenizer
    folder = ROOT/'engine/studio_runtime/comfy/comfy/text_encoders/qwen35_tokenizer'
    tok = Qwen2Tokenizer.from_pretrained(str(folder),local_files_only=True)
    return len(tok.encode(TEMPLATE.format(text),add_special_tokens=False))


def run(scan,prompt):
    if (not prompt.startswith('comic. ') or not 1024<len(prompt)<=1780 or
            any(t in prompt for t in ('<|','|>','\0'))):
        raise ValueError('Ожидается длинная инструкция для сверки с имеющимся RAW.')
    tokens=token_count(prompt)
    if tokens>448:
        raise ValueError('Недостаточно места в буфере текстовых признаков.')
    from studio_anima import torch
    import moss_scene_probe as scene
    import moss_worker
    import moss_author_render
    from mip import moss_native, moss_prompts, moss_author, moss_resident
    torch.set_num_threads(4)
    code=[Path(m.__file__) for m in (scene,moss_worker,moss_native,moss_prompts,
                                    moss_author,moss_resident,moss_author_render)]
    recipe=dict(version='text-study/1',source=digest(scan),prompt=prompt,tokens=tokens,
                text_environment=moss_prompts.key_for(ROOT,torch),fan=0,
                script=digest(Path(__file__)),implementation={p.name:digest(p) for p in code})
    root=local(ROOT/'Logs',Path('scene-moss'))
    key=fingerprint(recipe)
    dest=local(root,Path(key))
    if dest.exists():
        doc=json.loads((dest/'trial.json').read_bytes())
        if (doc['recipe']!=recipe or digest(dest/'raw.png')!=doc['sha256']
                or digest(dest/'native.json')!=doc['native']):
            raise ValueError('Файлы опыта изменены.')
        return key
    tmp=root/('.partial-'+uuid.uuid4().hex)
    tmp.mkdir()
    with torch.inference_mode(),description(key,prompt),moss_author_render.loader(None,0.,False):
        moss_native.render(ROOT,scan,tmp,hot=4,full=True)
    proof=json.loads((tmp/'native.json').read_bytes())
    rec=proof['receipt']
    if (proof['source']!=recipe['source'] or digest(scan)!=recipe['source'] or
            proof['sha256']!=digest(tmp/'raw.png') or rec['text']['key']!=key or
            rec['memory'].get('author_layers',0) or rec['memory'].get('author_scale',0) or
            (rec['seed'],rec['cfg'],rec['steps'],rec['sampler'])!=(7,3,30,'er_sde')):
        raise ValueError('Изменились условия опыта.')
    info=dict(recipe=recipe,native=digest(tmp/'native.json'),sha256=proof['sha256'],
              elapsed=proof['elapsed'],peak=rec['peak_torch_mib'])
    (tmp/'trial.json').write_text(json.dumps(info,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.rename(dest)
    return key


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan',required=True)
    parser.add_argument('--prompt',required=True)
    args=parser.parse_args()
    scan=local(ROOT/'Logs/reading-detail',local(ROOT/'Logs',Path(args.scan)))
    if scan.parent.name!='scans' or scan.suffix!='.png':
        raise ValueError('Ожидается локальная копия проверенного скана.')
    with local_gpu_job(ROOT):
        print('SCENE_PROBE',run(scan,args.prompt),flush=True)
