"""Prepare one editable local English action prompt. No image or prior chat is read."""
from pathlib import Path
import re
import time

from . import portrait_judge as judge
from .runtime import digest, fingerprint, local_gpu_job


VERSION = 'action-brief-1'
SEED = 631
LIMIT = 168
CAST = {'woman':'one adult woman', 'man':'one adult man', 'couple':'one adult woman and one adult man',
        'women':'two adult women', 'men':'two adult men'}
RULES = {
    'body':("You stage a single panel for a professional manga artist. Rewrite the scene brief in fluent "
         "English, as one concrete, drawable still. Begin with a short active sentence naming the specified "
         "action and its objects. Then describe the hand or body contact that makes the action legible, the "
         "visible relative positions or gap between props and subjects, and the gaze or expression. End with "
         "the specified setting and camera. Keep the requested cast, angle, nudity or costume, screen "
         "directions, and mood. No extra people, added wardrobe, invented colours, imagined events, negative "
         "instructions, or style keywords. Picture one instant, not a series. Use 40 to 65 plain words, no "
         "headings or quotes. Output the paragraph only."),
    'focus':("Stage an action illustration in English. Describe what is visible in one frame. Preserve the "
         "subject, costume or nudity, action, expression, location, angle and number of people exactly. "
         "Start with the important prop and its physical connection or visible gap to the subject. Make that "
         "relationship explicit, choose the instant where it reads best. Use simple English, 25 to 42 words, "
         "no metaphors, camera jargon, quality tags, extra characters, dialogue, negations or explanations. "
         "Output only the final visual prompt.")}
BAD = re.compile(r'[<>{}\x00-\x08\x0b\x0c\x0e-\x1f]|(?:https?|file)://|\[INST\]',re.I)


def prepare(data):
    if not isinstance(data,dict) or set(data)!={'text','cast','method'}:
        raise ValueError('Нужно одно описание сцены, состав героев и вариант постановки.')
    text = data['text']
    if (not isinstance(text,str) or not text.strip() or len(text)>1200 or BAD.search(text)
            or not text.isprintable() and not ' '.join(text.splitlines()).isprintable()):
        raise ValueError('Напишите действие и предметы обычным текстом без ссылок, до 1200 знаков.')
    if (not isinstance(data['cast'],str) or data['cast'] not in CAST or
            not isinstance(data['method'],str) or data['method'] not in RULES):
        raise ValueError('Проверьте героев и вариант постановки.')
    return dict(data)


def payload(alias,instruction,prompt):
    return dict(model=alias,stream=False,seed=SEED,temperature=0,max_tokens=LIMIT,cache_prompt=False,
                messages=[dict(role='system',content=instruction.decode('utf-8')),
                          dict(role='user',content=prompt)])


def parse(result):
    option, = result['choices']
    raw = option['message'].get('content')
    if option.get('finish_reason')!='stop' or not isinstance(raw,str):
        raise ValueError('Модель не закончила описание. Попробуйте сократить сцену.')
    text = ' '.join(raw.strip('“”" ').split()).translate(
        str.maketrans({'’':"'",'“':'"','”':'"','–':'-','—':'-'}))
    if (not 20<=len(text)<=680 or not text.isascii() or not text.isprintable()
            or BAD.search(text) or not re.search('[a-zA-Z]{3}',text)):
        raise ValueError('Не получено описание на английском. Исходный текст сохранён.')
    return text


def propose(root,data,stop):
    brief = prepare(data)
    instruction = RULES[brief['method']].encode('utf-8')
    prompt = 'Cast: '+CAST[brief['cast']]+'. Brief: '+brief['text'].strip()
    if stop():
        raise InterruptedError()
    start = time.monotonic()
    with local_gpu_job(root),judge.worker(root,stop,make_body=payload,read_reply=parse) as (call,model):
        if stop():
            raise InterruptedError()
        result = call(instruction,prompt)
    if stop():
        raise InterruptedError()
    stamp = dict(version=VERSION,worker=digest(Path(__file__)),protocol=result['image'],
                 prompt=result['prompt'],method=brief['method'],seed=SEED,tokens=LIMIT,model=model,
                 output=fingerprint(result['answer']))
    return dict(status='hypothesis',text=result['answer'],original=brief,proof=stamp,
                seconds=round(time.monotonic()-start,2))
