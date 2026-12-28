"""Grounded continuity clues and a separate, bounded Russian-language proofread."""
from difflib import SequenceMatcher
import re
from .translation_story import is_target

VERSION="source-notes/2"
EVENTS = {
    'imagined': r'幻想|脑补|妄想|想像|空想|fantasi[sz]|imagin(?:e|ed|ing)|фантаз|представил',
    'recall':r'回忆|小时候|思い出|あの時|years ago|remember when|вспомни',
    'wake':r'醒来|做梦|夢だ|woke up|was a dream|приснил|просну',
    'birthday':r'生日|誕生日|birthday|д[ен][еья] рождения',
    'aside':r'差点.{0,12}说出|差点.{0,10}大声|almost.{0,16}(?:said|out loud)|чуть не.{0,25}вслух',
    'introduction':r'叫我|呼んで|call me\b|зови(?:те)? меня',
    'time':r'\b(?:19|20)[0-9]{2}[年./ \-]'
}


def collect(pages):
    records = []
    for p in pages:
        for b in p["blocks"]:
            for key,pattern in EVENTS.items():
                if re.search(pattern,b['source'],re.I):
                    records.append(dict(kind=key,page=p["number"],line=b['id'],quote=b['source'][:220]))
    return records


def glossary(pages,terms):
    saved = {}
    for term in terms:
        if not isinstance(term,dict):
            continue
        src = term.get("source","")
        # No automatic adoption from decorative text, fragments or one-off sightings.
        if len(src)<2:
            continue
        lines = [b for p in pages for b in p["blocks"]
                 if src in b["source"] and b.get('ocr') and b.get("kind")!="sound"
                 and b.get("hold") not in {"recognition","location","unmatched","conflict"}]
        if len(lines)<2:
            continue
        count = sum(src in b['ocr'] for b in lines)
        if count>=2:
            saved.setdefault(src,dict(term,lines=[b["id"] for b in lines[:8]]))
    return list(saved.values())[:32]


def proof_prompt(p):
    rows = {b["id"]:b for b in p["blocks"] if b.get('translation') and b['kind'] not in ("sound","other")}
    if not rows:
        return None, {}
    keys = list(rows)
    text = "\n".join(f"{n}. {rows[key]['speaker']}: {rows[key]['translation']}"
                     for n,key in enumerate(keys,1))
    task = """Ты корректор русского издательства. Это отрывок диалога в переводе. Пометки перед двоеточием означают того, кто говорит.
Справка о рисунке, предположительно: """ + p.get("cue","")[:190] + """
Перепиши ВСЕ нумерованные реплики естественным разговорным русским. Исправь падежи и ошибки согласования.
В парном разговоре, когда женщина спрашивает мужчину о его поступке, глагол после «ты» должен стоять в мужском роде.
В обратную сторону учитывай женский род. Смотри, кто АДРЕСАТ вопроса. Внимательно проверь все прилагательные рядом с существительными.
Никаких дополнений или изменения смысла. Имена, местоимения, даты и числа сохраняй. Если всё верно, верни исходную реплику.
""" + text + """
Ответь строго нумерованными строками, по строке на реплику. Начинай каждую с номера, точки и пробела. Не указывай говорящего или комментарии. Не добавляй кавычки.
"""
    return task,rows


def proofread(run,prompt,rows):
    changes = {}
    raw = run(prompt, limit=1260)
    pairs = re.findall(r'(?m)^(\d+)\.\s*([^\r\n]+)$',raw)
    if [int(n) for n,_ in pairs]!=list(range(1,len(rows)+1)):
        return changes
    for (key,b),(_,text) in zip(rows.items(),pairs):
        prefix = str(b.get("speaker","?"))+":"
        text = " ".join(text.strip().removeprefix(prefix).split())
        old = b["translation"]
        if not is_target(text,"ru") or text==old or ":" in text and ":" not in old:
            continue
        if SequenceMatcher(None,old,text,autojunk=False).ratio()<.78:
            continue
        salient = r'\d+|\b(?:не|нет|ни|никто|никогда|я|он|она|ты|вы|мы|мне|меня|тебе|тебя)\b'
        if re.findall(salient,old.lower())!=re.findall(salient,text.lower()):
            continue
        changes[key]=text
    return changes


def ending_change(old,new):
    """Apply a narrow subset only. Syntax and vocabulary changes remain suggestions."""
    old_tokens, new_tokens = [re.findall(r"\w+|[^\w\s]",s.lower()) for s in (old,new)]
    if not old_tokens or len(old_tokens)!=len(new_tokens):
        return False
    pairs = [(a,b) for a,b in zip(old_tokens,new_tokens) if a!=b]
    if not 1<=len(pairs)<=3:
        return False
    endings = (("л","ла","ло","ли"),("лся","лась","лось","лись"),
               ("ый","ая","ое","ые"),("ий","яя","ее","ие"))
    def agrees(a,b):
        for group in endings:
            for ending in group:
                if a.endswith(ending) and len(a)-len(ending)>=2:
                    stem=a[:-len(ending)]
                    if any(b==stem+other for other in group):
                        return True
        return False
    return all(agrees(a,b) for a,b in pairs)


def audit(pages):
    for p in pages:
        for b in p['blocks']:
            warnings = []
            if b.get("check"):
                warnings.append(b['check'])
            if b.get("evidence") in {"ocr-only","vision-only"}:
                warnings.append("Один источник чтения")
            if b.get("evidence")=="divergence" and b.get("match",0)<.62:
                warnings.append("Проверить расхождение OCR")
            if not b.get("translation"):
                warnings.append("Нет перевода")
            if re.findall(r'\d+',b["source"])!=re.findall(r'\d+',b.get("translation","")):
                warnings.append("Сверить числительные")
            if any(e["line"]==b['id'] and e['kind']=='time' for e in p.get('markers',[])):
                warnings.append("Дата в источнике. Проверить по сцене")
            b["warnings"]=warnings
