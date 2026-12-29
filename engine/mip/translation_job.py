"""Translation pipeline for one work. Page caches stay private and are keyed by evidence."""
import json
from pathlib import Path
import time
import uuid

from . import translation_story as story
from . import translation_models as models
from .runtime import fingerprint, digest, local, encode


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("x",encoding="utf-8") as f:
        f.write(encode(data))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Cache:
    def __init__(self,dirpath):
        self.dir = dirpath

    def get(self,stage,key,fn):
        uid = fingerprint([stage,key])
        path = self.dir/stage/(uid+".json")
        if path.exists():
            obj = read(path)
            if obj.get("id")!=uid or fingerprint(obj["value"])!=obj["checksum"]:
                raise ValueError("Повреждён локальный кэш перевода")
            return obj["value"]
        now=time.monotonic()
        result = fn()
        put(path,dict(id=uid,value=result,checksum=fingerprint(result),seconds=round(time.monotonic()-now,3)))
        return result


def translate(root,books,target,cache,*,dual=True,report=print):
    """Load each model once per batch. A book never sees any other book's glossary."""
    proof = {}
    if dual:
        with models.worker(root,'hy') as (run,stamp):
            proof["draft"]=stamp
            for pages in books:
                for p in pages:
                    rows = p["blocks"]
                    key = ["chapter-translation/1",stamp,target,p["sha256"],[(r['id'],r["source"]) for r in rows]]
                    report("Черновик",p['number'])
                    data = cache.get("draft",key,lambda:story.balanced(rows,run,target))
                    for b in rows:
                        b["draft"] = data.get(b["id"],"")
    with models.worker(root,"editor") as (run,stamp):
        proof["editor"]=stamp
        for pages in books:
            guides = []
            for part in story.chunks(pages):
                report("Контекст",part[0]["number"],"–",part[-1]["number"])
                key = [story.VERSION,stamp,target,[[p['number'],p.get('cue'),[(b['id'],b['source'],b.get('draft')) for b in p['blocks']]] for p in part]]
                try:
                    notes = cache.get("story",key,lambda:story.brief(run,part,target))
                except (ValueError,TypeError):
                    report("Повтор по ключевым репликам",part[0]["number"],"–",part[-1]["number"])
                    try:
                        notes = cache.get("story-short",["dialogue-anchors/1",key,
                                          [[b.get("hold") for b in p["blocks"]] for p in part]],
                                          lambda:story.recovery_brief(run,part,target))
                    except (ValueError,TypeError):
                        notes = dict(summary="",terms=[],turns=[],pages=[p["number"] for p in part],
                                     status="hypothesis",doubts="План требует проверки")
                guides.append(story.grounded_context(notes, part, target))
            glossary={}
            for note in guides:
                for term in note.get("terms",[]):
                    glossary.setdefault(term['source'],term)
            from .translation_quality import glossary as trusted_terms
            terms = trusted_terms(pages,glossary.values())
            for i,p in enumerate(pages):
                selected = next(s for s in guides if p['number'] in s['pages'])
                p["story"] = dict(selected,terms=terms)
                report("Редактура",p["number"])
                ctx = story.targets(pages,i)
                rows = p['blocks']
                # This same request, including the draft and neighbouring text, must be replayable.
                key = [story.VERSION,stamp,story.prompt_for(p,rows,p["story"],ctx,target)]
                data = cache.get("translate",key,lambda:story.render_dialogue(run,p,rows,p["story"],ctx,target))
                for b in rows:
                    b.update(data[b["id"]])
                    if b['kind']=="sound" and not b.get("hold"):
                        b["hold"]="sound"
    return proof


def proofread(root,books,target,cache,report=print):
    from . import translation_quality as qa
    jobs = []
    for pages in books:
        evidence = qa.collect(pages)
        names = qa.glossary(pages,[a for p in pages for a in p['story']['terms']])
        for p in pages:
            p["markers"]=[e for e in evidence if e["page"]==p['number']]
            p["terms"]=names
            if target!="ru":
                continue
            prompt,rows = qa.proof_prompt(p)
            if prompt:
                jobs.append((p,prompt,rows))
    proof = {}
    if jobs:
        with models.worker(root,'qwen') as (run,stamp):
            proof = stamp
            for p,prompt,rows in jobs:
                report('Корректура',p['number'])
                try:
                    choices = cache.get("proof",[qa.VERSION,stamp,prompt],lambda:qa.proofread(run,prompt,rows))
                except (ValueError,TypeError):
                    choices = {}
                for b in p["blocks"]:
                    if b['id'] in choices:
                        if not qa.ending_change(b["translation"],choices[b["id"]]):
                            b["suggestion"]=choices[b["id"]]
                            continue
                        b["before_proof"]=b["translation"]
                        b["translation"]=choices[b['id']]
    for pages in books:
        qa.audit(pages)
    return proof
