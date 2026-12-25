"""Character Studio operations shared by the local UI and tests."""
import json
import time
from uuid import uuid4

import direction
import guide_selection

from .studio_cards import KIND, Studio, clean, work_key
from .runtime import digest


class Controller:
    def __init__(self,root,session):
        self.repo=Studio(root,session.src)
        self.session=session
        self.status={'phase':'idle'}

    def work(self,group):
        if group not in self.session.groups:
            raise ValueError('Выберите папку с оригиналами.')
        folder=(self.repo.source/group).resolve()
        return folder,work_key(self.repo.source,folder)

    def collection(self,group):
        _,work=self.work(group)
        revision,state=self.repo.load(work)
        cards=[]
        for card in state['cards'].values():
            rows=self.repo.generation_rows(work,card)
            candidates=[r for r in rows if r.get('label') not in ('text','refs')
                        or r['id'] in card.get('variant_decisions',{})]
            ranked={}
            for item in candidates:
                metrics=item['metrics']
                dist=metrics.get('face_distance')
                neighbor=metrics.get('other_distance')
                if (dist is None or item.get('holdout') is None or
                        card.get('variant_decisions',{}).get(item['id'])=='rejected' or
                        item['view']!='face' and not metrics.get('full_body_joints') or
                        neighbor is None or neighbor-dist<.015):
                    continue
                slot=item['slot']
                if slot not in ranked or dist<ranked[slot]['metrics']['face_distance']:
                    ranked[slot]=item
            recommended={r['id'] for r in ranked.values()}
            cards.append(dict(card,candidates=[dict(item,recommended=item['id'] in recommended) for item in candidates]))
        cards.sort(key=lambda card:(not card['approved'],-len(card['refs']),card['name'].casefold()))
        return dict(revision=revision,cards=cards,history=self.repo.db.history(work,KIND,'roster'),status=self.status)

    def import_saved(self,group,active=False):
        folder,_=self.work(group)
        if active:
            session=self.session.active()
            if not hasattr(session,'data') or folder!=session.folder:
                raise ValueError('Сначала откройте анкету выбранной папки.')
            data,form=session.data,session.answers
            source='guide:'+session.store.name
        else:
            exact={name:digest(folder/name) for name in self.session.groups[group]}
            best=None
            for entry in self.session.cache.glob('*'):
                if not entry.is_dir():
                    continue
                try:
                    found=guide_selection.load(entry)
                except (KeyError,ValueError,OSError):
                    continue
                if not found:
                    continue
                scan,answers=found
                if not any(answers['links']) and not answers.get('extra'):
                    continue
                if not all(exact.get(p['name'])==p['sha'] for p in scan['pages']):
                    continue
                rank=(len(scan['pages']),entry.stat().st_mtime_ns)
                if best is None or rank>best[0]:
                    best=rank,entry,scan,answers
            if not best:
                raise ValueError('Нет подходящей анкеты. Сначала найдите героев в Guide и сохраните её.')
            _,entry,data,form=best
            source='guide:'+entry.name
        _,_,inserted,conflicts=self.repo.import_plan(folder,direction.compile_plan(data,form),source)
        return dict(imported=inserted,conflicts=conflicts,pages=len(data['pages']))

    def inspect_ref(self,group,card_id,ref_id,part):
        from io import BytesIO
        if part not in ('portrait','body'):
            raise ValueError('Неизвестный тип кропа.')
        _,work=self.work(group)
        _,state=self.repo.load(work)
        ref=state['cards'][card_id]['refs'][ref_id]
        crop=self.repo.image(ref,part)
        crop.thumbnail((850,1000))
        mem=BytesIO()
        crop.save(mem,format='JPEG',quality=92)
        return mem.getvalue()

    def generate(self,group,request):
        from . import studio_render as render
        from .runtime import local_gpu_job
        _,work=self.work(group)
        revision,state=self.repo.load(work)
        if request['revision']!=revision:
            raise ValueError('Карточки изменились. Обновите страницу.')
        card=state['cards'][request['id']]
        view,stance,expression=(request.get(k) for k in ('view','pose','expression'))
        if view not in render.VIEWS or stance not in render.POSES or expression not in render.EXPRESSIONS:
            raise ValueError('Укажите ракурс, позу и выражение.')
        count=request.get('count',2)
        seed=request.get('seed',42)
        if type(count) is not int or count not in (1,2,3) or type(seed) is not int or not 0<=seed<=2**31-4:
            raise ValueError('Укажите от одного до трёх вариантов и допустимый seed.')
        outfit=card['outfits'][request['outfit']] if request.get('outfit') else None
        if outfit is None and len(card['outfits'])==1:
            outfit=next(iter(card['outfits'].values()))
        refs=card['refs']
        if not refs:
            raise ValueError('Нужны оригинальные референсы.')
        def rank(ref,part):
            l,t,r,b=ref[part]
            return (part in ref['preferred'], bool(outfit and ref['id'] in outfit['refs']),
                    ref['view']==view, (r-l)*(b-t))
        face=(refs[request['face']] if request.get('face')
              else max(refs.values(),key=lambda r:rank(r,'portrait')))
        body=(refs[request['body']] if request.get('body')
              else max(refs.values(),key=lambda r:rank(r,'body')))
        other=[r for r in refs.values() if r['page_sha'] not in {face['page_sha'],body['page_sha']}]
        holdout=max(other,key=lambda r:rank(r,'portrait'),default=None)
        face_image=self.repo.image(face,'portrait')
        inputs=[face_image,self.repo.image(body,'body')]
        matching=self.repo.image(holdout,'portrait') if holdout else face_image
        negative=[]
        for other_card in state['cards'].values():
            if other_card['id']==card['id'] or not other_card['refs']:continue
            ref=max(other_card['refs'].values(),key=lambda r:rank(r,'portrait'))
            negative.append(self.repo.image(ref,'portrait'))
            if len(negative)>=3:break
        visual=None
        edited=request.get('parent')
        correction=clean(request.get('correction',''),280)
        if edited:
            candidate=next((v for v in self.repo.generation_rows(work,card) if v['id']==edited),None)
            if not candidate or not correction:
                raise ValueError('Выберите вариант этой карточки и опишите правку.')
            from PIL import Image
            with Image.open(self.repo.candidate_file(candidate)) as image:inputs.append(image.copy())
        elif card['main'] and request.get('use_main',True):
            anchor=next((v for v in self.repo.generation_rows(work,card) if v['id']==card['main']),None)
            if anchor and card.get('variant_decisions',{}).get(anchor['id'])=='confirmed' and (
                    not outfit or anchor.get('outfit')==outfit['id']):
                from PIL import Image
                with Image.open(self.repo.candidate_file(anchor)) as image:inputs.append(image.copy())
                visual=anchor['id']
        begin=time.perf_counter()
        jobs=([(angle,'stand','neutral') for angle in ('front','side','back','angle')]
              if request.get('series') else [(view,stance,expression)]*count)
        with local_gpu_job(self.repo.root):
            try:
                for n,(view,stance,expression) in enumerate(jobs):
                    self.status=dict(phase='generating',message=f'Вариант {n+1} из {len(jobs)}',group=group)
                    key=uuid4().hex
                    folder=self.repo.root/'Logs'/'character-studio'/key
                    guide_image=(view!='front' or stance!='stand')
                    prompt=render.prompt(card,outfit,view,stance,expression,guide_image)
                    if visual:
                        prompt+=' The additional approved color image shows the costume and proportions. Preserve the face from the original manga references.'
                    if edited:
                        prompt+=' The last colored reference is a draft to revise. Use the original manga references for identity and preserve unchanged details. Revision: '+correction
                    recipe=render.render(self.repo.root,folder,inputs,prompt,view,stance,seed+n,guide_image=guide_image)
                    try:
                        metrics=render.evaluate(folder/'candidate.png',matching,view,negative)
                    except (OSError,ValueError,RuntimeError) as exc:
                        metrics=dict(observations=['Кандидат сохранён. Автоматическая оценка пропущена.'],
                                     error=type(exc).__name__)
                    row=dict(id=key,character=card['id'],view=view,pose=stance,expression=expression,
                             outfit=outfit['id'] if outfit else None,
                             slot='/'.join([view,stance,expression,outfit['id'] if outfit else 'default']),
                             recipe=recipe,prompt=prompt,metrics=metrics,revision=revision,
                             inputs=[face['id'],body['id']],approved_reference=visual,parent=edited,
                             holdout=holdout['id'] if holdout else None,
                             generated_parts='Невидимые части тела, одежда и ракурсы предположительны.',
                             seconds=round(time.perf_counter()-begin,1))
                    (folder/'candidate.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
                    self.repo.db.append(work,'character.candidate',key,row,
                                        dict(source='character-studio',implementation='flux-multiref-v1'))
                self.status=dict(phase='done',message=f'Сохранено вариантов: {len(jobs)}.')
            except Exception:
                self.status=dict(phase='error',message='Генерация остановилась. Уже готовые варианты сохранены.')
                raise

    def asset(self,group,card_id,key):
        _,work=self.work(group)
        _,state=self.repo.load(work)
        card=state['cards'][card_id]
        row=next((r for r in self.repo.generation_rows(work,card) if r['id']==key),None)
        if row is None:
            raise ValueError('Вариант не принадлежит этой карточке.')
        return self.repo.candidate_file(row).read_bytes()
