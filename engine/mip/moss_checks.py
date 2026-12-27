"""Bounded optional checks after the normal MOSS+ colour and detail passes."""
from pathlib import Path

import numpy as np
from PIL import Image

from . import iris_projection as ip, iris_review, limb_continuity
from .runtime import digest

VERSION = 'moss-plus-1.4'
CONSENSUS_VERSION = 'moss-plus-1.4.1'


def configure(root,cfg,requested,mode,*,jpg=False,consensus=False,finish=False,proof=False,spatial=False,material=False,light=False):
    """Pin optional resources to this run only. Never inherit a stale activation."""
    cfg.pop('moss_checks',None)
    cfg.pop('iris_profile',None)
    cfg.pop('skin_consensus',None)
    cfg.pop('print_finish',None)
    cfg.pop('color_proof',None)
    cfg.pop('spatial_proof',None)
    cfg.pop('material_proof',None)
    cfg.pop('light_proof',None)
    if type(light) is not bool or (light and material is not True):
        raise ValueError('Для светотени 1.9 требуется проверка материалов 1.8.')
    if type(material) is not bool or (material and spatial is not True):
        raise ValueError('Модуль костюмов 1.8 требует проверки деталей 1.7.')
    if type(spatial) is not bool or (spatial and proof is not True):
        raise ValueError('Для MOSS+ 1.7 нужны расширенные проверки цвета.')
    if type(proof) is not bool or (proof and finish is not True):
        raise ValueError('Для MOSS+ 1.6 требуется проверка света и деталей 1.5.')
    if type(finish) is not bool or (finish and consensus is not True):
        raise ValueError('Уточнение света требует предварительной сверки кожи.')
    if type(consensus) is not bool or (consensus and requested is not True):
        raise ValueError('Вторая карта кожи доступна только с расширенной проверкой.')
    if not requested:
        return
    if (requested is not True or mode!='moss_plus' or cfg.get('personal_guidance',True)
            or cfg.get('character_studio',True) or cfg.get('fix_memory',True)
            or jpg or cfg.get('format')!='PNG'):
        raise ValueError('Для контроля границ и глаз выберите чистый MOSS+ и PNG.')
    cfg['iris_profile'] = ip.active(root)
    cfg['moss_checks'] = True
    if consensus:
        cfg['skin_consensus'] = True
    if finish:
        cfg['print_finish'] = True
    if proof:
        cfg['color_proof'] = True
    if spatial:
        cfg['spatial_proof'] = True
    if material:
        cfg['material_proof'] = True
    if light:
        cfg['light_proof'] = True


def eyes(root,folder,gray,draft,image,lock,page,rows,routes,trace,history,state,cfg,stop):
    rev = cfg['iris_profile']
    if rev is None:
        return image,dict(status='no-profile'),state
    if ip.active(root)!=rev:
        raise ValueError('Сменился профиль глаз в процессе обработки главы.')
    memory = trace.get('memory',{}).get('groups',[])
    after,report,proposal = iris_review.refine(
        root,folder,gray,draft,image,lock,page,rows,routes,memory,history,state,stop,
        enabled=True)
    if report.get('revision',rev)!=rev or ip.active(root)!=rev:
        raise ValueError('Не совпал профиль глаз.')
    if after is not image:
        if np.count_nonzero(np.any(after!=image,axis=2))!=report['pixels']:
            raise ValueError('Не совпал охват проверки глаз.')
        path = folder/'eyes'/'prior.png'
        with path.open('xb') as f:
            Image.fromarray(image).save(f,'PNG')
        report = dict(report,prior=digest(path))
    return after,report,proposal


def refine(root,folder,gray,base,draft,image,checks,lock,labels,materials,owners,rows,
           layout,job,routes,trace,history,state,stop,*,verify,optional,warnings,extra=None):
    """Only accept independently verified changes. Never publish failed eye history."""
    cfg = job['config']
    if cfg.get('moss_checks') is not True:
        return image,checks,state,{}
    if (job.get('personal_guidance',True) or cfg.get('fix_memory',True)
            or cfg.get('character_studio',True) or job.get('chapter',{}).get('approved')):
        raise ValueError('Сверка границ и глаз работает только в чистом режиме.')
    if stop():
        raise InterruptedError('Сверка границ остановлена.')
    consensus = None
    if cfg.get('skin_consensus') is True:
        def resolve():
            from . import skin_conflict_pass
            if extra is None or extra[-1] is None:
                raise ValueError('Не найдены карты этого прохода.')
            amended,report = skin_conflict_pass.refine(
                root,folder,gray,base,image,lock,labels,materials,owners,layout,*extra,stop)
            return verify(image,checks,amended,report)

        image,checks,consensus = optional(warnings,'consensus',resolve,
                                  (image,checks,dict(status='unavailable')))
        if stop():
            raise InterruptedError('Сверка кожи остановлена.')
    print('MOSS+ · проверяю переходы оттенка кожи',flush=True)

    def skin_pass():
        amended,report = limb_continuity.refine(folder,gray,base,image,lock,labels,
                            materials,owners,rows,layout,job,stop)
        return verify(image,checks,amended,report)

    image,checks,seams = optional(warnings,'seams',skin_pass,
                                  (image,checks,dict(status='unavailable')))
    if stop():
        raise InterruptedError('Проверка глаз остановлена.')
    print('MOSS+ · сопоставляю цвет глаз',flush=True)

    def eye_pass():
        amended,report,proposal = eyes(root,folder,gray,draft,image,lock,job['source_hash'],
                                      rows,routes,trace,history,state,cfg,stop)
        return (*verify(image,checks,amended,report),proposal)

    image,checks,eye,state = optional(warnings,'eyes',eye_pass,
                                      (image,checks,dict(status='unavailable'),state))
    if stop():
        raise InterruptedError('Проверка глаз остановлена.')
    modules = [Path(p) for p in (__file__,limb_continuity.__file__,iris_review.__file__,
               iris_review.tint.__file__,iris_review.regions.__file__,ip.__file__)]
    proof = dict(seams=seams,eyes=eye,review_code={p.stem:digest(p) for p in modules})
    if consensus is not None:
        proof['consensus'] = consensus
    return image,checks,state,proof
