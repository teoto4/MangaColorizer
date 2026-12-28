"""Data and provenance checks shared by long-lived and training-time MOSS profiles."""
from pathlib import Path
import json
from .runtime import digest,local


def validate(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def study_match(profile,adapter,study):
    """Check the actual split, not merely a coincidental profile label."""
    payload=read(study)
    current=read(adapter/'set.json')
    target=digest(study)
    validate(target==profile['study']['sha256'] and
             (digest(adapter/'set.json')==target or current.get('parent',{}).get('sha256')==target)
             and current['split']==payload['split'],'Mismatch between author and visual reference data')
    trained={row['sha256'] for row in payload['split']['train']}
    excluded={row['sha256'] for mode in ('validation','test') for row in payload['split'][mode]}
    validate(trained and trained==set(profile['train']) and not trained.intersection(excluded),
             'Invalid training split')
    for item in current['pairs']:
        if item['group']=='train':
            validate(item['source']['sha256'] in trained,'Unknown training source')
    return trained


def portable(adapter):
    """Validate training provenance before exposing the frozen author swatches to a fresh book."""
    meta=read(adapter/'author.json')
    validate(meta.get('portable')=='moss-author-colours-1','Not a portable author profile')
    files=meta['evidence']
    for name in ('base-study.json','initial.json','palette.json','set.json','run.json',
                 'material/head.npz','material/profile.json'):
        validate(digest(local(adapter,Path(name)))==files[name],'Changed portable evidence')
    spec=read(adapter/'palette.json')
    base=read(adapter/'initial.json')
    parent=read(adapter/'set.json')['pinned']
    validate(parent['sha256']==files['initial.json'] and
             base['proof']==read(adapter/'run.json')['initial'] and
             base['evidence']['set.json']==files['base-study.json'] and
             spec['head']==files['material/profile.json'] and
             spec['study']==files['base-study.json'] and spec['adapter']==meta['proof']['sha256']
             and spec['source']==files['set.json'],'Wrong portable profile')
    return spec


def colour_match(home,adapter,head,axes,spec):
    """Keep the decoder, its calibration, the study and the exact training loss tied together."""
    study=read(home/'set.json')
    validate(digest(home/'set.json')==digest(adapter/'set.json') and
             read(home/'cache/cache.json')['source']==digest(home/'set.json'),'Different colour study')
    decoder=local(home,head)/'head.json'
    target=digest(decoder)
    proof=read(local(home,axes)/'proof.json')
    validate(proof['decoder']['sha256']==target and read(decoder)['cache']==digest(home/'cache/cache.json')
             and spec['cache']==digest(home/'cache/cache.json') and
             spec.get('head',{}).get('proof')==target,'Different colour decoder')
    if 'parent' in study:
        calibration=home/'calibration.json'
        if not calibration.exists():
            calibration=local(home.parents[1]/'Logs',home.parents[1]/proof['cache']['file'])
        validate(digest(calibration)==proof['cache']['sha256']
                 and read(calibration)['source']==study['parent']['sha256'],'Wrong reference calibration')


def application(root,guide,adapter,training):
    study_spec=guide['profile']['study']
    study=local(root/'models/moss-author',root/study_spec['file'])
    trained=study_match(guide['profile'],adapter,study)
    current=read(adapter/'set.json')
    if 'parent' in current:
        pinned=current['pinned']
        if 'palette' in guide['profile']:
            spec=portable(adapter)
            validate(digest(adapter/'palette.json')==guide['profile']['palette']
                     and spec['colours']==guide['profile']['colours']
                     and study==adapter/'base-study.json','Mismatched palette')
            card=adapter/'initial.json'
        else:
            card=local(root/'models/moss-author',root/pinned['file'])
        validate(digest(card)==pinned['sha256'] and read(card)['proof']==training['initial']
                 and read(card)['evidence']['set.json']==study_spec['sha256'],
                 'Different author initialisation')
    return trained
