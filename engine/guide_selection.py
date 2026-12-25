"""Use the saved chapter observations when exporting only part of a chapter."""
import json
import re

import direction


def has_answers(form):
    """Distinguish legacy default forms from forms with explicit guidance."""
    for card in form['chars']:
        if any(card.get(field) for field in direction.FIELDS if field != 'name'):
            return True
        if card.get('name') and not re.fullmatch(
            r'(?:Мужчина|Женщина|Персонаж) \d+', card['name']
        ):
            return True
    return bool(form.get('extra') or form.get('outfits') or any(
        any(scene.get(field) for field in (
            'place', 'light', 'note', 'crowd', 'cut', 'warm', 'reuse', 'zones', 'areas', 'frames',
        )) for scene in form['scenes']
    ))


def load(store):
    snapshot = store / 'selection.json'
    if snapshot.is_file():
        selection = json.loads(snapshot.read_text('utf8'))
        data, form = selection['scan'], selection['answers']
    else:
        if not (store / 'answers.json').is_file():
            return None
        data = json.loads((store / 'scan.json').read_text('utf8'))
        form = json.loads((store / 'answers.json').read_text('utf8'))
    direction.compile_plan(data, form)
    return data, form


def select(data, form, names):
    """Keep character keys and frame coordinates. Remap page and portrait indices."""
    by_name = {page['name']: i for i, page in enumerate(data['pages'])}
    old_pages = [by_name[name] for name in names]
    page_id = {old: new for new, old in enumerate(old_pages)}
    pages = []
    scenes = []
    for old in old_pages:
        page = dict(data['pages'][old])
        scene = dict(form['scenes'][old])
        if 'repeat' in page:
            target = page['repeat']
            if target in page_id:
                page['repeat'] = page_id[target]
            else:
                page.pop('repeat')
                scene.pop('reuse', None)
        pages.append(page)
        scenes.append(scene)
    portrait_ids = [i for i, face in enumerate(data['faces']) if face['page'] in page_id]
    faces = [dict(data['faces'][i], page=page_id[data['faces'][i]['page']])
             for i in portrait_ids]
    matrix = data['distances']
    selection = dict(pages=pages, faces=faces,
                     distances=[[matrix[i][j] for j in portrait_ids] for i in portrait_ids])
    outfits = form.get('outfits', {})
    projected = dict(
        chars=form['chars'],
        scenes=scenes,
        links=[form['links'][i] for i in portrait_ids],
        outfits={str(new): outfits[str(old)] for new, old in enumerate(portrait_ids)
                 if str(old) in outfits},
        extra=[dict(entry, page=page_id[entry['page']]) for entry in form.get('extra', [])
               if entry['page'] in page_id],
    )
    direction.compile_plan(selection, projected)
    return selection, projected
