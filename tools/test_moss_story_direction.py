from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import moss_story_direction as d
import moss_story_book as book


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(owners={'hero': 'Kai', 'other': 'Ren', 'scene': 'scene'}, swatches={
            'shirt': dict(owner='hero', kind='garment', name='shirt', tone='teal'),
            'hand': dict(owner='other', kind='body', name='hand', tone='warm peach'),
            'rail': dict(owner='scene', kind='prop', name='rail', tone='oak'),
            'liquid': dict(owner='scene', kind='fluid', name='droplets', tone='clear'),
            'private': dict(owner='hero', kind='intimate', name='unseen', tone='pink')})
        self.frame = dict(id='P1', timeline='main', where='Center', action='One hand holds the rail.',
                          objects=[dict(ref='shirt', state='worn', evidence='cuff', at='above waist'),
                                   dict(ref='hand', state='partial', evidence='fingers', at='gripping rail'),
                                   dict(ref='rail', state='visible', evidence='grain', at='under fingers'),
                                   dict(ref='liquid', state='visible', evidence='drops', at='on skin'),
                                   dict(ref='private', state='offscreen', evidence='out of view')])
        self.page = dict(scene='Two adults by a railing.', frames=[self.frame],
                         review={k: 'none' if k == 'intimate' else 'visible' for k in d.KINDS})

    def test_owner_boundaries_and_visibility(self):
        result, state = d.render(self.plan, self.page)
        self.assertIn("Kai's shirt teal", result['palette'])
        self.assertIn("Ren's hand gripping rail", result['story'])
        self.assertIn('rail under fingers', result['story'])
        self.assertEqual(state, {('main', 'shirt'): 'worn'})
        self.assertFalse(result['objects'][-1]['sent'])
        self.assertNotIn('pink', result['palette'])
        self.assertNotIn('unseen', result['story'])
        self.assertNotIn('Kai', result['story'].split('hand')[1])

    def test_checked_visible_requires_assignment(self):
        self.page['review']['intimate'] = 'visible'
        with self.assertRaisesRegex(ValueError, 'assignments'):
            d.render(self.plan, self.page)
        self.frame['objects'][-1].update(state='partial', at='visible edge only')
        result, _ = d.render(self.plan, self.page)
        self.assertIn('pink', result['palette'])

    def test_no_blind_inheritance_after_wardrobe_change(self):
        removed = deepcopy(self.page)
        removed['review']['garment'] = 'none'
        removed['frames'][0]['objects'][0].update(state='removed', change='put aside')
        hidden = deepcopy(removed)
        hidden['frames'][0]['objects'][0].update(state='occluded')
        past = deepcopy(self.page)
        past['frames'][0]['timeline'] = 'earlier'
        pages = {'1': self.page, '2': removed, '3': hidden, '4': past}
        prompts = d.compile_plan(self.plan, pages)
        self.assertIn('teal', prompts['4']['palette'])
        for key in ('2', '3'):
            self.assertNotIn('teal', prompts[key]['palette'])
        pages['5'] = deepcopy(self.page)
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.compile_plan(self.plan, pages)
        pages['5']['frames'][0]['objects'][0]['change'] = 'seen putting the shirt on'
        self.assertIn('teal', d.compile_plan(self.plan, pages)['5']['palette'])

    def test_detached_garment_has_a_place_but_is_not_worn(self):
        separate = deepcopy(self.page)
        obj = separate['frames'][0]['objects'][0]
        obj.update(state='detached', at='on the rail', evidence='folded on the rail')
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.compile_plan(self.plan, {'01': self.page, '02': separate})
        obj['change'] = 'put aside'
        output, states = d.render(self.plan, separate)
        self.assertIn('teal shirt only on the rail', output['palette'])
        self.assertIn('shirt off the body, only on the rail', output['story'])
        self.assertNotIn('Kai', output['palette'] + output['story'])
        self.assertEqual('hero', output['objects'][0]['owner'])
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, self.page, states)
        del obj['change']
        obj['state'] = 'removed'
        separate['review']['garment'] = 'none'
        self.assertNotIn('teal', d.render(self.plan, separate, states)[0]['palette'])

    def test_generic_visibility_cannot_bypass_clothing_state(self):
        for state in ('visible', 'partial'):
            self.frame['objects'][0]['state'] = state
            with self.assertRaisesRegex(ValueError, 'on or off'):
                d.render(self.plan, self.page)

    def test_incomplete_or_impossible_assignments(self):
        for change in (dict(ref='wrong'), dict(at=''), dict(evidence=''), dict(state='raised')):
            broken = deepcopy(self.page)
            broken['frames'][0]['objects'][1].update(change)
            with self.assertRaises(ValueError):
                d.render(self.plan, broken)
        self.page['frames'].append(deepcopy(self.frame))
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            d.render(self.plan, self.page)

    def test_no_silent_truncation(self):
        self.page['scene'] = 'x'*1024
        with self.assertRaisesRegex(ValueError, 'Truncation'):
            d.render(self.plan, self.page)

    def test_prepare_compile_and_use_frozen_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root/'input'/'series'/'17-book'
            folder.mkdir(parents=True)
            file = folder/'09.png'
            Image.new('L', (600, 800), 28).save(file)
            work = root/'Logs'/'study'
            draft = work/'directions'/'17'
            with patch.object(d, 'ROOT', root):
                self.assertEqual(d.make_brief(folder, draft, ['09']), 1)
            raw = draft/'draft.json'
            data = json.loads(raw.read_bytes())
            with self.assertRaises(ValueError):
                d.compile_draft(root, raw, draft/'notready.json')
            data['pages']['09'] = self.page
            data['plan'] = self.plan
            raw.write_text(json.dumps(data), encoding='utf8')
            self.assertEqual(d.compile_draft(root, raw, draft/'directions.json'), 1)
            notes = dict(label='Example', overview='Example', cast={'A': ['Kai', 'hair', 'blue', 'Blue.']},
                         places={'p': ['Inside', 'white', 'Room.']},
                         pages=[['p', 'A', 'Scene', 'Two', 'Plan', 'Uncertain', 'Untouched.']])
            d.save(work/'analysis-input.json', {'17': notes})
            d.save(work/'protocol.json', {})
            dest = root/'Result'/'demo'
            book.compile_study(root, folder.parent, work, dest)
            record = json.loads((dest/'17/Analysis/Pages/09.json').read_bytes())
            self.assertIn("Kai's shirt teal", record['prompts']['C']['text'])
            self.assertNotIn('unseen', record['prompts']['C']['text'])
            self.assertEqual(record['sha256'], record['direction']['source']['sha256'])
            Image.new('L', (600, 800), 80).save(file)
            with self.assertRaises(ValueError):
                d.compile_draft(root, raw, draft/'new.json')


if __name__ == '__main__':
    unittest.main()
