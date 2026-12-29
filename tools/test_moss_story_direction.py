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
            'shirt': dict(owner='hero', kind='garment', name='shirt', tone='teal', zone='upper'),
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
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.compile_plan(self.plan, pages)
        pages['5']['frames'][0]['objects'][0]['return_basis'] = 'story'
        self.assertIn('teal', d.compile_plan(self.plan, pages)['5']['palette'])

    def test_detached_garment_has_a_place_but_is_not_worn(self):
        separate = deepcopy(self.page)
        obj = separate['frames'][0]['objects'][0]
        obj.update(state='detached', at='on the rail', evidence='folded on the rail')
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.compile_plan(self.plan, {'01': self.page, '02': separate}, version=d.LEGACY)
        d.compile_plan(self.plan, {'01': self.page, '02': separate})
        output, states = d.render(self.plan, separate)
        self.assertIn('teal shirt only on the rail', output['palette'])
        self.assertIn('shirt off the body, only on the rail', output['story'])
        self.assertNotIn('Kai', output['palette'] + output['story'])
        self.assertEqual('hero', output['objects'][0]['owner'])
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, self.page, states)
        obj['state'] = 'removed'
        separate['review']['garment'] = 'none'
        self.assertNotIn('teal', d.render(self.plan, separate, states)[0]['palette'])

    def test_frozen_plan_v1_does_not_require_new_fields_or_change_text(self):
        del self.plan['swatches']['shirt']['zone']
        original, _ = d.render(self.plan, self.page, version=d.LEGACY)
        self.assertEqual(original['version'], 'panel-plan/1')
        self.assertEqual(original['palette'], "Kai's shirt teal. Ren's hand warm peach. "
                         "rail oak. droplets clear. Preserve ink and text.")
        self.assertNotIn('tone_source', original['objects'][0])
        with self.assertRaisesRegex(ValueError, 'upper'):
            d.render(self.plan, self.page)

    def exposed(self, zone='upper'):
        self.plan['swatches']['skin'] = dict(owner='hero', kind='body', name='skin', tone='warm')
        page = deepcopy(self.page)
        page['frames'][0]['objects'][0] = dict(ref='skin', state='visible', bare=zone,
                                               evidence='continuous contour', at='above waist')
        page['review']['garment'] = 'none'
        return page

    def test_new_garment_id_cannot_bypass_bare_zone_even_on_same_page(self):
        page = self.exposed()
        self.plan['swatches']['vest'] = dict(self.plan['swatches']['shirt'], name='vest')
        later = deepcopy(self.frame)
        later.update(id='P2', where='Left')
        later['objects'][0]['ref'] = 'vest'
        page['frames'].append(later)
        page['review']['garment'] = 'visible'
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, page)
        later['objects'][0].update(return_basis='visual', change='collar and two shoulder seams')
        result, states = d.render(self.plan, page)
        self.assertIn("Left, Kai's vest teal.", result['palette'])
        self.assertIn("Kai's skin bare above waist", result['story'])
        self.assertNotIn(('main', 'hero', 'upper'), states)

    def test_zone_memory_is_per_character_timeline_and_body_area(self):
        _, state = d.render(self.plan, self.exposed('lower'))
        _, state = d.render(self.plan, self.page, state)
        self.plan['swatches']['trousers'] = dict(owner='hero', name='trousers', tone='navy',
                                                kind='garment', zone='lower')
        self.frame['objects'][0].update(ref='trousers', at='below waist')
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, self.page, state)
        self.frame['timeline'] = 'memory'
        _, state = d.render(self.plan, self.page, state)
        self.frame['timeline'] = 'main'
        self.plan['swatches']['extra'] = dict(self.plan['swatches']['trousers'], owner='other')
        self.frame['objects'][0]['ref'] = 'extra'
        _, state = d.render(self.plan, self.page, state)
        self.frame['objects'][0]['ref'] = 'trousers'
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, self.page, state)

    def test_accessory_and_hidden_panels_do_not_reset_exposure(self):
        _, state = d.render(self.plan, self.exposed('both'))
        self.plan['swatches']['mask'] = dict(self.plan['swatches']['shirt'], name='mask', zone='accessory')
        accessory = deepcopy(self.page)
        accessory['frames'][0]['objects'][0]['ref'] = 'mask'
        _, state = d.render(self.plan, accessory, state)
        for status in ('unknown', 'occluded', 'offscreen'):
            hidden = deepcopy(self.page)
            hidden['frames'][0]['objects'][0]['state'] = status
            hidden['review']['garment'] = 'uncertain'
            text, state = d.render(self.plan, hidden, state)
            self.assertNotIn('shirt', text['palette'] + text['story'])
        self.assertEqual(state['main', 'hero', 'lower'], 'bare')
        with self.assertRaisesRegex(ValueError, 'transition'):
            d.render(self.plan, self.page, state)

    def test_conflicting_clothes_and_bare_zone_rejected_in_any_order(self):
        page = self.exposed()
        page['review']['garment'] = 'visible'
        items = page['frames'][0]['objects']
        items.append(self.frame['objects'][0])
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'same panel'):
                d.render(self.plan, page)
            items.reverse()

    def test_wardrobe_rule_is_one_way_and_respects_layers(self):
        _, state = d.render(self.plan, self.page)
        removed = deepcopy(self.page)
        removed['review']['garment'] = 'none'
        removed['frames'][0]['objects'][0]['state'] = 'removed'
        _, state = d.render(self.plan, removed, state)
        self.assertNotIn(('main', 'hero', 'upper'), state)
        self.plan['swatches']['inner'] = dict(self.plan['swatches']['shirt'], name='undershirt')
        self.frame['objects'][0]['ref'] = 'inner'
        text, _ = d.render(self.plan, self.page, state)
        self.assertIn('undershirt', text['palette'])

    def test_mask_and_visible_feature_need_separate_boundaries(self):
        self.plan['swatches']['shirt'].update(name='mask', zone='accessory')
        self.plan['swatches']['hand'].update(name='nose', owner='hero')
        self.frame['objects'][1].update(shape='rounded tip', at='in the opening', boundary_with='shirt')
        text, _ = d.render(self.plan, self.page)
        self.assertIn("Kai's nose warm peach", text['palette'])
        self.assertIn("rounded tip, in the opening, distinct from the mask", text['story'])
        self.frame['objects'][-1]['state'] = ' offscreen '
        for ref in ('hand', 'private', 'unknown'):
            self.frame['objects'][1]['boundary_with'] = ref
            with self.assertRaisesRegex(ValueError, 'second visible'):
                d.render(self.plan, self.page)

    def test_repeated_tones_follow_the_matching_owner_and_cover_evidence(self):
        hair = self.plan['swatches']['hand']
        hair.update(name='hair', tone='chestnut',
                    cover=dict(owner='other', where='cover, left', evidence='matching fringe and scar'))
        earlier = deepcopy(self.frame)
        earlier.update(id='P2', where='Inset', timeline='past')
        self.page['frames'].append(earlier)
        text, _ = d.render(self.plan, self.page)
        self.assertEqual(text['story'].count("Ren's hair chestnut"), 2)
        self.assertEqual(text['objects'][1]['tone_source']['type'], 'cover')
        self.assertEqual(text['objects'][0]['tone_source']['type'], 'proposed')
        self.assertNotIn('matching fringe', text['story'] + text['palette'])
        hair['cover']['owner'] = 'hero'
        with self.assertRaisesRegex(ValueError, 'matching character'):
            d.render(self.plan, self.page)

    def test_ornament_and_attachment_have_their_own_materials(self):
        self.plan['swatches']['loop'] = dict(owner='other', kind='prop', name='loop', tone='red')
        self.plan['swatches']['charm'] = dict(owner='other', kind='prop', name='charm', tone='brass')
        self.frame['objects'][1].update(shape='curved', at='above the loop', boundary_with='loop')
        self.frame['objects'].extend([
            dict(ref='loop', state='visible', at='around the wrist', evidence='band edge'),
            dict(ref='charm', state='visible', at='hanging below the loop', evidence='metal rim',
                 boundary_with='loop')])
        text, _ = d.render(self.plan, self.page)
        for material in ('hand warm peach', 'loop red', 'charm brass'):
            self.assertIn(material, text['palette'])
        self.assertIn('curved, above the loop', text['story'])
        self.assertIn('hanging below the loop', text['story'])

    def test_no_bare_state_from_occlusion_and_no_outfit_for_unassigned_extra(self):
        hidden = self.exposed()
        hidden['frames'][0]['objects'][0]['state'] = 'occluded'
        with self.assertRaisesRegex(ValueError, 'visible body'):
            d.render(self.plan, hidden)
        self.plan['swatches']['shirt']['owner'] = 'scene'
        with self.assertRaisesRegex(ValueError, 'character ID'):
            d.render(self.plan, self.page)

    def test_instructions_include_a_valid_draft_example(self):
        sample = d.BRIEF.read_text('utf8').split('```json', 1)[1].split('```', 1)[0]
        data = json.loads(sample)
        page = d.compile_plan(data['plan'], data['pages'])['01']
        self.assertEqual(page['version'], d.VERSION)
        self.assertNotIn('coat', page['palette'] + page['story'])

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
