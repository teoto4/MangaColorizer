"""Synthetic archive fixtures. No project data, inference or model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_archive import Archive, digest, moss_native, paint, registration, work_size


def save(path, data):
    path.write_text(json.dumps(data), encoding='utf8')


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.page = self.root/'input/book/1.png'
        self.page.parent.mkdir(parents=True)
        self.gray = Image.linear_gradient('L').resize((320, 352))
        self.gray.save(self.page)
        self.logs = self.root/'Logs'
        self.old = self.logs/'experiments/group/1'
        self.m = self.old/'color-engine/moss'
        self.m.mkdir(parents=True)
        model = self.root/'Config/moss-probe.json'
        model.parent.mkdir()
        save(model, {})
        self.weights = dict(model=digest(model), worker='a'*64, vae='b'*64)

    def entry(self, path):
        return dict(file=path.relative_to(self.root).as_posix(), sha256=digest(path))

    def job(self, moss=True, flux=True):
        key = digest(self.page)
        cp = dict(page=key, generator='flux' if flux else 'moss')
        if flux:
            path = self.old/'color.png'
            Image.new('RGB', self.gray.size, 'red').save(path)
            cp['raw_sha256'] = digest(path)
        if moss:
            self.gray.save(self.m/'scan.png')
            Image.new('RGB', self.gray.size, 'blue').save(self.m/'raw.png')
            header = dict(manifest=self.weights['model'], source=digest(self.m/'scan.png'),
                          sha256=digest(self.m/'raw.png'), seed=7, layers=252,
                          steps=30, cfg=3, sampler='er_sde', memory=dict(loader='c'*64))
            save(self.m/'raw.json', header)
            receipt = dict(source=key, draft=header, weights=self.weights)
            save(self.m/'report.json', receipt)
            cp['moss'] = dict(receipt, report_sha256=digest(self.m/'report.json'))
        data = dict(source=str(self.page), source_hash=key, color_pass=cp,
                    color_generator=cp['generator'], personal_guidance=False, fast=False)
        save(self.old/'run.json', data)
        return data

    def native(self, folder, scan):
        folder.mkdir(parents=True)
        Image.new('RGB', self.gray.size, 'green').save(folder/'raw.png')
        save(folder/'native.json', dict(source=digest(scan), weights=self.weights,
             sha256=digest(folder/'raw.png'), size=self.gray.size, version=moss_native.VERSION,
             padded=moss_native.geometry(*self.gray.size)))

    def test_find_renamed_source_and_prefer_matching_native(self):
        self.job()
        other = self.page.with_name('renamed.png')
        self.page.rename(other)
        found = Archive(self.root).find(other)
        self.assertEqual(found['origin'], 'moss')
        self.assertEqual(found['flux'], self.entry(self.old/'color.png'))
        self.assertEqual(found['raw'], self.entry(self.m/'raw.png'))
        native = self.logs/'other-probe'
        self.native(native, self.m/'scan.png')
        archive = Archive(self.root)
        self.assertEqual(archive.find(other)['raw'], self.entry(native/'raw.png'))
        (native/'raw.png').write_bytes(b'broken')
        self.assertEqual(archive.find(other), found)
        self.assertFalse(archive.suspect(other))
        Image.new('L', self.gray.size, 80).save(self.page)
        self.assertEqual(archive.find(self.page), {})

    def test_changed_donors_block_only_the_unverified_layer(self):
        self.job()
        archive = Archive(self.root)
        (self.old/'color.png').write_bytes(b'broken')
        self.assertEqual(archive.suspect(self.page), {'flux'})
        self.assertEqual(set(archive.find(self.page)), {'raw', 'scan', 'origin'})
        (self.m/'report.json').write_bytes(b'{}')
        self.assertEqual(archive.find(self.page), {})
        self.assertEqual(archive.suspect(self.page), {'flux', 'raw'})

    def test_direct_without_flux_and_reject_wrong_scan(self):
        self.job(flux=False)
        archive = Archive(self.root)
        self.assertIn('raw', archive.find(self.page))
        self.assertFalse(archive.suspect(self.page))
        Image.new('L', self.gray.size, 33).save(self.m/'scan.png')
        self.assertEqual(archive.find(self.page), {})
        self.assertEqual(archive.suspect(self.page), {'raw'})

    def test_selection_rejects_matte_and_keeps_native(self):
        folder = self.logs/'sequence'
        page = folder/'1'
        (page/'flux').mkdir(parents=True)
        self.gray.save(page/'scan.png')
        scan = self.entry(page/'scan.png')
        save(folder/'selection.json', [dict(source=self.entry(self.page), scan=scan, folder='1',
                                             size=self.gray.size, grid=moss_native.geometry(*self.gray.size))])
        self.native(page/'native', page/'scan.png')
        path = page/'flux/paint.png'
        Image.new('RGB', self.gray.size, 'red').save(path)
        receipt = dict(self.entry(path), scan=scan['sha256'])
        save(page/'flux/flux.json', receipt)
        archive = Archive(self.root)
        self.assertEqual(archive.find(self.page)['flux'], self.entry(path))
        save(page/'flux/flux.json', dict(receipt, file='Logs/context/matte.png'))
        found = archive.find(self.page)
        self.assertEqual(found['origin'], 'native')
        self.assertNotIn('flux', found)
        self.assertEqual(archive.suspect(self.page), {'flux'})

    def test_combine_independent_jobs_only_for_identical_sources(self):
        direct = self.job(flux=False)
        self.old = self.logs/'another/2'
        self.old.mkdir(parents=True)
        self.job(moss=False)
        self.assertIn('raw', Archive(self.root).find(self.page))
        direct['source_hash'] = '0'*64
        save(self.m.parent.parent/'run.json', direct)
        self.assertEqual(set(Archive(self.root).find(self.page)), {'flux', 'origin'})

    def test_bad_selection_does_not_hide_following_records(self):
        self.job(moss=False)
        folder = self.logs/'batch'
        folder.mkdir()
        save(folder/'selection.json', [{}, dict(folder='../another', source=self.entry(self.page))])
        archive = Archive(self.root)
        self.assertIn('flux', archive.find(Path('input/book/1.png')))
        self.assertEqual(archive.suspect(Path('book/1.png')), {'raw'})
        with self.assertRaises(ValueError):
            archive.find(self.old/'color.png')

    def test_same_file_cannot_supply_two_models(self):
        job = self.job()
        (self.old/'color.png').write_bytes((self.m/'raw.png').read_bytes())
        job['color_pass']['raw_sha256'] = digest(self.old/'color.png')
        save(self.old/'run.json', job)
        archive = Archive(self.root)
        self.assertNotIn('flux', archive.find(self.page))
        self.assertEqual(archive.suspect(self.page), {'flux'})

    def test_large_page_reuses_verified_proxy_only(self):
        size = (1280, 1807)
        original = self.gray.resize(size)
        original.save(self.page)
        page = self.logs/'big/1'
        page.mkdir(parents=True)
        original.save(page/'scan.png')
        small = original.resize(work_size(size), Image.Resampling.LANCZOS)
        small.save(page/'proxy.png')
        row = dict(folder='1', size=size, source=self.entry(self.page),
                   scan=self.entry(page/'scan.png'), proxy=self.entry(page/'proxy.png'))
        save(page.parent/'selection.json', [row])
        fit = page/'fit'
        fit.mkdir()
        small.convert('RGB').save(fit/'raw.png')
        save(fit/'native.json', dict(source=row['proxy']['sha256'], weights=self.weights,
             sha256=digest(fit/'raw.png'), size=small.size, version=moss_native.VERSION,
             padded=moss_native.geometry(*small.size)))
        self.assertEqual(Archive(self.root).find(self.page)['origin'], 'fit')
        small.putpixel((0,0), 255)
        small.save(page/'proxy.png')
        fake = self.entry(page/'proxy.png')
        save(page.parent/'selection.json', [dict(row, proxy=fake)])
        archive = Archive(self.root)
        self.assertNotIn('raw', archive.find(self.page))
        self.assertEqual(archive.suspect(self.page), {'raw'})

    def test_flux_conditioning_has_full_grid_and_verified_crop(self):
        page=self.logs/'sequence/1'
        folder=page/'flux'
        folder.mkdir(parents=True)
        self.gray.save(page/'scan.png')
        source=self.gray.convert('RGB')
        source.save(folder/'source.png')
        source.save(folder/'paint.png')
        source.save(folder/'padded.png')
        (folder/'native.dgl').write_text('fixture')
        save(page.parent/'selection.json',[dict(folder='1',size=source.size,source=self.entry(self.page),
                                                scan=self.entry(page/'scan.png'))])
        receipt=dict(self.entry(folder/'paint.png'),scan=digest(page/'scan.png'),
                     params=dict(model='flux-2-klein-4b-Q8_0',grid='flux-native-dgl-2'),
                     padded=source.size,size=source.size,source=self.entry(folder/'source.png'),
                     uncropped=self.entry(folder/'padded.png'),graph=self.entry(folder/'native.dgl'),
                     shapes=dict(source_shape=[320,352,3,1],ref_shape=[20,22,128,1],target_shape=[20,22,128,1]))
        save(folder/'flux.json',receipt)
        self.assertIn('flux',Archive(self.root).find(self.page))
        receipt['shapes']['ref_shape'][0]=12
        save(folder/'flux.json',receipt)
        broken=Archive(self.root)
        self.assertEqual(broken.find(self.page),{})
        self.assertEqual(broken.suspect(self.page),{'flux'})

    def test_expanded_moss_crop_validated(self):
        self.job(moss=False)
        path=self.logs/'other/1'
        path.mkdir(parents=True)
        self.gray.save(path/'scan.png')
        save(path.parent/'selection.json',[dict(folder='1',size=self.gray.size,source=self.entry(self.page),
                                                scan=self.entry(path/'scan.png'))])
        self.native(path/'native',path/'scan.png')
        receipt=path/'native/native.json'
        data=json.loads(receipt.read_bytes())
        data['version']=moss_native.FULL_VERSION
        save(receipt,data)
        self.assertEqual(Archive(self.root).find(self.page)['origin'],'native')
        data['padded'][1]+=16
        save(receipt,data)
        self.assertNotIn('raw',Archive(self.root).find(self.page))

    def test_interrupted_chapter_needs_reference_metadata_and_paired_pixels(self):
        stage = self.old/'stages'
        stage.mkdir()
        gray = paint.read(self.page)
        size = paint.size(gray, 1024)
        ref = self.gray.resize(size, Image.Resampling.LANCZOS).convert('RGB')
        ref.save(stage/'source.png')
        meta = PngImagePlugin.PngInfo()
        meta.add_text('parameters', 'Seed: 42, Steps: 4, Sampler: Euler, Model: flux-2-klein-4b-Q8_0.gguf')
        ref.save(stage/'paint.png', pnginfo=meta)
        aligned, score = registration.align(gray, np.asarray(ref))
        Image.fromarray(aligned).save(self.old/'color.png')
        save(self.old/'run.json', dict(source_hash=digest(self.page), used_side=1024, fast=False,
             config=dict(seed=42, mode='chapter', long_side=1024), alignment=score, review_skipped='stop'))
        archive = Archive(self.root)
        self.assertEqual(archive.find(self.page)['flux'], self.entry(stage/'paint.png'))
        ref.putpixel((0, 0), (12, 45, 50))
        ref.save(self.old/'color.png')
        self.assertEqual(archive.find(self.page), {})
        self.assertEqual(archive.suspect(self.page), {'flux'})


if __name__ == '__main__':
    unittest.main()
