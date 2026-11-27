"""Migration integrity checks; no Torch, GPU or network required."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.paths import resource_paths, resolve_under


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


converter = load('convert_manifests')
bundle = load('bundle_resources')


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'old'
        (self.source/'data/3Ddata/images').mkdir(parents=True)
        (self.source/'data/gt_masks').mkdir()
        for number, split in enumerate(('train', 'val', 'test')):
            sid = f'{number:05d}'
            names = {k: f'images/{sid}_{suffix}.png' for k, suffix in
                     [('image','image'), ('edit_image','edit_image'), ('mask','mask')]}
            for name in names.values():
                (self.source/'data/3Ddata'/name).write_bytes(name.encode())
            original = {**names, 'color':'#123456', 'part':'leg', 'source':f'square__chair_{number}__pair_01'}
            row = {'image':names['edit_image'], 'flux_fill_image':names['image'],
                   'flux_fill_mask':names['mask'], 'prompt':'Recolor to #123456'}
            (self.source/'data/3Ddata'/f'{split}.jsonl').write_text(json.dumps(original)+'\n')
            (self.source/'data'/f'{split}_en.jsonl').write_text(json.dumps(row)+'\n')
            if split == 'test':
                (self.source/'data/gt_masks'/f'{sid}.png').write_bytes(b'exact-mask')

    def converted(self):
        output = self.root/'converted'
        report, plan = converter.convert(self.source, output)
        return output, report, plan

    def packed(self):
        converted, _, _ = self.converted()
        return bundle.pack(converted/'bundle_sources.local.json', self.root/'packed', 1024)

    def test_explicit_paths_and_escape_rejection(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError): resource_paths()
        self.assertEqual(resource_paths(self.root)['models'], self.root/'models')
        for name in ('../bad', '/abs', 'a/../b', 'a\\b', './a'):
            with self.assertRaises(ValueError): resolve_under(self.root, name)
        (self.root/'link').symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(ValueError): resolve_under(self.root/'link', '../../outside')

    def test_relative_records_and_nullable_masks(self):
        output, report, _ = self.converted()
        train = json.loads((output/'manifests/train.jsonl').read_text())
        test = json.loads((output/'manifests/test.jsonl').read_text())
        self.assertIsNone(train['exact_mask'])
        self.assertEqual(test['exact_mask'], 'exact_masks/00002.png')
        self.assertEqual(test['target_rgb'], [18,52,86])
        self.assertEqual(report['splits']['test']['exact_masks'], 1)
        self.assertNotIn(str(self.source), (output/'manifests/test.jsonl').read_text())
        with self.assertRaises(ValueError): converter.convert(self.source, output)

    def test_missing_exact_mask_is_not_coarse_mask(self):
        (self.source/'data/gt_masks/00002.png').unlink()
        with self.assertRaisesRegex(ValueError, 'exact mask'):
            converter.convert(self.source, self.root/'converted')

    def test_missing_image_and_changed_color_fail(self):
        path=self.source/'data/train_en.jsonl'
        row=json.loads(path.read_text())
        row['prompt']='Recolor to #FFFFFF'
        path.write_text(json.dumps(row)+'\n')
        with self.assertRaisesRegex(ValueError,'color'):
            converter.convert(self.source,self.root/'converted')
        row['prompt']='Recolor to #123456'
        path.write_text(json.dumps(row)+'\n')
        (self.source/'data/3Ddata'/row['flux_fill_mask']).unlink()
        with self.assertRaises(FileNotFoundError):
            converter.convert(self.source,self.root/'converted')

    def test_roundtrip_after_moving_bundle(self):
        index=self.packed()
        moved=self.root/'downloaded'
        shutil.move(str(index.parent),moved)
        extracted=self.root/'resources/datasets/blender'
        verified=bundle.extract(moved/'bundle_index.json',extracted)
        self.assertGreater(len(verified['shards']),1)
        for split in ('train','val','test'):
            row=json.loads((extracted/'manifests'/f'{split}.jsonl').read_text())
            for key in ('source_image','target_image','coarse_mask','exact_mask'):
                if row[key]: self.assertTrue(resolve_under(extracted,row[key]).is_file())
        with self.assertRaises(ValueError): bundle.extract(moved/'bundle_index.json',extracted)

    def test_corrupt_shard_rejected(self):
        index=self.packed()
        shard=index.parent/json.loads(index.read_text())['shards'][0]['path']
        with shard.open('r+b') as f:
            byte=f.read(1); f.seek(0); f.write(bytes([byte[0]^1]))
        with self.assertRaisesRegex(ValueError,'checksum'): bundle.verify(index)

    def test_changed_source_rejected(self):
        output,_,plan=self.converted()
        Path(plan['files'][0]['source']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):
            bundle.pack(output/'bundle_sources.local.json',self.root/'packed',1024)

    def test_traversal_and_symlink_members_rejected(self):
        for name, kind in [('../escape',tarfile.REGTYPE),('link',tarfile.SYMTYPE)]:
            with self.subTest(name=name):
                archive=self.root/'bad.tar'
                info=tarfile.TarInfo(name)
                info.type=kind
                info.size=1 if kind==tarfile.REGTYPE else 0
                info.linkname='/outside' if kind==tarfile.SYMTYPE else ''
                with tarfile.open(archive,'w') as f:
                    f.addfile(info,io.BytesIO(b'x') if info.size else None)
                index={'schema_version':1,'kind':'tar_resource_bundle','shards':[
                    {'path':'bad.tar','bytes':archive.stat().st_size,'sha256':bundle.digest(archive),
                     'files':[{'path':name,'bytes':info.size,'sha256':hashlib.sha256(b'x').hexdigest()}]}]}
                path=self.root/'index.json'
                path.write_text(json.dumps(index))
                with self.assertRaises(ValueError): bundle.extract(path,self.root/'extracted')
                self.assertFalse((self.root/'extracted').exists())


if __name__ == '__main__':
    unittest.main()
