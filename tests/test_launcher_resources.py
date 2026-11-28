import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from common.manifests import load_records
import launch
import pipeline
from prepare_resources import fetch_file, install_bundle, prepare
from bundle_resources import pack
from make_oracle import composite
import numpy as np


class LauncherResourceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.dataset=self.root/'resources/datasets/blender'
        self.dataset.mkdir(parents=True)
        (self.dataset/'manifests').mkdir()
        for name in ('source.png','coarse.png','target.png','exact.png'):(self.dataset/name).write_bytes(name.encode())
        self.row={'sample_id':'paco_custom_id','source_image':'source.png','coarse_mask':'coarse.png',
                  'target_image':'target.png','exact_mask':'exact.png','target_hex':'#123456',
                  'target_rgb':[18,52,86],'prompt':'Recolor to #123456'}
        for split in ('train','val','test'):
            (self.dataset/'manifests'/f'{split}.jsonl').write_text(json.dumps(self.row)+'\n')

    def test_inference_ignores_supervision_and_preserves_id(self):
        self.row.update(target_image='../forbidden',exact_mask='/not/input')
        path=self.dataset/'manifests/test.jsonl';path.write_text(json.dumps(self.row)+'\n')
        row=load_records(path,self.dataset,'infer')[0]
        self.assertIsNone(row['image']);self.assertNotIn('exact_mask',row)
        self.assertEqual(row['sample_id'],'paco_custom_id')
        with self.assertRaises(ValueError):load_records(path,self.dataset,'eval')

    def test_color_and_path_validation(self):
        path=self.dataset/'manifests/train.jsonl'
        self.row['target_rgb']=[0,0,0];path.write_text(json.dumps(self.row)+'\n')
        with self.assertRaises(ValueError):load_records(path,self.dataset,'train')
        self.row['target_rgb']=[18,52,86];self.row['source_image']='../escape'
        path.write_text(json.dumps(self.row)+'\n')
        with self.assertRaises(ValueError):load_records(path,self.dataset,'infer')

    def test_dry_run_does_not_write_or_expose_token(self):
        absent=self.root/'absent'
        with patch.dict(os.environ,{'HF_TOKEN':'TEST_SECRET_TOKEN'},clear=False):
            result=subprocess.run(['bash',str(ROOT/'run.sh'),'prepare','--resources',str(absent),'--dry-run'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertNotIn('TEST_SECRET_TOKEN',result.stdout)
        self.assertFalse(absent.exists())
        command=json.loads(result.stdout)['command']
        self.assertIn('HF_TOKEN',command)

    def test_gpu_mapping_and_invalid_cpu_train(self):
        args=launch.parser().parse_args(['plan','--resources',str(self.root/'resources'),'--gpus','0,2','--dry-run'])
        command=launch.docker_command(args)
        self.assertEqual(command[command.index('--gpus')+1],'"device=0,2"')
        self.assertEqual(command[command.index('--processes')+1],'2')
        args=launch.parser().parse_args(['train','--resources',str(self.root/'resources')])
        with self.assertRaises(ValueError):launch.docker_command(args)

    def test_plan_is_not_execution_and_budget_uses_world_size(self):
        args=argparse.Namespace(action='plan',task='train',resources=self.root/'resources',exp='exp07_sca_v1',
              split=None,limit=None,processes=2,checkpoint=None,predictions=None,no_lpips=False,
              run_id='plan_only',epochs=3,port=29501,use_gpu=False)
        report,out=pipeline.plan(args)
        self.assertFalse(report['execution_requested'])
        self.assertEqual(report['training_budget']['effective_global_batch'],2)
        self.assertEqual(report['training_budget']['optimizer_updates_estimate'],3)
        self.assertIn('--use_spatial_color_cond',report['command'])
        self.assertNotIn('--use_spatial_color_v2',report['command'])
        self.assertTrue((out/'inputs/fill.jsonl').is_file())
        with self.assertRaises(ValueError):pipeline.plan(args)

    def test_pinned_download_integrity_and_repeat(self):
        content=self.root/'remote';content.write_bytes(b'known content')
        sha=hashlib.sha256(content.read_bytes()).hexdigest()
        dest=self.root/'downloaded/item'
        calls=[]
        def fetch(**kwargs):calls.append(kwargs);return str(content)
        repo={'repo_id':'test/repo','repo_type':'model'}
        self.assertEqual(fetch_file(repo,'a'*40,'config.json',dest,sha,fetcher=fetch),'downloaded_and_verified')
        self.assertEqual(fetch_file(repo,'a'*40,'config.json',dest,sha,offline=True),'verified_existing')
        self.assertEqual(len(calls),1)
        dest.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'checksum'):fetch_file(repo,'a'*40,'config.json',dest,sha,offline=True)
        with self.assertRaises(ValueError):fetch_file(repo,'main','config.json',dest,sha)
        with self.assertRaises(FileNotFoundError):fetch_file(repo,'a'*40,'config.json',self.root/'missing',sha,offline=True)

    def test_bundle_install_repeat_and_tamper(self):
        source=self.root/'payload';source.write_bytes(b'hello')
        stat=source.stat()
        plan=self.root/'plan.json';plan.write_text(json.dumps({'schema_version':1,'kind':'local_pack_plan','subset':True,
            'files':[{'source':str(source),'path':'images/payload','bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}]}))
        index=pack(plan,self.root/'bundle',1024)
        out=self.root/'installed'
        self.assertEqual(install_bundle(index,out)['status'],'installed_and_verified')
        self.assertEqual(install_bundle(index,out)['status'],'verified_existing')
        (out/'images/payload').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'checksum'):install_bundle(index,out)

    def test_unpublished_hf_repo_fails_before_download(self):
        cfg = json.loads((ROOT/'configs/resources.json').read_text(encoding='utf-8'))
        cfg['dataset']['revision'] = None
        tmp_cfg = self.root / 'unpublished_resources.json'
        tmp_cfg.write_text(json.dumps(cfg), encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'not published/configured'):
            prepare(tmp_cfg,self.root/'empty','dataset')
        self.assertFalse((self.root/'empty').exists())

    def test_rgb_plan_has_no_color_adapter_and_does_not_render_images(self):
        args=argparse.Namespace(action='plan',task='train',resources=self.root/'resources',exp='exp01_rgb_precolor',
              split=None,limit=None,processes=8,checkpoint=None,predictions=None,no_lpips=False,
              run_id='rgb_plan',epochs=20,port=29501,use_gpu=True)
        report,out=pipeline.plan(args)
        self.assertNotIn('--use_spatial_color_cond',report['command'])
        self.assertEqual(report['training_budget']['effective_global_batch'],8)
        self.assertEqual(report['requested_world_size'],8)
        self.assertFalse(report['precolor']['generated'])
        self.assertFalse((out/'conditions').exists())

    def test_detached_execution_and_status_are_explicit(self):
        args=launch.parser().parse_args(['infer','--resources',str(self.root/'resources'),
                '--gpus','0','--detach','--container-name','part-edit-test','--dry-run'])
        command=launch.docker_command(args)
        self.assertIn('--detach',command);self.assertNotIn('--rm',command)
        status=launch.parser().parse_args(['status','--container','part-edit-test','--dry-run'])
        self.assertEqual(launch.docker_command(status),['docker','inspect','--format','{{json .State}}','part-edit-test'])

    def test_text_training_plan_uses_online_backend_and_two_learning_rates(self):
        args=argparse.Namespace(action='plan',task='train',resources=self.root/'resources',exp='exp02_text_lora',
              split=None,limit=None,processes=8,checkpoint=None,predictions=None,no_lpips=False,
              run_id='text_plan',epochs=20,port=29501,use_gpu=True)
        report,out=pipeline.plan(args)
        command=report['command']
        self.assertIn('training/text_train.py',command)
        self.assertEqual(command[command.index('--dit-lr')+1],'0.0001')
        self.assertEqual(command[command.index('--text-lr')+1],'5e-05')
        self.assertEqual(report['training_budget']['effective_global_batch'],8)
        self.assertEqual(report['text_embeddings'],'online_BF16_with_gradients')
        self.assertNotIn('--use_spatial_color_cond',command)

    def test_oracle_preserves_background_even_if_target_background_differs(self):
        source=np.full((4,4,3),10,dtype=np.uint8)
        target=np.full((4,4,3),200,dtype=np.uint8)
        mask=np.zeros((4,4),dtype=bool);mask[1:3,1:3]=True
        result=composite(source,target,mask)
        self.assertTrue(np.array_equal(result[mask],target[mask]))
        self.assertTrue(np.array_equal(result[~mask],source[~mask]))
        self.assertTrue(np.all(source==10))

    def test_oracle_rejects_misaligned_or_empty_masks(self):
        source=np.zeros((4,4,3),dtype=np.uint8)
        with self.assertRaises(ValueError):composite(source,source,np.ones((2,2),dtype=bool))
        with self.assertRaises(ValueError):composite(source,source,np.zeros((4,4),dtype=bool))


if __name__=='__main__':unittest.main()
