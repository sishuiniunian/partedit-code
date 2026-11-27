import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.bootstrap import configure, configure_models


class RuntimePathTests(unittest.TestCase):
    def test_bootstrap_uses_bundled_framework(self):
        with patch.dict(os.environ,{},clear=True):
            framework=configure()
            self.assertEqual(framework,ROOT/'vendor/DiffSynth-Studio')
            self.assertEqual(os.environ['DIFFSYNTH_SKIP_DOWNLOAD'],'true')
            self.assertEqual(os.environ['HF_HUB_OFFLINE'],'1')

    def test_model_root_cannot_fall_back_to_old_environment(self):
        with patch.dict(os.environ,{'PE_MODELS':'/old/models'},clear=True):
            with self.assertRaises(ValueError): configure_models()
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ,{'PART_EDIT_RESOURCES':temp},clear=True):
                with self.assertRaises(FileNotFoundError): configure_models()
