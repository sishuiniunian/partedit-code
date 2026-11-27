"""Bootstrap only the framework bundled with this independent project."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / 'vendor/DiffSynth-Studio'


def configure():
    for path in (ROOT, FRAMEWORK, ROOT / 'training'):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    os.environ['DIFFSYNTH_SKIP_DOWNLOAD'] = 'true'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    return FRAMEWORK


def configure_models():
    from common.paths import resource_paths
    root = resource_paths()['models']
    required = [
        'black-forest-labs/FLUX.1-Fill-dev/flux1-fill-dev.safetensors',
        'black-forest-labs/FLUX.1-dev/ae.safetensors',
        'black-forest-labs/FLUX.1-dev/text_encoder/model.safetensors',
        'black-forest-labs/FLUX.1-dev/text_encoder_2/model-00001-of-00002.safetensors',
        'black-forest-labs/FLUX.1-dev/text_encoder_2/model-00002-of-00002.safetensors',
        'black-forest-labs/FLUX.1-dev/tokenizer/vocab.json',
        'black-forest-labs/FLUX.1-dev/tokenizer/merges.txt',
        'black-forest-labs/FLUX.1-dev/tokenizer/tokenizer_config.json',
        'black-forest-labs/FLUX.1-dev/tokenizer_2/tokenizer.json',
        'black-forest-labs/FLUX.1-dev/tokenizer_2/tokenizer_config.json',
        'black-forest-labs/FLUX.1-dev/tokenizer_2/spiece.model',
    ]
    missing = [name for name in required if not (root/name).is_file()]
    if missing:
        raise FileNotFoundError(f'Model root {root}; missing files: {missing}')
    os.environ['DIFFSYNTH_MODEL_BASE_PATH'] = str(root)
    return root
