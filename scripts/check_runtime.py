#!/usr/bin/env python3
"""Validate imports, bundled source and CPU module/metric checks without models."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.bootstrap import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    configure()
    import torch
    import torchvision
    import transformers
    import peft
    import accelerate
    import diffsynth
    if not Path(diffsynth.__file__).resolve().is_relative_to(ROOT/'vendor'):
        raise RuntimeError('Imported a framework outside the independent project')
    if args.require_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available inside this container')
        value = torch.ones(8, device='cuda').sum().item()
        if value != 8:
            raise RuntimeError('CUDA tensor calculation failed')
    results = []
    commands = [
        ['-m','unittest','discover','-s','tests','-v'],
        ['training/test_part_edit_modules.py'],
        ['training/train.py','--help'],
        ['training/text_train.py','--help'],
        ['evaluation/infer.py','--help'],
        ['evaluation/infer_text_lora.py','--help'],
        ['evaluation/evaluate.py','--help'],
        ['-c', 'import sys; sys.path.insert(0,"evaluation"); import metrics_core; print(metrics_core.tests())'],
    ]
    for command in commands:
        run = subprocess.run([sys.executable,*command], cwd=ROOT, capture_output=True, text=True)
        results.append({'command': command, 'exit_code': run.returncode,
                        'stdout_tail':run.stdout[-4000:], 'stderr_tail':run.stderr[-2000:]})
        if run.returncode:
            print(run.stdout, run.stderr, file=sys.stderr)
            raise RuntimeError(f'Runtime check failed: {command}')
        print('PASS', ' '.join(command), flush=True)
    locked = json.loads((ROOT/'provenance/dependency_snapshot.json').read_text())['packages']
    versions = {name:metadata.version(name) for name in locked}
    mismatches = {name:{'expected':version,'actual':versions[name]}
                  for name,version in locked.items() if versions[name] != version}
    if mismatches:
        raise RuntimeError(f'Dependency versions differ from snapshot: {mismatches}')
    report = {'status':'passed','python':sys.version,'torch':torch.__version__,
              'cuda_runtime':torch.version.cuda,'gpu_validated':args.require_gpu,
              'cuda_device_count':torch.cuda.device_count() if args.require_gpu else None,
              'framework_source':'vendor/DiffSynth-Studio/diffsynth',
              'packages':versions,'checks':results,
              'not_validated':['full FLUX model loading','real training','training resume',
                               'image editing quality','multi-GPU communication','24GiB memory budget']}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','python','torch','cuda_runtime','gpu_validated')},indent=2))


if __name__ == '__main__':
    main()
