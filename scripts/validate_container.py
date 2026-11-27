#!/usr/bin/env python3
"""Run model-free image checks without mounting the old code/environment."""
import argparse
import json
from pathlib import Path
import subprocess


def run(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {args}\n{result.stdout}\n{result.stderr}')
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='part-edit-experiments:stage3')
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--metric-weights', type=Path, required=True)
    args = parser.parse_args()
    report_dir = args.report_dir.resolve()
    if report_dir.exists():
        raise ValueError('Choose a new report directory')
    weights = args.metric_weights.resolve()
    for name in ('alexnet-owt-7be5be79.pth','lpips_alex_lin.pth'):
        if not (weights/name).is_file():
            raise FileNotFoundError(weights/name)
    report_dir.mkdir(parents=True)
    identity = run(['docker','image','inspect','--format','{{.Id}} {{.Size}}',args.image]).strip().split()
    build = json.loads(run(['docker','run','--rm','--network','none',args.image,
                            'cat','/opt/part-edit/build-validation.json']))
    if build['status'] != 'passed':
        raise RuntimeError('Image build validation did not pass')
    (report_dir/'build_runtime.local.json').write_text(json.dumps(build,ensure_ascii=False,indent=2)+'\n')
    gpu_log = run(['docker','run','--rm','--network','none','--gpus',f'device={args.gpu}',
                   '--mount',f'type=bind,src={report_dir},dst=/reports',args.image,
                   'python','scripts/check_runtime.py','--require-gpu','--output','/reports/gpu_runtime.local.json'])
    (report_dir/'gpu_check.local.log').write_text(gpu_log)
    gpu = json.loads((report_dir/'gpu_runtime.local.json').read_text())
    if gpu['status'] != 'passed' or not gpu['gpu_validated']:
        raise RuntimeError('GPU validation did not pass')
    metric_log = run(['docker','run','--rm','--network','none',
                      '--mount',f'type=bind,src={weights},dst=/resources/models/metrics,readonly',args.image,
                      'python','evaluation/test_metrics.py','--device','cpu'])
    (report_dir/'metric_check.local.log').write_text(metric_log)
    if 'ALL PASSED' not in metric_log:
        raise RuntimeError('Metric validation completion marker missing')
    report = {'status':'passed','image':args.image,'image_id':identity[0],'image_size_bytes':int(identity[1]),
              'build_runtime':'passed','gpu_tensor_and_runtime_checks':'passed',
              'lpips_metric_self_checks':'passed','network_during_validation':'none',
              'mounted_old_code_or_environment':False,
              'mounts':'writable validation report directory; read-only LPIPS weight directory only',
              'not_validated':gpu['not_validated']}
    (report_dir/'validation.local.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
