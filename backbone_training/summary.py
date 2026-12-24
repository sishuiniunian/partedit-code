import csv,os,json
from pathlib import Path
root=Path(os.environ.get("ROOT",Path.home()/"partedit_base_runs"))
records=[]
for fn in sorted(root.glob('*/*/*/*/summary.csv')):
    cfg=json.loads((fn.parents[1]/'config.json').read_text())
    with fn.open() as f:
        records.append(dict(run=str(fn.parents[1].relative_to(root)),**cfg,**next(csv.DictReader(f))))
if records:
    dest=root/'all_metrics.csv'
    with dest.with_suffix('.tmp').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)
    dest.with_suffix('.tmp').replace(dest)
    print(dest,'rows',len(records))
