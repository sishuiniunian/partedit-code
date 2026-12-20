"""Append-only telemetry, including download/initialization gaps."""
import csv,datetime,os,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1])
parent=os.getppid()
fields='index,uuid,name,memory.total,memory.used,utilization.gpu,utilization.memory,temperature.gpu,power.draw'
with (root/'logs/gpus.csv').open('a',buffering=1) as f:
    if not f.tell():print('timestamp,'+fields,file=f)
    while os.getppid()==parent:
        try:
            stamp=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
            raw=subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True,timeout=8)
            for line in raw.splitlines():print(stamp+','+line,file=f)
        except Exception as exc:print('telemetry error',exc,flush=True)
        time.sleep(10)
