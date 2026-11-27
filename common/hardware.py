"""Read-only Linux RAM snapshot, including a finite container memory limit."""
import os
from pathlib import Path


def host_memory():
    values={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,raw=line.split(':',1)
        if key in ('MemTotal','MemAvailable'):
            values[key]=int(raw.split()[0])*1024
    available=values['MemAvailable']
    result={'total_gib':values['MemTotal']/1024**3,'available_gib':available/1024**3,
            'logical_cpus':os.cpu_count(),'cgroup_limit_gib':None,'cgroup_remaining_gib':None,
            'scope':'current host/container snapshot; not a target-server guarantee'}
    try:
        raw=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if raw!='max':
            limit=int(raw);used=int(Path('/sys/fs/cgroup/memory.current').read_text().strip())
            result.update(cgroup_limit_gib=limit/1024**3,cgroup_remaining_gib=max(0,limit-used)/1024**3)
            available=min(available,max(0,limit-used))
    except (OSError,ValueError):
        pass
    result['effective_available_gib']=available/1024**3
    return result
