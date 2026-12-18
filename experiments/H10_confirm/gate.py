import os, sys, subprocess, json
from pathlib import Path
host = sys.argv[1]
load = os.getloadavg()[0]
mem = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
cap, floor = {'local': (11.5,6), 'school': (10.5,6), 'laptop': (4.5,3.5)}[host]
ok = load <= cap and mem >= floor
record = dict(host=host,load=load,mem=mem)
if host=='local':
    used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    ok &= used <= 9.5*1024
    record.update(gpu_mb=used)
else:
    root = '/home/poult/Jasper的文档/' if host=='school' else '/home/jasper/temp/'
    rss = count = 0
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if int(p.name)==os.getpid() or not os.readlink(p/'cwd').startswith(root): continue
            rss += int((p/'statm').read_text().split()[1])/262144
            if (p/'comm').read_text().strip().startswith(('python','pt_main')):
                st=(p/'stat').read_text().rsplit(')',1)[1].split()
                # Count active compute processes, excluding idle orchestration.
                elapsed=float(Path('/proc/uptime').read_text().split()[0])-int(st[19])/os.sysconf('SC_CLK_TCK')
                count += elapsed < 30 or (int(st[11])+int(st[12])) / os.sysconf('SC_CLK_TCK') > elapsed*.1
        except (FileNotFoundError, PermissionError, ProcessLookupError): pass
    record.update(compute=count,rss=rss)
    ok &= (count < 10 and rss+2 <= 20) if host=='school' else count < 2
print(json.dumps(dict(record,ok=ok)))
