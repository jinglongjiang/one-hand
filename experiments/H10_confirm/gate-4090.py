import json, os, shutil
from pathlib import Path

load = os.getloadavg()[0]
mem = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
disk = shutil.disk_usage('/').free/2**30
print(json.dumps(dict(host='4090', load=load, mem=mem, root_gib=disk,
                      ok=load<=6.5 and mem>=8 and disk>=3.5)))
