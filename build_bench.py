import time,sys
from pathlib import Path
start=time.perf_counter()
sys.path.insert(0,str(Path.cwd()))
import main, torch
dest=Path(sys.argv[1]).resolve()
def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()
class Timer:
    perf_counter=staticmethod(clock)
main.time=Timer
original=main.build
def timed(*args):
    a=clock()
    original(*args)
    b=clock()
    idx=dest/'index'
    main.save(dest/'build.json',dict(build_s=b-a,process_to_index_s=b-start,
        frames=len(main.read(idx/'meta.json')['frames']),bytes=sum(f.stat().st_size for f in idx.rglob('*') if f.is_file()),
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',torch=torch.__version__,fps=2,pad=False))
main.build=timed
sys.argv=['main.py','index','--videos',sys.argv[2],'--out',str(dest/'index')]
main.main()
