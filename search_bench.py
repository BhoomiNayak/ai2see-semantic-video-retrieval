import time
start=time.perf_counter()
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import main,torch,search,numpy as np
dest=Path(sys.argv[1]).resolve()
queries=main.read(dest/'queries.json')
n=len(queries)
main.save(dest/'passes.json',queries*4)
ticks=[]
def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t=time.perf_counter()
    ticks.append(t)
    return t
search.perf_counter=clock
sys.argv=['main.py','search','--index',str(dest/'index'),'--queries',str(dest/'passes.json'),'--out',str(dest/'repeated.json')]
main.main()
answers=main.read(dest/'repeated.json')
assert len(ticks)==8*n and len(answers)==4*n
times=np.diff(np.array(ticks).reshape(-1,2),axis=1).reshape(4,n)*1000
warm=times[1:]
main.save(dest/'answers.json',answers[n:2*n])
report=main.read(dest/'build.json')
report.update(cold_to_ready_s=ticks[0]-start,cold_to_first_result_s=ticks[1]-start,
              warm_median_ms=float(np.median(warm)),warm_p95_ms=float(np.percentile(warm,95)),
              warm_n=warm.size, identical_passes=answers==answers[:n]*4,
              method='Fresh process from script entry through first result including imports, local model, index and built-in text warm-up. One complete unmeasured pass then three timed passes in input order. GPU synchronized before each timer read. Includes text encoding, ranking and evidence checks. Model and index resident. No query or result cache. OS caches not flushed. Build includes detection, CLIP image features, pose, color and writes, excludes CLIP load.',
              per_query_ms={q['id']:warm[:,i].tolist() for i,q in enumerate(queries)})
main.save(dest/'benchmarks.json',report)
print(report['warm_median_ms'],report['warm_p95_ms'])
