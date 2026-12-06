import fcntl,sys,time,traceback
from signal_forward import ROOT,atomic_json,run,json,torch

def main(rank):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    plan=json.loads((ROOT/'plan.json').read_bytes())
    ids=[r['id'] for r in plan];assert ids==list(range(1,501))
    ordered=plan if rank==0 else plan[1::2]+plan[0::2]
    locks=ROOT/'signal_locks';locks.mkdir(exist_ok=True)
    while True:
        pending=0;advanced=False
        for row in ordered:
            tag=f"sample_{row['id']:06d}";out=ROOT/'data'/tag/'record.json'
            if out.is_file():continue
            pending+=1
            if not (ROOT/'truth_sources'/tag/'meta.json').is_file():continue
            with (locks/(tag+'.lock')).open('a+') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if out.is_file():continue
                start=time.monotonic()
                try:run(row)
                except Exception:
                    print(tag,traceback.format_exc(),flush=True);raise
                print('published',tag,round(time.monotonic()-start,2),flush=True);advanced=True
        if pending==0:break
        if not advanced:time.sleep(4)
    atomic_json(ROOT/f'signal_gpu{rank}_complete.json',dict(rank=rank,count=len(plan)))
if __name__=='__main__':main(int(sys.argv[1]))
