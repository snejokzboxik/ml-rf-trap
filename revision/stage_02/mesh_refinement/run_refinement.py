"""Launch from repository root with the Stage 2 Python interpreter on Windows.
python run_refinement.py <937|8395> <0.00625|0.003125> [output directory]
Each invocation runs one case in a fresh subprocess with memory monitoring.
"""
from pathlib import Path
import os,sys,ctypes as ct,json,sqlite3,csv,time,subprocess,hashlib
import psutil
for k in ('OMP','OPENBLAS','MKL','NUMEXPR','VECLIB_MAXIMUM','BLIS'):
    os.environ[k+'_NUM_THREADS']='1'
sid=int(sys.argv[1])
h=float(sys.argv[2])
assert sid in (937,8395) and h in (.00625,.003125)
folder=Path(sys.argv[3] if len(sys.argv)>3 else 'local_outputs/mesh_runs').resolve()
folder.mkdir(exist_ok=True,parents=True)
base=Path('revision/stage_02').resolve()
sys.path[:0]=[str(base/'scripts'),str(Path('src').resolve())]
dbfile=base/'checkpoints/stage02.sqlite'
label=f'{sid}_{h}'
def file(key):
    return folder/(label+'_'+key)
def write(key,x):
    tmp=file(key+'.tmp')
    tmp.write_text(json.dumps(x,indent=2))
    tmp.replace(file(key))
def mem():
    a=(ct.c_ulonglong*8)()
    a[0]=64
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(a)):raise OSError()
    return [round(a[i]/2**20,2) for i in [1,2,3,4]]

def run():
    import worker, fem_core as fc, numpy as np
    worker.init_worker()
    db=sqlite3.connect(dbfile.as_uri()+'?immutable=1',uri=True)
    records=db.execute("select mesh_mm,payload_json from tasks where experiment_id in ('exp_b_mesh_conv','exp_c_fine_mesh') and config_id=? order by mesh_mm",(str(sid),)).fetchall()
    db.close()
    assert [r[0] for r in records]==[.0125,.025,.05,.1]
    with (base/'configs/exp_a_selected_200.csv').open() as f:
        row=next(d for d in csv.DictReader(f) if int(d['sample_id'])==sid)
    F=[[float(row[f'f{i}_d{axis}_m']) for axis in 'xy'] for i in range(1,5)]
    for _,p in records:
        assert json.loads(p)['fem_displacements_m']==F
    payload=json.loads(records[0][1])
    assert payload==dict(task_type='fem_eval',fem_displacements_m=F,solver_mode='amg_cg',compute_in_phase=True,compute_opposite_phase=False,extract_hessians=False)
    write('input.json',dict(sample_id=sid,h_mm=h,payload=payload,sqlite_sha256=hashlib.sha256(dbfile.read_bytes()).hexdigest()))
    mesh_fn=fc.generate_stage2_mesh
    def measured(*a,**kw):
        print('mesh generation',flush=True)
        tm=mesh_fn(*a,**kw)
        xy,tri=tm.mesh.p,tm.mesh.t
        print('nodes',xy.shape[1],'triangles',tri.shape[1],flush=True)
        n=0
        total=ss=0.
        samples=[]
        for start in range(0,tri.shape[1],50000):
            v=xy[:,tri[:,start:start+50000]]
            central=(v.mean(axis=1)**2).sum(axis=0)<.008**2
            edge=np.sqrt(((v-np.roll(v,1,axis=1))**2).sum(axis=0))[:,central]*1e3
            total+=edge.sum();ss+=(edge**2).sum();n+=edge.size
            samples.append(edge.ravel()[::101].copy())
        write('mesh.json',dict(nodes=xy.shape[1],triangles=tri.shape[1],central_edge_occurrences=n,mean_mm=total/n,rms_mm=(ss/n)**.5,sampled_p05_p50_p95_mm=np.percentile(np.concatenate(samples),[5,50,95]).tolist()))
        print('assembly',flush=True)
        return tm
    fc.generate_stage2_mesh=measured
    # One drive only. Release disposable linear algebra buffers after the
    # original solver has finished computing both the field and the residual.
    # No change to numerical operations, interpolation or minimum selection.
    solve=fc.ReusableLinearSystem.solve_for_potentials
    def solve_once(system,*args,**kwargs):
        solved=solve(system,*args,**kwargs)
        print('solved; relative residual',solved[1],flush=True)
        for key in ('basis','stiffness','k_ff','k_fd','_amg','_lu'):
            setattr(system,key,None)
        import gc
        gc.collect()
        return solved
    fc.ReusableLinearSystem.solve_for_potentials=solve_once
    for name in ('prepare_reusable_system','run_robust_minima_fast'):
        def timed(*args,_f=getattr(fc,name),**kw):
            print(_f.__name__,'started',flush=True)
            data=_f(*args,**kw)
            print(_f.__name__,'finished',flush=True)
            return data
        setattr(fc,name,timed)
    result=worker.execute_task(dict(task_key=label,payload=payload,mesh_mm=h))
    write('result.json',result)
    print(result,flush=True)
    assert result['ok'] and result['result']['status']=='accepted'
if __name__=='__main__':
    if len(sys.argv)>4 and sys.argv[4]=='worker':
        run()
        # This isolated process has no remaining tasks. The JSON is closed
        # and atomically renamed. Avoid paging the triangulation back in
        # solely to run its destructor.
        sys.stdout.flush()
        os._exit(0)
    else:
        if file('result.json').exists():raise SystemExit('Result already exists')
        with file('monitor.csv').open('x',newline='') as f:
            log=csv.writer(f)
            log.writerow(['elapsed_s','rss_MiB','private_MiB','total_RAM_MiB','avail_RAM_MiB','commit_limit_MiB','avail_commit_MiB'])
            t=time.monotonic()
            proc=subprocess.Popen([sys.executable,'-u',__file__,str(sid),str(h),str(folder),'worker'])
            p=psutil.Process(proc.pid)
            try:
                while proc.poll() is None:
                    try:
                        children=p.children(recursive=True)
                        info=max([p.memory_info()]+[child.memory_info() for child in children],key=lambda x:x.private)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        if proc.poll() is not None:break
                        children=[]
                        try:info=p.memory_info()
                        except psutil.NoSuchProcess:break
                    m=mem()
                    log.writerow([round(time.monotonic()-t,2),round(info.rss/2**20,1),round(info.private/2**20,1),*m])
                    f.flush()
                    if m[3]<2048:
                        print('Stopping this worker: <2 GiB of system commit remaining',flush=True)
                        for child in reversed(children):
                            if child.is_running():child.kill()
                        proc.kill()
                        break
                    time.sleep(2)
            finally:
                if proc.poll() is None and sys.exc_info()[0]:proc.kill()
                code=proc.wait()
            sys.exit(code)
