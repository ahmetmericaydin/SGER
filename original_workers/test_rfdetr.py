
import os, sys, json, time, random, traceback, hashlib, contextlib, io, math, shutil
from pathlib import Path
import numpy as np, torch
from PIL import Image
C=json.loads(sys.argv[1]); OUT=Path(C['out']); DATA=Path(C['data']); OUT.mkdir(parents=True,exist_ok=True)
NAMES=['AirPlane','Drone','Helicopter']; START=time.monotonic()
def require(v,msg):
    if not v: raise RuntimeError(msg)
def dump(p,x):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,default=str,allow_nan=False)); tmp.replace(p)
def save(p,x):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(x,tmp); tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def progress(epoch,ap,best):
    free,total=torch.cuda.mem_get_info(); elapsed=time.monotonic()-START
    print('DRONE_PROGRESS '+json.dumps({'model':C['name'],'epoch':epoch,'max_epoch':C['epochs'],'val_AP50_95':ap,'best':best,'elapsed_s':round(elapsed,1),'free_GiB':round(free/2**30,2)}),flush=True)
def rng(): return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch']); torch.cuda.set_rng_state_all(r['cuda'])
def seed():
    random.seed(C['seed']); np.random.seed(C['seed']); torch.manual_seed(C['seed']); torch.cuda.manual_seed_all(C['seed'])
def coco_metrics(split,preds):
    require(split=='valid','Test evaluation forbidden')
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        import subprocess
        pp=OUT/'validation_eval_input.json'; dump(pp,preds)
        target=OUT/'validation_eval_output.json'
        errors=[]
        for py in C['eval_pythons']:
            if not Path(py).is_file():continue
            try:
                subprocess.run([py,C['eval_script'],str(DATA/'valid/_annotations.coco.json'),str(pp),str(target)],check=True)
                return json.loads(target.read_text())
            except Exception as ex:errors.append(str(ex))
        raise RuntimeError('No usable pycocotools evaluator: '+str(errors))
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(str(DATA/split/'_annotations.coco.json'))
        if preds: dt=gt.loadRes(preds)
        else:
            dt=COCO(); dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]}; dt.createIndex()
        ev=COCOeval(gt,dt,'bbox'); ev.params.maxDets=[1,10,100]; ev.params.catIds=[0,1,2]; ev.evaluate(); ev.accumulate(); ev.summarize()
    keys=['AP50_95','AP50','AP75','APs','APm','APl','AR1','AR10','AR100','ARs','ARm','ARl']; result={k:(float(v*100) if v>=0 else None) for k,v in zip(keys,ev.stats)}
    p=ev.eval['precision']; result['per_class_AP']={name:float(x[x>-1].mean()*100) if (x>-1).any() else None for i,name in enumerate(NAMES) for x in [p[:,:,i,0,2]]}; result['predictions']=len(preds); return result
def rows_for(image_id,boxes,scores,labels):
    rows=[]
    for j in np.argsort(-np.asarray(scores),kind='stable'):
        sc=float(scores[j]); label=int(labels[j]); x1,y1,x2,y2=map(float,boxes[j]); require(0<=label<3,'Invalid class mapping')
        if sc<0.001: continue
        require(all(math.isfinite(v) for v in [sc,x1,y1,x2,y2]),'Nonfinite prediction')
        if x2>x1 and y2>y1: rows.append(dict(image_id=int(image_id),category_id=label,bbox=[x1,y1,x2-x1,y2-y1],score=sc))
        if len(rows)==100: break
    return rows
def finalize(val,best,resume,params,extra):
    require(val['AP50_95'] is not None and math.isfinite(val['AP50_95']),'Invalid validation AP')
    result={'model':C['name'],'status':'COMPLETE','seed':C['seed'],'validation':val,'Params':params,'best_checkpoint':str(best),'best_sha256':sha(best),'resume_checkpoint':str(resume),'resume_sha256':sha(resume),'identity':C['identity'],'backend_identity_sha256':sha(OUT/'identity.json'),'validation_predictions_sha256':sha(OUT/'valid_predictions.json'),'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)},**extra}
    dump(OUT/'result.json',result); print('DRONE_COMPLETE '+json.dumps(result),flush=True)
require(torch.cuda.is_available(),'CUDA unavailable in backend environment')
seed()
# Runs only after parent freeze; does not train or tune. Reuses 05 inference recipes.
import subprocess, time, importlib.metadata as md
lock=Path(C['lock']);require(sha(lock)==C['lock_sha256'],'Protocol lock altered')
frozen=json.loads(lock.read_text());require(C['key'] in frozen['checkpoints'] and frozen['checkpoints'][C['key']]['best_sha256']==C['best_sha256'],'Run not locked')
require(frozen['checkpoints'][C['key']]['geometry']==C['geometry'],'Geometry mismatch with lock')
require(C['backend']=='rf' and C['key']=='RF-DETR-S','RF repair scope violation')
am=Path(C['rf_amendment']);require(sha(am)==C['rf_amendment_sha256'],'RF amendment changed')
a=json.loads(am.read_text())
require(a['parent_lock_sha256']==C['lock_sha256'] and a['original_worker_sha256']==frozen['sources']['test.py'] and a['amended_worker_sha256']==sha(Path(__file__)) and a['checkpoint_sha256']==C['best_sha256'] and a['test_annotation_sha256']==C['test_ann_sha256'] and a['version']==C['version'],'RF amendment identity mismatch')
require(sha(C['checkpoint'])==C['best_sha256'],'Checkpoint changed')
require(sha(C['eval_script'])==frozen['sources']['eval.py'],'Evaluator source changed')
if C['backend']=='dfine':require(sha(C['yaml'])==frozen['checkpoints'][C['key']]['train_yaml_sha256'],'Locked train config changed')
require(sha(DATA/'test/_annotations.coco.json')==C['test_ann_sha256'],'Test annotation changed')
ann=json.loads((DATA/'test/_annotations.coco.json').read_text());expected={int(i['id']) for i in ann['images']};seen=set();preds=[]
ckpt=C['checkpoint'];backend=C['backend'];core=None
if backend=='dfine':
    repo=Path(C['repo']);sys.path.insert(0,str(repo));os.chdir(repo)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='956d1709314c2c6a4df6f34de232054578a7449f','D-FINE revision changed')
    if C['geometry']:
        from decoder_geometry import install as install_geometry
        require(sha(Path(__file__).parent/'decoder_geometry.py')==C['geometry_sha256'],'Geometry source changed')
        gc,restore_geometry,_,_=install_geometry('positive',C['epsilon'],lambda kind,**kw:None,torch)
    dist_utils.setup_distributed(seed=C['seed'])
    cfg=YAMLConfig(C['yaml'],resume=ckpt,tuning=None,output_dir=str(OUT),val_dataloader={'dataset':{'img_folder':str(DATA/'test'),'ann_file':str(DATA/'test/_annotations.coco.json')}})
    require(cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']==str(DATA/'test/_annotations.coco.json'),'Test loader override failed')
    solver=TASKS[cfg.yaml_cfg['task']](cfg);solver.eval()
    core=solver.ema.module if solver.ema else solver.model;core.eval();solver.postprocessor.eval()
    with torch.inference_mode():
        for samples,targets in solver.val_dataloader:
            sizes=torch.stack([t['orig_size'] for t in targets]).to(solver.device)
            result=solver.postprocessor(core(samples.to(solver.device)),sizes)
            require(len(result)==len(targets),'Missing result batch')
            for t,r in zip(targets,result):
                iid=int(t['image_id'].item());require(iid in expected and iid not in seen,'Image identity mismatch');seen.add(iid)
                preds.extend(rows_for(iid,r['boxes'].cpu().numpy(),r['scores'].cpu().numpy(),r['labels'].cpu().numpy()))
    if C['geometry']:require(gc['calls']>0,'Geometry inactive in test')
elif backend=='ultra':
    from ultralytics import YOLO,RTDETR,settings
    import ultralytics.utils.checks as checks
    if hasattr(checks,'AUTOINSTALL'):checks.AUTOINSTALL=False
    require(md.version('ultralytics')==C['version'],'Ultralytics version mismatch')
    model=(RTDETR if C['model']=='RT-DETR-L' else YOLO)(ckpt);require({int(k):v for k,v in model.names.items()}==dict(enumerate(NAMES)),'Class mismatch')
    mapping={i['file_name']:int(i['id']) for i in ann['images']}
    for r in model.predict(source=str(DATA/'test'),stream=True,imgsz=640,batch=8,device=0,conf=.001,iou=.7,max_det=100,verbose=False,save=False,half=False):
        iid=mapping[Path(r.path).name];require(iid not in seen,'Duplicate image');seen.add(iid);b=r.boxes
        if b is not None:preds.extend(rows_for(iid,b.xyxy.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy()))
    core=model.model.eval()
elif backend=='rf':
    def rf_foreground_indices(labels):
        keep=[]; counts=[0,0,0,0]
        for i,v in enumerate(labels):
            require(math.isfinite(float(v)) and float(v).is_integer() and 0<=int(v)<=3,'Unexpected RF label: '+str(v))
            j=int(v);counts[j]+=1
            if j<3:keep.append(i)
        return keep,counts
    from rfdetr import RFDETR
    require(md.version('rfdetr')==C['version'],'RF-DETR version mismatch')
    model=RFDETR.from_checkpoint(ckpt,trust_checkpoint=True,resolution=640)
    names=model.class_names;require(({int(k):v for k,v in names.items()} if isinstance(names,dict) else dict(enumerate(names)))==dict(enumerate(NAMES)),'RF class mismatch')
    require(int(model.model.model.class_embed.out_features)==4,'Expected four RF class slots for three named classes')
    require(a['foreground_ids']==[0,1,2] and a['excluded_unnamed_id']==3,'Unexpected amendment mapping')
    # Closed-set projection only; do not renumber, tune, or replenish native top-k.
    require(rf_foreground_indices([0,1,2,3,3])==([0,1,2],[1,1,1,2]),'RF synthetic mapping failed')
    require(rf_foreground_indices([])==([],[0,0,0,0]),'RF empty mapping failed')
    for invalid in ([-1],[4],[1.5],[float('nan')]):
        try:rf_foreground_indices(invalid)
        except RuntimeError:pass
        else:raise RuntimeError('RF invalid-label synthetic test failed')
    totals=[0,0,0,0]; images_with_extra=0
    for im in ann['images']:
        with Image.open(DATA/'test'/im['file_name']) as image:det=model.predict(image.convert('RGB'),threshold=.001)
        iid=int(im['id']);require(iid not in seen,'Duplicate image');seen.add(iid)
        boxes=np.asarray(det.xyxy);scores=np.asarray(det.confidence);labels=np.asarray(det.class_id)
        require(boxes.shape==(len(labels),4) and scores.shape==labels.shape==(len(labels),),'RF prediction layout mismatch')
        require(np.isfinite(boxes).all() and np.isfinite(scores).all(),'Nonfinite RF prediction')
        keep,counts=rf_foreground_indices(labels); idx=np.asarray(keep,dtype=np.int64)
        totals=[x+y for x,y in zip(totals,counts)];images_with_extra+=int(counts[3]>0)
        preds.extend(rows_for(iid,boxes[idx],scores[idx],labels[idx]))
        if len(seen)%100==0:print('DRONE_RF_PROGRESS',len(seen),'/',len(expected),flush=True)
    dump(OUT/'rf_mapping_audit.json',dict(named_classes=NAMES,head_slots=4,foreground_ids=[0,1,2],excluded_unnamed_id=3,raw_label_counts=totals,excluded_predictions=totals[3],images_with_excluded_slot=images_with_extra,images=len(seen),synthetic_checks='PASS',amendment_sha256=C['rf_amendment_sha256']))
    core=model.model.model.eval()
else:raise RuntimeError('Invalid backend')
require(seen==expected,'Missing test images')
dump(OUT/'test_predictions.json',preds)
# Common COCO evaluator in isolated environment; no selection.
subprocess.run([C['eval_python'],C['eval_script'],str(DATA/'test/_annotations.coco.json'),str(OUT/'test_predictions.json'),str(OUT/'metrics.json')],check=True)
# Comparable core FP32, batch1 GPU model-only; no image I/O/pre/postprocessing.
bench=dict(status='UNAVAILABLE',scope='GPU FP32 network forward, batch1, 640x640; excludes preprocessing and postprocessing')
try:
    core=core.cuda().float().eval();x=torch.zeros(1,3,640,640,device='cuda')
    with torch.inference_mode():
        for _ in range(30):core(x)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base_mem=torch.cuda.memory_allocated()
        ms=[]
        for _ in range(100):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();core(x);b.record();b.synchronize();ms.append(a.elapsed_time(b))
        bench.update(status='COMPLETE',median_ms=float(np.median(ms)),mean_ms=float(np.mean(ms)),p95_ms=float(np.percentile(ms,95)),fps=1000/float(np.mean(ms)),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,incremental_peak_MiB=(torch.cuda.max_memory_allocated()-base_mem)/2**20,params=sum(p.numel() for p in core.parameters()),gpu=torch.cuda.get_device_name(0))
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:core(x);torch.cuda.synchronize()
            f=sum(e.flops or 0 for e in prof.key_averages());bench['partial_profile_GFLOPs']=f/1e9 if f else None
            bench['flops_note']='Profiler operator coverage is incomplete; partial counted FLOPs, not exact full-model FLOPs.'
        except Exception as e:bench['flops_error']=str(e)
except Exception as e:bench['error']=str(e)
dump(OUT/'complexity.json',bench)
dump(OUT/'result.json',dict(status='COMPLETE',key=C['key'],lock_sha256=C['lock_sha256'],best_sha256=C['best_sha256'],test_ann_sha256=C['test_ann_sha256'],prediction_sha256=sha(OUT/'test_predictions.json'),metrics_sha256=sha(OUT/'metrics.json'),complexity_sha256=sha(OUT/'complexity.json'),rf_amendment_sha256=C['rf_amendment_sha256'],rf_mapping_audit_sha256=sha(OUT/'rf_mapping_audit.json')))
print('DRONE_TEST_COMPLETE',C['key'],flush=True)
