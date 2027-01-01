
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

import csv, importlib.metadata as md
from ultralytics import YOLO, RTDETR
from ultralytics import settings
import ultralytics.utils.checks as checks
if hasattr(checks,'AUTOINSTALL'):checks.AUTOINSTALL=False
# Child-only project config; no shared user config is modified.
for key in ('wandb','comet','clearml','hub','mlflow','raytune','neptune','tensorboard'):
    if key in settings:settings.update({key:False})
version=md.version('ultralytics')
factory=RTDETR if C['name']=='RT-DETR-L' else YOLO
weight=Path(C['weight']);weight.parent.mkdir(parents=True,exist_ok=True)
os.chdir(weight.parent)
if not weight.exists():
    base=factory(weight.name)
    found=Path(base.ckpt_path).resolve()
    require(found.is_file(),f'Official checkpoint missing: {found}')
    if found!=weight.resolve():shutil.copy2(found,weight)
    del base
require(weight.is_file(),'COCO checkpoint missing')
base=factory(str(weight))
require(getattr(base,'ckpt',None) is not None,'Expected pretrained checkpoint, not scratch model')
require(len(base.names)==80,f'Expected official 80-class COCO weight, got {len(base.names)} classes')
del base
train_dir=OUT/'train';best=train_dir/'weights/best.pt';last=train_dir/'weights/last.pt'
marker=OUT/'training_done.json'
args=dict(data=C['yolo_yaml'],epochs=C['epochs'],imgsz=C['size'],batch=C['batch'],device=0,workers=C['workers'],seed=C['seed'],
          deterministic=False,patience=0,amp=True,optimizer='auto',val=True,save=True,save_period=-1,plots=False,cache=False,
          project=str(OUT),name='train',exist_ok=True,verbose=True)
identity=dict(config=C['identity'],ultralytics=version,weight_sha256=sha(weight),train_args=args)
ident=OUT/'identity.json'
if ident.exists():require(json.loads(ident.read_text())==identity,'Experiment/backend identity changed')
else:dump(ident,identity)
def read_epochs():
    path=train_dir/'results.csv'
    if not path.exists():return []
    with path.open(newline='') as fp:
        rr=[{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(fp)]
    ep=[int(float(r['epoch'])) for r in rr]
    require(ep==list(range(1,len(ep)+1)),f'Noncontiguous results.csv epochs, inspect: {ep[-8:]}')
    return ep
def complete_history():
    if not (len(read_epochs())==C['epochs'] and best.is_file() and last.is_file()):return False
    state=torch.load(last,map_location='cpu',weights_only=False)
    ep=int(state.get('epoch',-2))
    ta=state.get('train_args',{})
    require(ep in (-1,C['epochs']-1) and ta.get('epochs')==C['epochs'],'Final checkpoint and CSV epoch count disagree')
    require(ep!=-1 or state.get('optimizer') is None,'Unexpected stripped checkpoint format')
    return True
def show_epoch(trainer):
    if hasattr(trainer,'epoch'):
        metric=getattr(trainer,'metrics',{}) or {}
        ap=metric.get('metrics/mAP50-95(B)')
        print('DRONE_PROGRESS '+json.dumps({'model':C['name'],'epoch':int(trainer.epoch)+1,'max_epoch':C['epochs'],'native_val_AP50_95':None if ap is None else float(ap)*100}),flush=True)
def add_progress(model):
    model.add_callback('on_fit_epoch_end',show_epoch)
if not marker.exists():
    if not complete_history():
        if last.exists():
            state=torch.load(last,map_location='cpu',weights_only=False)
            require(isinstance(state,dict) and state.get('optimizer') is not None and isinstance(state.get('epoch'),int) and 0<=state['epoch']<C['epochs']-1,'No resumable full native last.pt (possibly final or stripped); inspect run')
            ta=state.get('train_args',{})
            for k in ('epochs','imgsz','batch','seed','patience','data'):
                require(ta.get(k)==args[k],f'Resume mismatch for {k}: {ta.get(k)} != {args[k]}')
            # A results row can precede an atomic checkpoint. Refuse silent history truncation.
            require(len(read_epochs())==state['epoch']+1,'Checkpoint/CSV epoch mismatch; manual recovery required')
            print('DRONE_RESUME epoch '+str(state['epoch']+2),flush=True)
            del state
            model=factory(str(last));add_progress(model)
            model.train(resume=True,device=0)
        else:
            require(not (OUT/'started.json').exists() and not train_dir.exists(),'Previous incomplete attempt has no full last.pt; inspect logs; no silent restart.')
            dump(OUT/'started.json',{'time':time.time()})
            model=factory(str(weight));add_progress(model);model.train(**args)
        del model;torch.cuda.empty_cache()
    require(complete_history(),'Ultralytics did not complete exactly 100 epochs with native checkpoints')
    dump(marker,{'epoch':C['epochs'],'native_results_csv':str(train_dir/'results.csv')})
require(complete_history() and json.loads(marker.read_text())['epoch']==C['epochs'],'Training history or checkpoints missing')
trained=factory(str(best))
require({int(k):v for k,v in trained.names.items()}==dict(enumerate(NAMES)),'Trained checkpoint class mapping mismatch')
params=sum(p.numel() for p in trained.model.parameters())
annotations=json.loads((DATA/'valid/_annotations.coco.json').read_text())
name_to_id={im['file_name']:int(im['id']) for im in annotations['images']}
source=str(DATA/'valid') # Directory source is lazily batched by the native loader.
seen=set();preds=[]
for result in trained.predict(source=source,stream=True,imgsz=C['size'],batch=C['batch'],device=0,conf=0.001,iou=0.7,max_det=100,verbose=False,save=False,half=False):
    fn=Path(result.path).name;require(fn in name_to_id and fn not in seen,'Unexpected validation inference path');seen.add(fn)
    b=result.boxes
    if b is not None:preds.extend(rows_for(name_to_id[fn],b.xyxy.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy()))
require(seen==set(name_to_id),'Missing validation predictions/images')
val=coco_metrics('valid',preds);dump(OUT/'valid_predictions.json',preds)
finalize(val,best,last,params,{'training':json.loads(marker.read_text()),'postprocessing':'Native predictor, IoU 0.7 when NMS applies; no additional NMS','ultralytics_version':version,'checkpoint_selection':'native validation best.pt'})
