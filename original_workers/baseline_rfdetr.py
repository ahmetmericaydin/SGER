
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

import importlib.metadata as md
from rfdetr import RFDETRSmall, RFDETR
from rfdetr.config import TrainConfig
version=md.version('rfdetr'); require(version in {'1.10.1','1.12.1'},f'RF-DETR version {version}; supported versions 1.10.1/1.12.1; no environment change performed')
import inspect
import rfdetr.training as training
from pytorch_lightning import Callback
require(callable(getattr(training,'build_trainer',None)),'Missing native trainer factory')
require(callable(getattr(RFDETR,'from_checkpoint',None)),'Missing native checkpoint loader')
print('MC_RF_API '+json.dumps({'version':version,'train':str(inspect.signature(RFDETRSmall.train)),'build_trainer':str(inspect.signature(training.build_trainer)),'from_checkpoint':str(inspect.signature(RFDETR.from_checkpoint))}),flush=True)
weight=Path(C['weight']); require(weight.is_file(),'Existing RF-DETR COCO checkpoint missing')
marker=OUT/'training_done.json'; best=OUT/'checkpoint_best_total.pth'; last=OUT/'last.ckpt'
fields=TrainConfig.model_fields
args=dict(dataset_dir=str(DATA),dataset_file='roboflow',output_dir=str(OUT),epochs=C['epochs'],batch_size=C['batch'],grad_accum_steps=1,eval_batch_size=C['batch'],num_workers=4,seed=C['seed'],early_stopping=False,best_model_metric='map',checkpoint_interval=5,eval_max_dets=100,eval_interval=1,multi_scale=False,scale_jitter=False,run_test=False,use_ema=True,tensorboard=False,wandb=False,progress_bar=None,amp_dtype='fp16')
require(not (set(args)-set(fields)),f'RF-DETR unsupported args {set(args)-set(fields)}')
validated=TrainConfig(**args)
require(validated.batch_size==C['batch'] and validated.epochs==C['epochs'] and not validated.early_stopping and validated.grad_accum_steps==1 and validated.eval_max_dets==100 and not validated.run_test,'Validated config changed approved settings')
dump(OUT/'rf_api_preflight.json',{'version':version,'config':validated.model_dump(mode='json'),'model_resolution':640,'trainer_signature':str(inspect.signature(training.build_trainer))})
# Construct with official local path (native downloader is used if absent).
model=RFDETRSmall(pretrain_weights=str(weight),amp=True,resolution=640)
require(weight.exists(),'RF-DETR official pretrained weights unavailable')
identity={'config':C['identity'],'version':version,'weight_sha256':sha(weight),'train_args':args}
if (OUT/'identity.json').exists(): require(json.loads((OUT/'identity.json').read_text())==identity,'RF-DETR config mismatch')
else: dump(OUT/'identity.json',identity)
if not marker.exists() and last.is_file() and best.is_file():
    probe=torch.load(last,map_location='cpu',weights_only=False)
    if int(probe.get('epoch',-1))+1==C['epochs']:
        require(bool(probe.get('optimizer_states')) and bool(probe.get('lr_schedulers')),'RF final full checkpoint incomplete'); dump(marker,{'epoch':C['epochs']})
    del probe
if not marker.exists():
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False); require(bool(state.get('optimizer_states')) and bool(state.get('lr_schedulers')) and bool(state.get('callbacks')),'Not a full Lightning resume checkpoint'); print('MC_RESUME epoch '+str(int(state['epoch'])+2),flush=True); del state; args['resume']=str(last)
    else: require(not (OUT/'started.json').exists() and not best.exists(),'Previous attempt has no last.ckpt; inspect logs, do not silently restart')
    # Native Trainer factory: add read-only progress callback without modifying installed source files.
    import rfdetr.training as training
    from pytorch_lightning import Callback
    native_build=training.build_trainer
    class MCProgress(Callback):
        def on_train_start(self,trainer,pl_module):
            require(trainer.max_epochs==C['epochs'] and trainer.accumulate_grad_batches==1 and not any('earlystopping' in type(cb).__name__.lower() for cb in trainer.callbacks),'Native trainer configuration mismatch')
            if not (OUT/'started.json').exists(): dump(OUT/'started.json',{'time':time.time()})
        def on_train_epoch_end(self,trainer,pl_module):
            epoch=trainer.current_epoch+1
            if epoch%1: return
            metrics=trainer.callback_metrics
            value=metrics.get('val/mAP_50_95')
            best_score=None
            for cb in trainer.callbacks:
                if 'earlystopping' in type(cb).__name__.lower():
                    x=getattr(cb,'best_score',None)
                    if x is not None and math.isfinite(float(x)): best_score=float(x)*100
            progress(epoch,float(value)*100 if value is not None else None,best_score)
    def wrapped_build(*a,**kw):
        trainer=native_build(*a,**kw); trainer.callbacks.append(MCProgress()); return trainer
    training.build_trainer=wrapped_build
    try: model.train(**args,resolution=640,device='cuda:0')
    finally: training.build_trainer=native_build
    require(best.is_file() and last.is_file(),'Expected native best or full checkpoint missing')
    state=torch.load(last,map_location='cpu',weights_only=False); require(bool(state.get('optimizer_states')) and bool(state.get('lr_schedulers')) and bool(state.get('callbacks')),'Full checkpoint incomplete'); require(int(state['epoch'])+1==C['epochs'],'Incomplete RF-DETR training'); dump(marker,{'epoch':int(state['epoch'])+1}); del state
require(best.is_file() and last.is_file(),'Best/full checkpoint missing')
del model; torch.cuda.empty_cache()
model=RFDETR.from_checkpoint(str(best),trust_checkpoint=True,resolution=640)
class_names=model.class_names
if isinstance(class_names,dict): require({int(k):v for k,v in class_names.items()}==dict(enumerate(NAMES)),f'Unexpected class mapping: {class_names}')
else: require(list(class_names)==NAMES,f'Unexpected class mapping: {class_names}')
params=sum(p.numel() for p in model.model.model.parameters()); results={}
for split in ['valid']:
    annotations=json.loads((DATA/split/'_annotations.coco.json').read_text()); preds=[]
    for im in annotations['images']:
        with Image.open(DATA/split/im['file_name']) as image: det=model.predict(image.convert('RGB'),threshold=0.001)
        preds.extend(rows_for(im['id'],det.xyxy,det.confidence,det.class_id))
    results[split]=coco_metrics(split,preds); dump(OUT/f'{split}_predictions.json',preds)
require(json.loads(marker.read_text())['epoch']==C['epochs'],'Incomplete checkpoint'); finalize(results['valid'],best,last,params,{'training':json.loads(marker.read_text()),'postprocessing':'native DETR queries; no extra NMS','rfdetr_version':version})
