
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

import yaml, subprocess, inspect
repo=Path(C['repo']); sys.path.insert(0,str(repo)); os.chdir(repo)
from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver import TASKS
from src.solver.det_engine import train_one_epoch
require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='956d1709314c2c6a4df6f34de232054578a7449f','D-FINE revision mismatch')
base=repo/'configs/dfine/custom/dfine_hgnetv2_s_custom.yml'; require(base.exists(),'D-FINE config missing')
weight=Path(C['weight']); require(weight.is_file() and sha(weight)==C['baseline_weight_sha256'],'COCO D-FINE-S weights changed')
require(sha(C['baseline_yaml'])==C['baseline_yaml_sha256'],'Baseline config changed')
require(sha(C['baseline_best'])==C['baseline_best_sha256'],'Baseline best changed')
require(sha(DATA/'train/_annotations.coco.json')==C['train_annotation_sha256'] and sha(DATA/'valid/_annotations.coco.json')==C['valid_annotation_sha256'],'Annotation changed')
from sger_method import reference_check,tensor_check,install
print('DRONE_SGER_UNIT',reference_check(C['loss_config']),tensor_check(C['loss_config']),flush=True)
dump(OUT/'synthetic_tests.json',dict(reference=reference_check(C['loss_config']),torch=tensor_check(C['loss_config'])))

last=OUT/'resume_full.pth'; best=OUT/'best_val.pth'; marker=OUT/'training_done.json'; cfgfile=OUT/'train.yml'
conf={'__include__':[str(base)],'output_dir':str(OUT),'epochs':C['epochs'],'checkpoint_freq':5,'eval_spatial_size':[640,640],'num_classes':3,'remap_mscoco_category':False,'use_amp':True,'use_ema':True,'use_wandb':False,'device':'cuda','HGNetv2':{'pretrained':False},'train_dataloader':{'total_batch_size':C['batch'],'num_workers':4,'drop_last':False,'dataset':{'img_folder':str(DATA/'train'),'ann_file':str(DATA/'train/_annotations.coco.json'),'transforms':{'policy':{'epoch':100}}},'collate_fn':{'base_size':640,'base_size_repeat':None,'stop_epoch':101}},'val_dataloader':{'total_batch_size':C['batch'],'num_workers':4,'dataset':{'img_folder':str(DATA/'valid'),'ann_file':str(DATA/'valid/_annotations.coco.json')},'collate_fn':{'base_size_repeat':None}}}
baseline_conf=yaml.safe_load(Path(C['baseline_yaml']).read_text());baseline_conf['output_dir']=str(OUT)
require(baseline_conf==conf,'05 config differs from proposed recipe; refuse silent change')
# Use the native training stage throughout; no stage rollback. Fixed image size. Native custom-config AdamW and scheduler.
if cfgfile.exists(): require(yaml.safe_load(cfgfile.read_text())==conf,'D-FINE config mismatch; refusing resume')
else: cfgfile.write_text(yaml.safe_dump(conf,sort_keys=False))
identity={'config':C['identity'],'weight_sha256':sha(weight),'yaml_sha256':sha(cfgfile),'runtime':{'torch':str(torch.__version__),'cuda':torch.version.cuda}}
if (OUT/'identity.json').exists(): require(json.loads((OUT/'identity.json').read_text())==identity,'Experiment identity mismatch')
else: dump(OUT/'identity.json',identity)
dist_utils.setup_distributed(seed=C['seed'])
def eval_loader(solver,loader,split):
    require(split=='valid','Test evaluation forbidden')
    model=solver.ema.module if solver.ema else solver.model; model.eval(); solver.postprocessor.eval(); preds=[];seen=set()
    expected={int(i['id']) for i in json.loads((DATA/'valid/_annotations.coco.json').read_text())['images']}
    with torch.inference_mode():
        for samples,targets in loader:
            samples=samples.to(solver.device); sizes=torch.stack([t['orig_size'] for t in targets]).to(solver.device)
            result=solver.postprocessor(model(samples),sizes)
            require(len(result)==len(targets),'Missing validation outputs')
            for t,r in zip(targets,result):
                iid=int(t['image_id'].item());require(iid in expected and iid not in seen,'Invalid validation image');seen.add(iid)
                preds.extend(rows_for(iid,r['boxes'].cpu().numpy(),r['scores'].cpu().numpy(),r['labels'].cpu().numpy()))
    require(seen==expected,'Missing validation images')
    return coco_metrics(split,preds),preds
if not marker.exists():
    if not last.exists(): require(not (OUT/'started.json').exists() and not best.exists(),'Previous attempt has no full checkpoint; inspect logs before explicitly resetting this run.')
    cfg=YAMLConfig(str(cfgfile),resume=str(last) if last.exists() else None,tuning=None if last.exists() else str(weight))
    require(cfg.yaml_cfg.get('epochs')==C['epochs'] and cfg.yaml_cfg.get('num_classes')==3,'Effective D-FINE config mismatch')
    if last.exists():
        probe=torch.load(last,map_location='cpu',weights_only=False)
        require(probe['mc']['identity']==identity,'Resume identity differs before native load');del probe
    solver=TASKS[cfg.yaml_cfg['task']](cfg); solver.train(); params=sum(p.numel() for p in solver.model.parameters())
    require(params==C['baseline_params'],'Model parameter count changed')
    baseline_state=torch.load(C['baseline_best'],map_location='cpu',weights_only=False)
    require(isinstance(baseline_state['model'],dict),'Unexpected baseline model checkpoint layout')
    from torch.nn.parallel import DistributedDataParallel
    m=solver.model.module if isinstance(solver.model,DistributedDataParallel) else solver.model
    shapes=lambda x:{k:tuple(v.shape) for k,v in x.items()}
    require(shapes(m.state_dict())==shapes(baseline_state['model']),'Model state layout changed')
    del baseline_state
    require('sum(loss_dict.values())' in inspect.getsource(train_one_epoch),'Native engine does not sum the loss dict as expected')
    set_sger_epoch,sger_audit,native_weights,criterion_src=install(solver.criterion,C['loss_config'])
    (OUT/'criterion_source.txt').write_text(criterion_src+'\n'+inspect.getsource(type(solver.criterion).loss_boxes))
    dump(OUT/'native_profile.json',dict(params=params,native_weights=native_weights,loss_config=C['loss_config'],model_shapes_verified=True,criterion_class=type(solver.criterion).__name__))

    score=-1.0; best_epoch=-1; history=[]
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        require(all(k in state for k in ['model','optimizer','lr_scheduler','scaler','ema','mc']), 'Not a full resume checkpoint')
        meta=state['mc']; require(meta['identity']==identity,'Checkpoint identity mismatch'); score=meta['best']; best_epoch=meta['best_epoch']; history=meta['history']; restore_rng(meta['rng']); require(solver.last_epoch==meta['epoch'],'Resume epoch mismatch'); 
        if best_epoch==meta['epoch']:
            # Repair only a best checkpoint interrupted after atomic last-save; the
            # full last checkpoint is exactly the recorded best in this case.
            if not best.exists() or torch.load(best,map_location='cpu',weights_only=False)['mc']['epoch']!=best_epoch:
                save(best,state)
        require(best.exists(),'Best checkpoint missing')
        require(torch.load(best,map_location='cpu',weights_only=False)['mc']['epoch']==best_epoch,'Best and resume history disagree'); print('MC_RESUME epoch '+str(solver.last_epoch+2),flush=True); del state
    else: dump(OUT/'started.json',{'time':time.time()})
    require(len(history)==solver.last_epoch+1,'Resume history length mismatch')
    if history:dump(OUT/'history.json',history)
    for epoch in range(solver.last_epoch+1,C['epochs']):
        solver.train_dataloader.set_epoch(epoch)
        set_sger_epoch(epoch)
        stats=train_one_epoch(solver.model,solver.criterion,solver.train_dataloader,solver.optimizer,solver.device,epoch,use_wandb=False,epochs=C['epochs'],max_norm=cfg.clip_max_norm,print_freq=100000,ema=solver.ema,scaler=solver.scaler,lr_warmup_scheduler=solver.lr_warmup_scheduler,writer=None,output_dir=None)
        audit=sger_audit()
        require(audit.get('batches',0)>0 and audit.get('matched',0)>0 and audit.get('gated',0)>0,'SGER native training coverage missing')
        require('loss_sger' in stats and math.isfinite(float(stats['loss_sger'])),'Native engine did not log SGER')
        require(audit['ramp']==0 or audit['effective']>0,'Active SGER signal missing')
        print('DRONE_SGER_EPOCH '+json.dumps(audit),flush=True)
        if solver.lr_warmup_scheduler is None or solver.lr_warmup_scheduler.finished(): solver.lr_scheduler.step()
        solver.last_epoch=epoch
        val,preds=eval_loader(solver,solver.val_dataloader,'valid'); ap=val['AP50_95']; require(math.isfinite(ap),'Invalid validation AP')
        improved=ap>score
        if improved: score=ap; best_epoch=epoch
        history.append({'epoch':epoch+1,'validation':val,'loss':{k:float(v) for k,v in stats.items()},'sger':audit})
        state=solver.state_dict(); state['mc']={'identity':identity,'epoch':epoch,'best':score,'best_epoch':best_epoch,'history':history,'rng':rng()}
        save(last,state)
        if improved:
            save(best,state); dump(OUT/'best_val_predictions.json',preds)
        del state
        if (epoch+1)%5==0:
            tmp=OUT/'resume_5epoch.pth.tmp'; shutil.copyfile(last,tmp); tmp.replace(OUT/'resume_5epoch.pth')
        progress(epoch+1,ap,score)
        dump(OUT/'history.json',history)
        
    require(solver.last_epoch+1==C['epochs'],'Incomplete D-FINE training'); dump(marker,{'epoch':solver.last_epoch+1,'best_epoch':best_epoch+1,'params':params})
    del solver; torch.cuda.empty_cache()
require(best.exists() and last.exists(),'Missing best/full resume')
# Rebuild separate validation/test loaders with the same native transforms.
meta=json.loads(marker.read_text()); results={}
for split in ['valid']:
    cfg=YAMLConfig(str(cfgfile),resume=str(best),tuning=None,val_dataloader={'dataset':{'img_folder':str(DATA/split),'ann_file':str(DATA/split/'_annotations.coco.json')}})
    solver=TASKS[cfg.yaml_cfg['task']](cfg); solver.eval(); result,preds=eval_loader(solver,solver.val_dataloader,split); results[split]=result; dump(OUT/f'{split}_predictions.json',preds); del solver; torch.cuda.empty_cache()
require(meta['epoch']==C['epochs'] and meta['params']==C['baseline_params'],'Incomplete checkpoint or changed parameters'); finalize(results['valid'],best,last,meta['params'],{'training':meta,'postprocessing':'native DETR query top scores; no extra NMS','loss_config':C['loss_config'],'added_params':0,'native_profile_sha256':sha(OUT/'native_profile.json')})
