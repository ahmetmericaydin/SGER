import os,sys,json,math,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
C=json.loads(sys.argv[1]); OUT=Path(C['out']); DATA=Path(C['data']); SPLIT=C['split']; ANN=DATA/SPLIT/'_annotations.coco.json'
def require(v,msg):
    if not v:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def rows_for(iid,boxes,scores,labels):
    rows=[]
    for j in np.argsort(-np.asarray(scores),kind='stable'):
        sc=float(scores[j]);label=int(labels[j]);x1,y1,x2,y2=map(float,boxes[j])
        require(label in (0,1,2),'Unexpected source class')
        require(all(math.isfinite(v) for v in [sc,x1,y1,x2,y2]),'Nonfinite prediction')
        if sc<.001 or x2<=x1 or y2<=y1:continue
        rows.append(dict(image_id=iid,category_id=label,bbox=[x1,y1,x2-x1,y2-y1],score=sc))
        if len(rows)==100:break
    return [dict(r,category_id=0) for r in rows if r['category_id']==1]
# Verify mapping and ordering independently of the real model.
assert rows_for(7,[[0,0,4,4]]*3,[.9,.8,.7],[0,1,2])==[dict(image_id=7,category_id=0,bbox=[0.,0.,4.,4.],score=.8)]
assert not rows_for(7,[[0,0,4,4]]*101,[.9]*101,[0]*100+[1])
require(torch.cuda.is_available(),'CUDA unavailable')
require(str(torch.__version__)=='2.8.0+cu128' and torch.version.cuda=='12.8','Source torch/CUDA mismatch')
require(SPLIT=='test','Only official test allowed')
require(sha(C['lock'])==C['lock_sha256'],'Lock changed')
frozen=json.loads(Path(C['lock']).read_text());entry=frozen['checkpoints'][C['key']]
require(sha(C['checkpoint'])==entry['best_sha256'] and sha(C['yaml'])==entry['train_yaml_sha256'],'Source checkpoint/config changed')
require(sha(__file__)==frozen['worker_sha256'] and sha(C['eval_script'])==frozen['eval_sha256'],'Worker changed')
require(sha(ANN)==C['ann_sha256'],'Annotation changed')
require(frozen['target_archive_sha256']==C['archive_sha256'],'Archive identity mismatch')
if SPLIT=='test':
    require(sha(C['test_data_lock'])==C['test_data_lock_sha256'],'Test data lock changed')
    require(json.loads(Path(C['test_data_lock']).read_text())['annotation_sha256']==sha(ANN),'Test annotation not locked')
    require(json.loads(Path(C['test_data_lock']).read_text())['transfer_lock_sha256']==C['lock_sha256'],'Data lock mismatch')
ann=json.loads(ANN.read_text());expected={int(i['id']) for i in ann['images']};seen=set();preds=[]
ckpt=C['checkpoint']
if True:
    repo=Path(C['repo']);sys.path.insert(0,str(repo));os.chdir(repo)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='956d1709314c2c6a4df6f34de232054578a7449f','D-FINE revision changed')
    dist_utils.setup_distributed(seed=C['seed'])
    cfg=YAMLConfig(C['yaml'],resume=ckpt,tuning=None,output_dir=str(OUT),val_dataloader={'dataset':{'img_folder':str(DATA/SPLIT),'ann_file':str(ANN)}})
    require(cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']==str(ANN),'Test loader override failed')
    require(cfg.yaml_cfg['num_classes']==3 and not cfg.yaml_cfg.get('remap_mscoco_category',False),'Expected source 3-class non-COCO mapping')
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


require(seen==expected,'Missing images')
require(sum(p.numel() for p in core.parameters())==10223009,'Parameter count mismatch')
dump(OUT/'predictions.json',preds)
subprocess.run([sys.executable,C['eval_script'],str(ANN),str(OUT/'predictions.json'),str(OUT/'metrics.json')],check=True)
require(sha(C['checkpoint'])==entry['best_sha256'],'Source weights changed')
dump(OUT/'result.json',dict(status='COMPLETE',key=C['key'],split=SPLIT,lock_sha256=C['lock_sha256'],best_sha256=entry['best_sha256'],ann_sha256=C['ann_sha256'],prediction_sha256=sha(OUT/'predictions.json'),metrics_sha256=sha(OUT/'metrics.json'),images=len(seen),runtime={'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}))
print('ZERO_SHOT_COMPLETE',C['key'],SPLIT,flush=True)
