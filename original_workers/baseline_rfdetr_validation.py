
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

from collections import Counter
from rfdetr import RFDETR
import importlib.metadata as md

require(torch.cuda.is_available(), 'CUDA unavailable')
seed()

best = OUT / 'checkpoint_best_total.pth'
last = OUT / 'last.ckpt'
marker = OUT / 'training_done.json'

require(best.is_file() and last.is_file(), 'Missing checkpoints')
require(json.loads(marker.read_text())['epoch'] == 100, 'Incomplete training')

model = RFDETR.from_checkpoint(
    str(best), trust_checkpoint=True, resolution=640
)

names = model.class_names
mapping = (
    {int(k):v for k,v in names.items()}
    if isinstance(names,dict)
    else dict(enumerate(names))
)

require(mapping == dict(enumerate(NAMES)), 'Class mapping mismatch')

for split in ('train','valid'):
    ann = json.loads((DATA/split/'_annotations.coco.json').read_text())
    require(
        {c['id']:c['name'] for c in ann['categories']} == mapping,
        'Dataset class mapping mismatch'
    )

head_width = int(model.model.model.class_embed.weight.shape[0])
print('CLASS MAP:', mapping, flush=True)
print('CLASS HEAD WIDTH:', head_width, flush=True)

require(head_width == 4, 'Unexpected classification head; inspect before proceeding')

counts = Counter()
preds = []
annotations = json.loads((DATA/'valid/_annotations.coco.json').read_text())

for i, im in enumerate(annotations['images'], 1):
    with Image.open(DATA/'valid'/im['file_name']) as image:
        det = model.predict(image.convert('RGB'), threshold=0.001)

    labels = np.asarray(det.class_id)
    counts.update(map(int, labels))

    require(np.all(np.isin(labels,[0,1,2,3])), 'Unexpected class ID')

    # Yalnizca arka plan sinifi 3 disarida birakilir.
    mask = labels != 3
    preds.extend(rows_for(
        im['id'],
        det.xyxy[mask],
        det.confidence[mask],
        labels[mask]
    ))

    if i % 100 == 0 or i == len(annotations['images']):
        print('VALIDATION:', i, '/', len(annotations['images']), flush=True)

val = coco_metrics('valid', preds)
dump(OUT/'valid_predictions.json', preds)

params = sum(p.numel() for p in model.model.model.parameters())

finalize(val, best, last, params, {
    'training': json.loads(marker.read_text()),
    'rfdetr_version': md.version('rfdetr'),
    'postprocessing': 'Native DETR queries; background class 3 excluded; no extra NMS',
    'evaluation_recovery': {
        'training_repeated': False,
        'class_head_width': head_width,
        'raw_class_counts': dict(counts),
        'source': str(Path(__file__)),
        'source_sha256': sha(Path(__file__))
    }
})

print('CLASS COUNTS:', dict(counts), flush=True)
print('VALIDATION RESULT:', json.dumps(val), flush=True)
