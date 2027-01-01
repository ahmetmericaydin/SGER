import sys,json,io,contextlib,copy,math
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
C=json.loads(sys.argv[1]);O=Path(C['out']);O.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def dump(n,d):(O/n).write_text(json.dumps(d,allow_nan=False,indent=2))
def ev_for(ann,pred):
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(ann);pp=read(pred)
        if pp:dt=gt.loadRes(pp)
        else:dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
        e=COCOeval(gt,dt,'bbox');e.params.maxDets=[1,10,100];e.params.catIds=[0,1,2];e.evaluate();e.accumulate();e.summarize()
    return e
def avg(x):
    x=x[x>=0];return float(100*x.mean()) if len(x) else None
rows=[];pr=[]
for split,info in C['splits'].items():
    for name,pred in info['preds'].items():
        e=ev_for(info['ann'],pred);a=e.eval['precision'];names=['AirPlane','Drone','Helicopter']
        for k,n in enumerate(names):
            for j,area in enumerate(e.params.areaRngLbl):
                rows.append(dict(split=split,run=name,cls=n,area=area,AP=avg(a[:,:,k,j,2]),AP50=avg(a[0,:,k,j,2]),AP75=avg(a[5,:,k,j,2])))
            for rr,v in zip(e.params.recThrs,a[0,:,k,0,2]):
                if v>=0:pr.append(dict(split=split,run=name,cls=n,recall=float(rr),precision=float(v)))
        print('METRICS',split,name,flush=True)
dump('class_size_AP.json',rows);dump('PR_COCO_IoU50.json',pr)
