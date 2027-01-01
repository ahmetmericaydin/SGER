
import sys,json,io,contextlib
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
ann,pp,out=map(Path,sys.argv[1:]);preds=json.loads(pp.read_text())
with contextlib.redirect_stdout(io.StringIO()):
    gt=COCO(str(ann))
    if preds:dt=gt.loadRes(preds)
    else:
        dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
    ev=COCOeval(gt,dt,'bbox');ev.params.maxDets=[1,10,100];ev.params.catIds=[0,1,2];ev.evaluate();ev.accumulate();ev.summarize()
keys=['AP50_95','AP50','AP75','APs','APm','APl','AR1','AR10','AR100','ARs','ARm','ARl'];res={k:(float(v*100) if v>=0 else None) for k,v in zip(keys,ev.stats)}
p=ev.eval['precision'];names=['AirPlane','Drone','Helicopter']
res['per_class_AP']={n:float(x[x>-1].mean()*100) if (x>-1).any() else None for i,n in enumerate(names) for x in [p[:,:,i,0,2]]}
res['predictions']=len(preds);out.write_text(json.dumps(res,allow_nan=False))
