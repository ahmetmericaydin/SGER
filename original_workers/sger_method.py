"""SGER: scale-gated edge residual. Additive final matched localization only."""
import math
def ramp(epoch, cfg):
    # epoch is zero-based; epochs 1--10 native, 11--29 increase, 30 onward full.
    return max(0., min(1., (epoch+1-cfg['warmup_epochs'])/cfg['ramp_epochs']))

def reference(pred, gt, cfg):
    # Pure Python reference for independent CPU checks.
    def edges(b):
        x,y,w,h=b;return (x-w/2,y-h/2,x+w/2,y+h/2)
    a,b=edges(pred),edges(gt);size=cfg['imgsz']
    w,h=gt[2]*size,gt[3]*size
    gate=max(0.,min(1.,(cfg['gate_upper_px']-math.sqrt(w*h))/(cfg['gate_upper_px']-cfg['gate_full_px'])))
    if cfg.get('ungated',False):gate=1.
    scale=[max(w,cfg['floor_px']),max(h,cfg['floor_px'])]*2
    e=[(x-y)*size/s for x,y,s in zip(a,b,scale)]
    # Pseudo-Huber; denominator floor controls gradient on tiny objects.
    return gate*sum(math.hypot(1.,v)-1. for v in e)/4

def reference_check(cfg):
    s=cfg['imgsz'];g=(.5,.5,16/s,16/s);big=(.5,.5,100/s,100/s)
    shift=lambda b,p:(b[0]+p/s,b[1],b[2],b[3])
    assert reference(g,g,cfg)==0 and reference(shift(g,1),g,cfg)>0
    assert reference(shift(g,2),g,cfg)>reference(shift(g,1),g,cfg)
    assert (reference(shift(big,10),big,cfg)>0 if cfg.get('ungated',False) else reference(shift(big,10),big,cfg)==0)
    if cfg['warmup_epochs']==0:
        assert cfg['ramp_epochs']==1 and all(ramp(e,cfg)==1 for e in range(100))
    else:
        assert cfg['warmup_epochs']==10 and cfg['ramp_epochs']==20
        assert ramp(9,cfg)==0 and abs(ramp(10,cfg)-.05)<1e-9 and ramp(29,cfg)==1 and ramp(99,cfg)==1
    tiny=(.5,.5,1/s,1/s);assert math.isfinite(reference(shift(tiny,1),tiny,cfg))
    return 'PASS: identity, shift, small gate, large gate, floor, epoch schedule'

def tensor_residual(pred,gt,cfg):
    import torch
    # Loss computed in FP32: no change to the native AMP criterion.
    p=pred.float();g=gt.detach().float();s=cfg['imgsz']
    def edge(x):return torch.cat((x[:,:2]-x[:,2:]/2,x[:,:2]+x[:,2:]/2),dim=1)
    wh=g[:,2:]*s
    gate=((cfg['gate_upper_px']-wh.prod(1).clamp_min(0).sqrt())/(cfg['gate_upper_px']-cfg['gate_full_px'])).clamp(0,1)
    if cfg.get('ungated',False):gate=torch.ones_like(gate)
    d=wh.clamp_min(cfg['floor_px']).repeat(1,2)
    e=(edge(p)-edge(g))*s/d
    # Numerically stable sqrt(1+e^2)-1.
    rho=e.square()/(torch.sqrt(1+e.square())+1)
    return rho.mean(1)*gate,gate

def tensor_check(cfg):
    import torch
    s=cfg['imgsz']
    gt=torch.tensor([[.5,.5,16/s,16/s],[.5,.5,100/s,100/s],[.5,.5,1/s,3/s]],dtype=torch.float32)
    p=(gt+torch.tensor([[2/s,-1/s,1/s,0.],[3/s,1/s,0.,0.],[2/s,0.,0.,1/s]])).requires_grad_()
    r,g=tensor_residual(p,gt,cfg)
    expected=torch.tensor([reference(a.tolist(),b.tolist(),cfg) for a,b in zip(p.detach(),gt)])
    assert torch.allclose(r.detach(),expected,atol=1e-6,rtol=1e-4)
    grad=torch.autograd.grad(r.sum(),p)[0]
    assert torch.isfinite(grad).all() and grad[0,0]>0 and grad[0,1]<0 and grad[2,0]>0
    assert (grad[1,0]>0 if cfg.get("ungated",False) else (grad[1]==0).all())
    assert ((g==1).all() if cfg.get("ungated",False) else g[1]==0)
    exact,_=tensor_residual(gt,gt,cfg);assert (exact==0).all()
    empty,_=tensor_residual(gt[:0],gt[:0],cfg);assert empty.numel()==0
    return 'PASS: torch vs reference, gradient signs, configured large-box gradient, blank batch, finite tiny box'

def install(criterion,cfg):
    import torch, inspect, types
    from collections import Counter
    orig_forward=criterion.forward;orig_boxes=criterion.loss_boxes
    src=inspect.getsource(type(criterion).forward)
    # Explicitly guard native final loss routing and weighting.
    for token in ('indices_go','num_boxes_go','self.get_loss','self.weight_dict','aux_outputs'):
        if token not in src:raise RuntimeError('Unsupported native D-FINE criterion: missing '+token)
    if 'boxes' not in criterion.losses or 'local' not in criterion.losses or 'vfl' not in criterion.losses or 'loss_sger' in criterion.weight_dict:
        raise RuntimeError('Unexpected native criterion/config')
    native_weights=dict(criterion.weight_dict)
    criterion.weight_dict=dict(native_weights,loss_sger=cfg['weight'])
    ctx={'main':None,'calls':0,'epoch':0,'counts':Counter(),'sums':{'raw':0.,'effective':0.}}
    def set_epoch(e):
        ctx.update(epoch=e,counts=Counter(),sums={'raw':0.,'effective':0.})
    def boxes(self,outputs,targets,indices,num_boxes,*args,**kwargs):
        result=orig_boxes(outputs,targets,indices,num_boxes,*args,**kwargs)
        main=ctx['main']
        if main is None or outputs.get('pred_boxes') is not main.get('pred_boxes'):return result
        ctx['calls']+=1
        p=outputs['pred_boxes'][self._get_src_permutation_idx(indices)]
        g=torch.cat([t['boxes'][i] for t,(_,i) in zip(targets,indices)],dim=0)
        if p.shape!=g.shape or p.ndim!=2 or p.shape[-1]!=4:
            raise RuntimeError('Native matched box layout changed')
        if not bool(torch.isfinite(p).all()) or not bool(torch.isfinite(g).all()) or bool((g[:,2:]<=0).any()):
            raise RuntimeError('Nonfinite/degenerate matched boxes')
        factor=ramp(ctx['epoch'],cfg)
        value,gate=tensor_residual(p,g,cfg)
        raw=value.sum()/num_boxes
        if not bool(torch.isfinite(raw)):raise RuntimeError('Nonfinite auxiliary loss')
        result=dict(result,loss_sger=raw*factor)
        # Accumulate detached diagnostics only; no additional gradient path.
        ctx['counts']['matched']+=len(p);ctx['counts']['gated']+=int((gate>0).sum().item())
        ctx['counts']['full_gate']+=int((gate>=1).sum().item())
        ctx['sums']['raw']+=float(raw.detach().item())
        ctx['sums']['effective']+=float(raw.detach().item())*factor*cfg['weight']
        return result
    def forward(self,outputs,targets,*args,**kwargs):
        if ctx['main'] is not None:raise RuntimeError('Re-entrant criterion')
        ctx['main']=outputs;ctx['calls']=0
        try:
            result=orig_forward(outputs,targets,*args,**kwargs)
            if ctx['calls']!=1 or 'loss_sger' not in result or any(k.startswith('loss_sger_') for k in result):
                raise RuntimeError('Final-only SGER hook not used exactly once')
            if not bool(torch.isfinite(result['loss_sger'])):raise RuntimeError('Nonfinite SGER')
            ctx['counts']['batches']+=1
            return result
        finally:ctx['main']=None
    criterion.loss_boxes=types.MethodType(boxes,criterion)
    criterion.forward=types.MethodType(forward,criterion)
    def audit():
        return {'epoch':ctx['epoch']+1,'ramp':ramp(ctx['epoch'],cfg),'effective_weight':cfg['weight']*ramp(ctx['epoch'],cfg),**dict(ctx['counts']),**ctx['sums']}
    return set_epoch,audit,native_weights,src
