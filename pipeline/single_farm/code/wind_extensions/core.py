import torch
from torch import nn

# The same physical feature slots exist in every information ablation.
FEATURE_NAMES = ['center_ws', 'member_std', 'member_q10', 'member_q90',
                 'grid_ws', 'upstream_minus_downstream', 'grad_parallel',
                 'grad_cross', 'pressure_grad', 'temperature_grad',
                 'center_minus_ring', 'member_change_std']
GROUPS = {'center': [0], 'members': [0,1,2,3,11],
          'grid': [0,4,5,6,7,8,9,10], 'both': list(range(12))}


@torch.no_grad()
def stable_clip_grad_norm_(parameters,max_norm=1.):
    """Same L2 clipping rule; FP64 reduction avoids finite FP32 grad overflow.

    Still fails on genuine NaN/Inf gradients. Scaling in FP64 also avoids
    underflow of a tiny coefficient before multiplying a large FP32 gradient.
    """
    if max_norm<=0:
        raise ValueError('positive max_norm required')
    grads=[p.grad for p in parameters if p.grad is not None]
    if not grads:return torch.tensor(0.,dtype=torch.float64)
    if any(not torch.isfinite(g).all() for g in grads):
        raise RuntimeError('nonfinite gradient elements; refusing to clip')
    norm=torch.stack([g.double().norm(2) for g in grads]).norm(2)
    if not torch.isfinite(norm):
        raise RuntimeError('nonfinite FP64 gradient norm')
    coefficient=(max_norm/(norm+1e-6)).clamp(max=1.)
    for g in grads:
        g.copy_((g.double()*coefficient.to(g.device)).to(g.dtype))
    return norm


def masked_mse(pred, target, mask):
    if not mask.any():
        raise ValueError('empty scoring mask')
    if not torch.isfinite(pred).all() or not torch.isfinite(target[mask]).all():
        raise ValueError('nonfinite prediction or valid target')
    return (pred[mask]-target[mask]).square().mean()


def rollout(step, history, horizon, detach_every=0):
    """Exactly one consumed point per call; no targets/updated weather enter."""
    length = history.shape[1]
    out = []
    for j in range(horizon):
        pred = step(history)
        out.append(pred)
        history = torch.cat([history, pred[:,None]],dim=1)[:, -length:]
        if detach_every and (j+1) % detach_every == 0:
            history = history.detach()
    return torch.stack(out,dim=1)


class Correction(nn.Module):
    """Physical m/s correction, direct or autoregressive, FM is external/frozen.

    Small common head for controlled information experiments. Grid-derived
    summaries are supported here; learned raw 9x9 field encoding is a separate
    experiment, not silently claimed by this head.
    """
    def __init__(self, mode='direct', info='center', shape=False, width=32, raw_grid=False, grid_center_only=False):
        super().__init__()
        if mode not in ('direct','recursive') or info not in GROUPS:
            raise ValueError((mode,info))
        self.mode, self.info, self.shape = mode, info, shape
        self.raw_grid=raw_grid
        self.grid_center_only=grid_center_only
        self.history = nn.GRU(1,width,batch_first=True)
        self.grid_encoder=nn.Sequential(nn.Conv2d(6,8,3,padding=1),nn.Tanh(),
                                       nn.Flatten(),nn.Linear(8*9*9,width),nn.Tanh())
        # features + availability flags, base + relative lead + shape slots.
        self.project=nn.Sequential(nn.Linear(24+5,width),nn.Tanh())
        self.cell=nn.GRUCell(width+1,width)
        self.output=nn.Linear(width,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,hist,base,features,detach_every=0,grid=None):
        _, hidden=self.history(hist[:,:,None])
        state=hidden[0]
        allowed=torch.zeros(12,device=hist.device,dtype=torch.bool)
        allowed[GROUPS[self.info]]=True
        if not self.shape:
            allowed[[5,6,7,8,9,10]]=False
        if self.raw_grid:
            allowed[4]=False
        finite=torch.isfinite(features) & allowed
        feat=torch.where(finite,features,torch.zeros_like(features))
        # Explicit encoding of the baseline trajectory is isolated by shape flag.
        delta=torch.diff(base,dim=1,prepend=base[:,:1])
        curve=torch.diff(delta,dim=1,prepend=delta[:,:1])
        hist_delta=(hist[:,-1]-hist[:,-2])[:,None].expand_as(base)
        if not self.shape:
            delta,curve,hist_delta=[torch.zeros_like(base) for _ in range(3)]
        lead=torch.linspace(0,1,base.shape[1],device=base.device).expand_as(base)
        enc=self.project(torch.cat([feat,finite.to(feat.dtype),base[:,:,None],
                lead[:,:,None],delta[:,:,None],curve[:,:,None],hist_delta[:,:,None]],dim=-1))
        if self.raw_grid and self.info in ('grid','both'):
            if grid is None or not torch.isfinite(grid).all():
                raise ValueError('finite standardized raw grid required')
            if self.grid_center_only:
                grid=torch.cat([grid[:,:,:4,4:5,4:5].expand(-1,-1,-1,9,9),grid[:,:,4:]],dim=2)
            enc=enc+self.grid_encoder(grid.flatten(0,1)).reshape_as(enc)
        previous=torch.zeros_like(base[:,0]); result=[]
        for j in range(base.shape[1]):
            if self.mode=='recursive':
                state=self.cell(torch.cat([enc[:,j],previous[:,None]],dim=-1),state)
                c=self.output(state)[:,0]
                previous=c
                if detach_every and (j+1)%detach_every==0:
                    state,previous=state.detach(),previous.detach()
            else:
                c=self.output(torch.tanh(enc[:,j]+state))[:,0]
            result.append(c)
        return base+torch.stack(result,dim=1)


class ChronosStep(nn.Module):
    """Differentiable P50 next-point path using one native output patch.

    Native patch computation is retained; consumes exactly its first point.
    Reuses the existing QKVO target resolver instead of defining another LoRA.
    """
    def __init__(self, snapshot, adapter=None):
        super().__init__()
        from fm_finetune.models import load_base_model, attach_lora
        from peft import PeftModel
        base=load_base_model('chronos2',snapshot,device='cpu')
        if adapter:
            self.fm=PeftModel.from_pretrained(base,adapter,is_trainable=True)
        else:
            self.fm,_=attach_lora(base,'chronos2','attn_qkvo',
                                  {'r':8,'alpha':16,'dropout':0.,'bias':'none'})

    def forward(self,hist):
        q=self.fm(hist,context_mask=torch.ones_like(hist),num_output_patches=1).quantile_preds
        return q[:,q.shape[1]//2,0]
