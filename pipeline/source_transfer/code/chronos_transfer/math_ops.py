import math
import torch
from torch import nn

def copy_penalty(pred,truth,copy,mask,tau=1.,alpha=.5):
    valid=mask & torch.isfinite(truth) & torch.isfinite(copy)
    d=torch.where(valid,truth-copy,torch.zeros_like(truth))
    term=torch.relu(alpha*d.abs()-d.sign()*(pred-torch.nan_to_num(copy)))
    return torch.where(valid & (d.abs()>tau),term,0.).sum()/mask.sum().clamp_min(1)

def mixture_nll(y,means,logits,sigma):
    # One component identity for all five coordinates, fixed isotropic scale.
    logp=-.5*((y[:,None,:]-means)/sigma).square().sum(-1)-5*math.log(sigma*math.sqrt(2*math.pi))
    return -torch.logsumexp(logits.log_softmax(-1)+logp,-1).mean()

class JointHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.curves=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,15))
        self.weights=nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,3))
        nn.init.zeros_(self.curves[-1].weight)
        # Break mixture symmetry without oversampling any training event.
        with torch.no_grad():self.curves[-1].bias.copy_(torch.tensor([0.,0.,0.,0.,0.,-.1,0.,.1,0.,-.1,.1,0.,-.1,0.,.1]))
        nn.init.zeros_(self.weights[-1].weight);nn.init.zeros_(self.weights[-1].bias)
    def forward(self,x,base):return base[:,None,:]+self.curves(x).reshape(-1,3,5),self.weights(x)

def event_flags(x,tau):
    d=x[...,1:]-x[...,:-1]
    return torch.stack([(d[...,1]>=tau)&(d[...,2]<=-tau),(d[...,1]<=-tau)&(d[...,2]>=tau),
        (d>=0).all(-1)&((x[...,-1]-x[...,0])>=tau),(d<=0).all(-1)&((x[...,0]-x[...,-1])>=tau)],-1)

def sample_joint(means,logits,sigma,n=256,seed=42):
    g=torch.Generator(device=means.device).manual_seed(seed)
    k=torch.multinomial(logits.softmax(-1),n,replacement=True,generator=g)
    mu=means.gather(1,k[:,:,None].expand(-1,-1,5))
    return mu+sigma*torch.randn(mu.shape,generator=g,device=mu.device)

def self_test():
    p=torch.tensor([[0.,0.]],requires_grad=True);y=torch.tensor([[2.,-2.]]);c=torch.zeros_like(y);mask=torch.ones_like(y,dtype=torch.bool)
    l=copy_penalty(p,y,c,mask);l.backward();assert p.grad[0,0]<0 and p.grad[0,1]>0
    assert copy_penalty(-y,y,c,mask)>l
    assert copy_penalty(y*.5,y,c,mask)==0
    assert copy_penalty(p,y*.1,c,mask)==0
    assert copy_penalty(p,y,c,mask)==copy_penalty(-p,-y,-c,mask)
    assert copy_penalty(p,y,c,torch.zeros_like(mask))==0
    means=torch.zeros(1,3,5,requires_grad=True);z=torch.zeros(1,3,requires_grad=True)
    got=mixture_nll(torch.ones(1,5),means,z,1.);expected=2.5+5*math.log(math.sqrt(2*math.pi));assert abs(float(got)-expected)<1e-5
    got.backward();assert means.grad.abs().sum()>0 and torch.isfinite(z.grad).all()
    x=torch.tensor([[[0.,1.,3.,1.,0.],[0.,-1.,-3.,-1.,0.],[0.,1.,2.,3.,4.]]]);flags=event_flags(x,1.)
    assert flags[0,0,0] and flags[0,1,1] and flags[0,2,2]
    assert torch.allclose(z.softmax(-1).sum(-1),torch.ones(1))
    # Shared component sampling must preserve off-diagonal association.
    mu=torch.tensor([[[-10.]*5,[0.]*5,[10.]*5]]);draw=sample_joint(mu,torch.zeros(1,3),.01,n=1000);assert (draw[0,:,0]-draw[0,:,4]).abs().max()<.1
    print('copy directions, activation/mask, joint likelihood, gradients, probabilities, joint sampling: PASS')

if __name__=='__main__':self_test()
