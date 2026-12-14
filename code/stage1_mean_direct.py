"""Mean frozen CLEAR E(R) vectors -> 256 GELU dropout .2 -> 14 four-state heads."""
import sys,time,csv
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import stage1_baseline as base
OUT=base.ROOT/'results/stage1_mean_direct_256_drop0.2'
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.head=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,56))
    def forward(self,x):return self.head(x).reshape(-1,14,4)
def evaluate(model,x,y):
    model.eval();cm=torch.zeros(14,4,4,device='cuda',dtype=torch.long);loss=x.new_zeros(())
    with torch.inference_mode():
        for start in range(0,len(x),512):
            yy=y[start:start+512];logits=model(x[start:start+512]);loss+=F.cross_entropy(logits.flatten(0,1),yy.flatten(),reduction='sum');p=logits.argmax(-1)
            cm+=torch.bincount((torch.arange(14,device='cuda')[None]*16+yy*4+p).flatten(),minlength=224).reshape(14,4,4)
    tp=cm.diagonal(dim1=-2,dim2=-1);den=cm.sum(-1)+cm.sum(-2);f1=torch.where(den>0,2*tp/den,0).mean()
    return (loss/len(x)).item(),f1.item(),int((cm.sum()-tp.sum()).item())
def main():
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    rows,labels,features,key=base.load();rows=[r for r in rows if r[3] and r[4] is not None];means=[]
    with torch.inference_mode():
        for start in range(0,len(rows),512):
            batch=rows[start:start+512];ids,mask=base.padded([r[3] for r in batch],'cuda');means.append((features[ids]*mask[...,None]).sum(1)/mask.sum(1,keepdim=True))
    x=torch.cat(means);y=torch.tensor([r[4] for r in rows],device='cuda');del features,means;torch.cuda.empty_cache()
    splits={s:np.array([i for i,r in enumerate(rows) if r[1]==s]) for s in ('train','validate','test')}
    vi=torch.as_tensor(splits['validate'],device='cuda');tx=x[vi];ty=y[vi]
    model=Model().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0);shuffle=np.random.RandomState(42);history=[];best=-1
    cfg=dict(dim=256,dropout=.2,batch=512,epochs=100,lr=.001,seed=42,input='mean frozen CLEAR sentence vectors of E(R)',head='768-256-GELU-dropout0.2-56',loss='sum of 14 four-state cross entropies',selection='maximum validation macro_f1')
    print('START',cfg,{s:len(v) for s,v in splits.items()},flush=True)
    for epoch in range(1,101):
        start=time.monotonic();model.train();order=torch.as_tensor(shuffle.permutation(splits['train']),device='cuda');total=x.new_zeros(());cm=torch.zeros(14,4,4,device='cuda',dtype=torch.long)
        for ids in order.split(512):
            yy=y[ids];logits=model(x[ids]);loss=F.cross_entropy(logits.flatten(0,1),yy.flatten(),reduction='sum')/len(ids)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.detach()*len(ids)
            with torch.no_grad():cm+=torch.bincount((torch.arange(14,device='cuda')[None]*16+yy*4+logits.argmax(-1)).flatten(),minlength=224).reshape(14,4,4)
        tp=cm.diagonal(dim1=-2,dim2=-1);den=cm.sum(-1)+cm.sum(-2);trf=torch.where(den>0,2*tp/den,0).mean().item();vl,vf,err=evaluate(model,tx,ty)
        row=dict(epoch=epoch,epoch_seconds=time.monotonic()-start,train_nll=(total/len(order)).item(),train_macro_f1=trf,valid_nll=vl,valid_macro_f1=vf);history.append(row);improved=vf>best
        if improved:best=vf
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,config=cfg,labels=labels,cache_key=key,best=best,metrics=history)
        torch.save(state,OUT/'last.pt')
        if improved:torch.save(state,OUT/'best.pt')
        with (OUT/'metric.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(history)
        fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for ax,k in zip(axs,('nll','macro_f1')):
            for s in ('train','valid'):ax.plot([r['epoch'] for r in history],[r[f'{s}_{k}'] for r in history],label=s)
            ax.set(xlabel='Epoch',ylabel=k);ax.legend();ax.grid(alpha=.2)
        fig.savefig(OUT/'metric.png',dpi=140);plt.close(fig)
        print('RESULT',row,'best',best,flush=True)
    ck=torch.load(OUT/'best.pt',weights_only=False);model.load_state_dict(ck['model']);ti=torch.as_tensor(splits['test'],device='cuda')
    print('FINAL best_epoch',ck['epoch'],'VALID',evaluate(model,tx,ty),'TEST',evaluate(model,x[ti],y[ti]),flush=True)
if __name__=='__main__':main()
