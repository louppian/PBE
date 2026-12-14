"""Deterministic sentence-set model. Outputs: best.pt, last.pt, metric.csv, metric.png."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math,time,csv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache/clear_text'
OUT=ROOT/'results/sentence_subset_set_scaled_no_relation'
CFG=dict(aggregation='message and read divided by weight sum clamped at 1',layers=2,dim=64,attention_dim=32,labels=14,batch=512,epochs=100,lr=.001,seed=42,
         encoder='frozen CLEAR sentence features',attention='label-specific sigmoid QK, no row normalization',
         reconstruction='full report: mean per sentence of per-dimension CLEAR MSE',
         projection='source E(R): joint classifier-chain NLL, sum over 14 states',
         loss_weights=dict(projection=1,reconstruction=1),selection='minimum validation total')
METRICS=('total','projection','reconstruction','macro_f1')


class SentenceAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(768,64),nn.GELU())
        self.decoder=nn.Sequential(nn.Linear(64,256),nn.GELU(),nn.Linear(256,768))
        self.query=nn.Parameter(torch.empty(14,64,32))
        self.key=nn.Parameter(torch.empty(14,64,32))
        self.value=nn.Parameter(torch.empty(14,64,64))
        self.message=nn.Parameter(torch.empty(14,128,64))
        self.message_bias=nn.Parameter(torch.zeros(14,64))
        self.phi=nn.Parameter(torch.empty(14,64,64))
        self.phi_bias=nn.Parameter(torch.zeros(14,64))
        self.read=nn.Parameter(torch.empty(14,64))
        self.read_bias=nn.Parameter(torch.zeros(14))
        self.rho=nn.Parameter(torch.empty(14,64,64))
        self.rho_bias=nn.Parameter(torch.zeros(14,64))
        self.head=nn.Sequential(nn.Linear(64+4*14,128),nn.GELU(),nn.Linear(128,4))
        for tensor in (self.query,self.key,self.value,self.message,self.phi,self.rho):
            for matrix in tensor:nn.init.xavier_uniform_(matrix)
        nn.init.normal_(self.read,std=1/math.sqrt(64))

    def context(self,x,mask,return_attention=False):
        h=self.encode(x)[:,None].expand(-1,14,-1,-1)
        node_mask=mask[:,None,:,None]
        for _ in range(CFG['layers']):
            q=torch.einsum('bknd,kdf->bknf',h,self.query)
            k=torch.einsum('bknd,kdf->bknf',h,self.key)
            w=(q@k.transpose(-1,-2)/math.sqrt(32)).sigmoid()*node_mask*mask[:,None,None,:]
            v=torch.einsum('bknd,kdf->bknf',h,self.value)
            message=(w@v)/w.sum(-1,keepdim=True).clamp_min(1)
            h=(h+F.gelu(torch.einsum('bknd,kdf->bknf',torch.cat((h,message),-1),self.message)+self.message_bias[None,:,None]))*node_mask
        alpha=(torch.einsum('bknd,kd->bkn',h,self.read)+self.read_bias[None,:,None]).sigmoid()*mask[:,None]
        values=F.gelu(torch.einsum('bknd,kdf->bknf',h,self.phi)+self.phi_bias[None,:,None])
        pooled=(alpha[...,None]*values).sum(2)/alpha.sum(2,keepdim=True).clamp_min(1)
        c=F.gelu(torch.einsum('bkd,kdf->bkf',pooled,self.rho)+self.rho_bias)
        return (c,w,alpha) if return_attention else c

    def classify(self,c,y=None):
        prefix=[];logits=[]
        for i in range(14):
            out=self.head(torch.cat([c[:,i]]+prefix+[c.new_zeros(len(c),4*(14-i))],-1));logits.append(out)
            state=out.argmax(-1) if y is None else y[:,i]
            prefix.append(F.one_hot(state,4).to(c.dtype))
        return torch.stack(logits,1)

    def project(self,x,mask):
        return self.classify(self.context(x,mask))

    def reconstruct(self,x,owner,n):
        # Equal study weight, then equal sentence weight within each study.
        loss=(self.decoder(self.encode(x))-x).square().mean(-1)
        return (loss.new_zeros(n).index_add(0,owner,loss)/torch.bincount(owner,minlength=n)).mean()


def load():
    inp=torch.load(CACHE/'inputs.pt',map_location='cpu',weights_only=True)
    key=inp['key'];sentences=inp.pop('sentences');inp.pop('tokens')
    path=CACHE/'sentences.npy';stamp=CACHE/'sentences_key.txt'
    if path.exists() and stamp.exists():
        assert stamp.read_text()==key,'Sentence cache fingerprint mismatch'
        features=np.load(path,mmap_mode='r');assert features.shape==(len(sentences),768)
    else:
        chunks=np.load(CACHE/'chunks.npy',mmap_mode='r')
        progress=torch.load(CACHE/'progress.pt',weights_only=True)
        assert progress['key']==key and progress['completed']==len(chunks)
        features=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(sentences),768))
        for i,ids in enumerate(sentences):features[i]=chunks[ids].mean(0) if ids else 0
        features.flush();stamp.write_text(key)
    rows=inp['rows'];labels=inp['labels'];del sentences,inp
    x=torch.from_numpy(np.array(features)).cuda()
    print(f'Loaded cached CLEAR: {len(rows)} studies, {len(x)} sentence vectors',flush=True)
    return rows,labels,x,key


def padded(groups,device):
    lengths=np.array([len(g) for g in groups]);n=int(lengths.max())
    ids=np.zeros((len(groups),n),dtype=np.int64)
    for i,g in enumerate(groups):ids[i,:len(g)]=g
    mask=torch.arange(n,device=device)[None]<torch.as_tensor(lengths,device=device)[:,None]
    return torch.as_tensor(ids,device=device),mask


def epoch(model,indices,rows,features,opt=None):
    model.train(opt is not None);sums=torch.zeros(2,device='cuda');counts=np.zeros(2,np.int64)
    confusion=torch.zeros(14,4,4,device='cuda',dtype=torch.long);last=time.monotonic()
    for start in range(0,len(indices),CFG['batch']):
        batch=[rows[i] for i in indices[start:start+CFG['batch']]]
        labeled=[r for r in batch if r[3] and r[4] is not None]
        flat=torch.as_tensor(np.concatenate([r[2] for r in batch]),device='cuda')
        owner=torch.as_tensor(np.repeat(np.arange(len(batch)),[len(r[2]) for r in batch]),device='cuda')
        rec=model.reconstruct(features[flat],owner,len(batch));proj=rec*0
        if labeled:
            ids,mask=padded([r[3] for r in labeled],features.device)
            c=model.context(features[ids],mask)
            y=torch.tensor([r[4] for r in labeled],device='cuda')
            logits=model.classify(c,y)
            proj=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape(-1,14).sum(1).mean()
            with torch.no_grad():pred=model.classify(c.detach()).argmax(-1)
            index=torch.arange(14,device='cuda')[None]*16+y*4+pred
            confusion+=torch.bincount(index.flatten(),minlength=224).reshape(14,4,4)
        loss=proj+rec
        if opt is not None:
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        sums+=torch.stack([proj.detach()*len(labeled),rec.detach()*len(batch)])
        counts+=(len(labeled),len(batch))
        if time.monotonic()-last>=60:
            vals=(sums/torch.as_tensor(counts,device='cuda')).cpu().tolist()
            print(f'{"train" if opt else "valid"} {min(start+512,len(indices))}/{len(indices)} projection={vals[0]:.6f} reconstruction={vals[1]:.8f}',flush=True);last=time.monotonic()
    vals=(sums/torch.as_tensor(counts,device='cuda')).cpu().tolist()
    tp=confusion.diagonal(dim1=-2,dim2=-1).float();den=confusion.sum(-1)+confusion.sum(-2)
    f1=torch.where(den>0,2*tp/den,0).mean().item()
    return [sum(vals),*vals,f1]


def save_metrics(history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (OUT/'metric.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=history[0].keys());writer.writeheader();writer.writerows(history)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,key in zip(axes.flat,METRICS):
        for split in ('train','valid'):ax.plot([r['epoch'] for r in history],[r[f'{split}_{key}'] for r in history],label=split)
        ax.set(xlabel='Epoch',ylabel=key);ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'metric.png',dpi=160);plt.close(fig)


def main():
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    assert torch.cuda.is_available()
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError(OUT)
    rows,labels,features,key=load();model=SentenceAttention().cuda()
    train=np.array([i for i,r in enumerate(rows) if r[1]=='train']);valid=np.array([i for i,r in enumerate(rows) if r[1]=='validate'])
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=0)
    OUT.mkdir(parents=True,exist_ok=True);history=[];best=math.inf
    print('Training two-layer sentence graphs + sigmoid subset read + joint chain set NLL + sentence reconstruction; batch=512 epochs=100',flush=True)
    for number in range(1,101):
        torch.cuda.synchronize();start=time.monotonic()
        tr=epoch(model,np.random.permutation(train),rows,features,opt)
        with torch.no_grad():va=epoch(model,valid,rows,features)
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        row=dict(epoch=number,epoch_seconds=elapsed,**{f'{split}_{k}':v for split,values in [('train',tr),('valid',va)] for k,v in zip(METRICS,values)})
        if not np.isfinite(list(row.values())).all():raise FloatingPointError(row)
        history.append(row);improved=va[0]<best;best=min(best,va[0])
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=number,config=CFG,labels=labels,cache_key=key,best=best,metrics=history)
        torch.save(state,OUT/'last.pt')
        if improved:torch.save(state,OUT/'best.pt')
        save_metrics(history);print(row,flush=True)
        print(f'Epoch {number} finished: including save={(time.monotonic()-start)/60:.2f} min',flush=True)


if __name__=='__main__':main()
