"""Stage 1: 3 latent dimensions x 3 dropout rates; select by validation macro-F1."""
import sys,time,csv,math,copy
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import stage1_baseline as base

OUT=base.ROOT/'results/stage1_grid'
COMBINATIONS=[(d,p) for d in (64,128,256) for p in (.1,.2,.3)]

class SentenceAttention(base.SentenceAttention):
    def __init__(self,dim,dropout):
        nn.Module.__init__(self)
        self.encode=nn.Sequential(nn.Linear(768,dim),nn.GELU(),nn.Dropout(dropout))
        self.decoder=nn.Sequential(nn.Linear(dim,256),nn.GELU(),nn.Linear(256,768))
        self.query=nn.Parameter(torch.empty(14,dim,32));self.key=nn.Parameter(torch.empty(14,dim,32))
        self.value=nn.Parameter(torch.empty(14,dim,dim))
        self.message=nn.Parameter(torch.empty(14,2*dim,dim));self.message_bias=nn.Parameter(torch.zeros(14,dim))
        self.phi=nn.Parameter(torch.empty(14,dim,dim));self.phi_bias=nn.Parameter(torch.zeros(14,dim))
        self.read=nn.Parameter(torch.empty(14,dim));self.read_bias=nn.Parameter(torch.zeros(14))
        self.rho=nn.Parameter(torch.empty(14,dim,dim));self.rho_bias=nn.Parameter(torch.zeros(14,dim))
        self.head=nn.Sequential(nn.Linear(dim+56,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,4))
        self.drop=nn.Dropout(dropout)
        for tensor in (self.query,self.key,self.value,self.message,self.phi,self.rho):
            for matrix in tensor:nn.init.xavier_uniform_(matrix)
        nn.init.normal_(self.read,std=1/math.sqrt(dim))

    def context(self,x,mask,return_attention=False):
        h=self.encode(x)[:,None].expand(-1,14,-1,-1);node_mask=mask[:,None,:,None]
        for _ in range(2):
            q=torch.einsum('bknd,kdf->bknf',h,self.query);k=torch.einsum('bknd,kdf->bknf',h,self.key)
            w=(q@k.transpose(-1,-2)/math.sqrt(32)).sigmoid()*node_mask*mask[:,None,None,:]
            v=torch.einsum('bknd,kdf->bknf',h,self.value)
            message=(w@v)/w.sum(-1,keepdim=True).clamp_min(1)
            h=(h+self.drop(F.gelu(torch.einsum('bknd,kdf->bknf',torch.cat((h,message),-1),self.message)+self.message_bias[None,:,None])))*node_mask
        alpha=(torch.einsum('bknd,kd->bkn',h,self.read)+self.read_bias[None,:,None]).sigmoid()*mask[:,None]
        values=self.drop(F.gelu(torch.einsum('bknd,kdf->bknf',h,self.phi)+self.phi_bias[None,:,None]))
        pooled=(alpha[...,None]*values).sum(2)/alpha.sum(2,keepdim=True).clamp_min(1)
        c=self.drop(F.gelu(torch.einsum('bkd,kdf->bkf',pooled,self.rho)+self.rho_bias))
        return (c,w,alpha) if return_attention else c

def main():
    torch.set_num_threads(8)
    if OUT.exists() and any(p.is_file() for p in OUT.rglob('*')):raise FileExistsError(OUT)
    rows,labels,features,key=base.load()
    train=np.array([i for i,r in enumerate(rows) if r[1]=='train']);valid=np.array([i for i,r in enumerate(rows) if r[1]=='validate'])
    train_y=[r[4] for r in rows if r[1]=='train' and r[4] is not None]
    torch.manual_seed(42);reference=base.SentenceAttention();reference.configure_order(train_y)
    runs=[]
    for dim,p in COMBINATIONS:
        torch.manual_seed(42);model=SentenceAttention(dim,p)
        for name,buffer in reference.named_buffers():model.register_buffer(name,buffer.clone())
        model.state_rows=reference.state_rows;model.all_rows=reference.all_rows;model.cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
        path=OUT/f'd{dim}_drop{p:.1f}';path.mkdir(parents=True,exist_ok=True)
        cfg=dict(base.CFG,dim=dim,dropout=p,dropout_locations='encode, message residual, phi, rho, head hidden',head_hidden=128,decoder_hidden=256,selection='maximum validation macro_f1',order='shared head greedy expansion and observed subset backoff',epochs=100)
        runs.append(dict(model=model,opt=optimizer,path=path,cfg=cfg,history=[],best=-math.inf,best_epoch=0,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    print('GRID_START',len(train),len(valid),COMBINATIONS,'100 epochs each; round-robin by epoch; seed42',flush=True)
    shuffle=np.random.RandomState(42)
    for epoch in range(1,101):
        indices=shuffle.permutation(train)
        for run in runs:
            torch.set_rng_state(run['rng']);torch.cuda.set_rng_state(run['cuda_rng']);start=time.monotonic()
            print('RUN',run['path'].name,'epoch',epoch,flush=True)
            tr=base.epoch(run['model'],indices,rows,features,run['opt'])
            with torch.no_grad():va=base.epoch(run['model'],valid,rows,features)
            row=dict(epoch=epoch,epoch_seconds=time.monotonic()-start,**{f'{s}_{k}':v for s,vals in [('train',tr),('valid',va)] for k,v in zip(base.METRICS,vals)})
            assert np.isfinite(list(row.values())).all(),row
            run['history'].append(row);improved=va[3]>run['best']
            if improved:run['best']=va[3];run['best_epoch']=epoch
            run['rng']=torch.get_rng_state();run['cuda_rng']=torch.cuda.get_rng_state()
            state=dict(model=run['model'].state_dict(),optimizer=run['opt'].state_dict(),epoch=epoch,config=run['cfg'],labels=labels,cache_key=key,best=run['best'],metrics=run['history'],rng=run['rng'],cuda_rng=run['cuda_rng'])
            torch.save(state,run['path']/'last.pt')
            if improved:torch.save(state,run['path']/'best.pt')
            base.OUT=run['path'];base.save_metrics(run['history'])
            print('RESULT',run['path'].name,row,'best_epoch',run['best_epoch'],'best_macro_f1',run['best'],flush=True)
        print('RANKING',epoch,[(r['path'].name,r['best_epoch'],r['best']) for r in sorted(runs,key=lambda r:r['best'],reverse=True)],flush=True)

if __name__=='__main__':main()
