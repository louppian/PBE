"""Stage 2 with fixed CLEAR CLS features and one update per 512 studies."""
import copy,pickle,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import STAGE2_TEMP as s
import cache_frozen_cls as cache

OUT=s.ROOT/'results/stage2_frozen_cls'
CFG=dict(s.CFG,microbatch=512,freeze='entire DINOv2 backbone; cached CLS before visual projection',
         input='FP32 CLS from BF16 CLEAR forward; full report sentence means from BEST')

class ImageModel(nn.Module):
    def __init__(self,teacher):
        super().__init__()
        weights=s._extract_state_dict(torch.load(s.ROOT/'ckpt/CLEAR/best_model.pt',weights_only=True,map_location='cpu'))
        self.projection=nn.Linear(768,768)
        self.projection.load_state_dict({k.removeprefix('visual.projection.'):v for k,v in weights.items() if k.startswith('visual.projection.')})
        self.encode=copy.deepcopy(teacher.encode).requires_grad_(True)

    def forward(self,cls,groups):
        owner,count=groups
        z=F.normalize(self.projection(cls).float(),dim=-1)
        study=z.new_zeros(len(count),z.size(1)).index_add_(0,owner,z)/count[:,None]
        return self.encode(study)

class Batches:
    def __init__(self,rows,images,lookup):
        self.groups=s.StudyBatches(s.Studies(rows,images,None,None),True).groups
        self.views=np.array([len(images[r[0]]) for r in rows])
        self.length=np.array([len(r[2]) for r in rows])
        assert self.views.min()>0 and self.length.min()>0
        self.labeled=np.array([r[4] is not None for r in rows])
        self.y=torch.tensor([r[4] if r[4] is not None else [-1]*14 for r in rows],dtype=torch.long,device='cuda')
        self.sent=np.zeros((len(rows),self.length.max()),dtype=np.int64)
        self.img=np.zeros((len(rows),self.views.max()),dtype=np.int64)
        for i,r in enumerate(rows):
            self.img[i,:self.views[i]]=[lookup[v['dicom_id']] for v in images[r[0]]]
            self.sent[i,:self.length[i]]=r[2]
        self.sent=torch.from_numpy(self.sent).cuda()

    def batches(self,epoch,cls,features,targets):
        order=np.arange(len(self.views))
        if epoch:
            rng=np.random.RandomState(CFG['seed']+epoch-1)
            order=np.concatenate([rng.permutation(self.groups[i]) for i in rng.permutation(len(self.groups))])
        for start in range(0,len(order),CFG['batch']):
            idx=order[start:start+CFG['batch']]
            count=self.views[idx];length=self.length[idx];width=int(length.max())
            owner,slot=np.nonzero(np.arange(count.max())<count[:,None])
            ids=torch.from_numpy(idx).cuda(non_blocking=True)
            image_ids=torch.from_numpy(self.img[idx[owner],slot]).cuda(non_blocking=True)
            groups=(torch.from_numpy(owner).cuda(non_blocking=True),torch.from_numpy(count).cuda(non_blocking=True))
            mask=torch.from_numpy(np.arange(width)<length[:,None]).cuda(non_blocking=True)
            yield cls[image_ids],groups,features[self.sent[ids,:width]],mask,self.y[ids],self.labeled[idx],targets[ids]

def main():
    s.OUT=OUT
    OUT.mkdir(exist_ok=True)
    assert not any(OUT.iterdir()),OUT
    teacher,rows,images,features,key,labels=s.setup()
    decoder,(targets,lookup)=s.prepare_report(teacher,rows,features,key)
    model=ImageModel(teacher).cuda()
    opt=torch.optim.AdamW([dict(params=model.projection.parameters(),lr=CFG['image_lr']),
                           dict(params=model.encode.parameters(),lr=CFG['projection_lr'])],weight_decay=0)
    features=torch.from_numpy(np.array(features)).cuda()
    with (s.IMAGE_CACHE/'manifest.pkl').open('rb') as f:groups=pickle.load(f)['groups']
    ids=[refs[i] for _,refs in sorted(groups.items()) for i in sorted(refs)]
    mapping={d:i for i,d in enumerate(ids)}
    data={}
    for split in ('train','validate'):
        subset=[r for r in rows if r[1]==split]
        data[split]=(Batches(subset,images,mapping),targets[[lookup[r[0]] for r in subset]].cuda())
        print('READY',split,len(subset),data[split][0].views.sum(),flush=True)
    del groups,images,mapping,rows,targets,lookup
    print('WAIT_CLS',cache.OUT,flush=True)
    while not (cache.OUT/'complete').exists():time.sleep(5)
    signature=cache.signature()
    assert (cache.OUT/'complete').read_text()==str(signature)
    with (cache.OUT/'ids.pkl').open('rb') as f:assert ids==pickle.load(f)
    cls=torch.from_numpy(np.load(cache.OUT/'cls.npy')).cuda()
    assert cls.shape==(len(ids),768) and cls.dtype==torch.float32
    print('START',CFG,'trainable',sum(p.numel() for p in model.parameters()),flush=True)
    history=[];best=float('inf');best_epoch=0
    for epoch in range(1,CFG['epochs']+1):
        start=time.monotonic();row=dict(epoch=epoch)
        for split,(ds,target) in data.items():
            train=split=='train';model.train(train)
            total=torch.zeros(3,device='cuda');cm=torch.zeros(14,4,4,device='cuda',dtype=torch.long)
            with torch.set_grad_enabled(train):
                for step,b in enumerate(ds.batches(epoch if train else 0,cls,features,target)):
                    losses,pred=s.objective(model,teacher,decoder,*b,score=not train)
                    if train:
                        opt.zero_grad(set_to_none=True)
                        (losses.sum()/len(losses)).backward()
                        opt.step()
                    total+=losses.detach().sum(0)
                    if pred is not None:
                        idx,p=pred
                        cm+=torch.bincount((torch.arange(14,device='cuda')[None]*16+b[4][idx]*4+p).flatten(),minlength=224).reshape(14,4,4)
                    if train and step in (0,199,399):
                        print('PROGRESS',epoch,step+1,total.tolist(),time.monotonic()-start,flush=True)
            n=len(ds.views)
            vals=(total/torch.tensor([n,n,max(1,ds.labeled.sum())],device='cuda')).tolist()
            if not np.isfinite(vals).all():raise FloatingPointError(vals)
            prefix='train' if train else 'valid'
            row.update({f'{prefix}_{k}':v for k,v in zip(('align','preserve','set'),vals)})
            row[f'{prefix}_total']=sum(vals)
            if not train:
                tp=cm.diagonal(dim1=-2,dim2=-1);den=cm.sum(-1)+cm.sum(-2)
                row['valid_macro_f1']=torch.where(den>0,2*tp/den,0).mean().item()
        row['epoch_seconds']=time.monotonic()-start;history.append(row)
        if row['valid_total']<best:best=row['valid_total'];best_epoch=epoch
        state=dict(model=model.state_dict(),report_decoder=decoder.state_dict(),optimizer=opt.state_dict(),
                   config=CFG,labels=labels,cache_key=key,cls_signature=signature,epoch=epoch,metrics=history,best=best,best_epoch=best_epoch)
        torch.save(state,OUT/'last.pt')
        if best_epoch==epoch:torch.save(state,OUT/'best.pt')
        s.save_plot(history)
        print('RESULT',row,'best_epoch',best_epoch,flush=True)
        if epoch-best_epoch>=CFG['patience']:break

if __name__=='__main__':main()
