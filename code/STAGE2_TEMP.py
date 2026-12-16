"""Stage 2 CLS: frozen BEST sentence means, report reconstruction and joint label NLL."""
import os,sys,time,copy,csv
from pathlib import Path
from functools import lru_cache
from torch.nn.utils.rnn import pad_sequence
os.environ['XFORMERS_DISABLED']='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'third_party/CLEAR/src'),str(ROOT/'third_party/stage2_deps')]
import numpy as np,pandas as pd,pyarrow.parquet as pq,imagecodecs,torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset,DataLoader
from clear.hub import _DinoV2Visual,_extract_state_dict,build_cxr_preprocess
from stage1_best import SentenceAttention
OUT=ROOT/'results/stage2_temp_cls'
CFG=dict(epochs=100,patience=10,batch=512,microbatch=32,image_chunk=32,checkpoint=False,autocast='bfloat16',seed=42,image_lr=1e-5,projection_lr=1e-4,weight_decay=0,input='all study images; full report sentence means from BEST',image_size=448,dim=256,teacher='ckpt/stage1_best.pt',freeze='DINO blocks 3..11; blocks 0..2 and remaining image parameters trainable',loss_weights=dict(align=1,preserve=1,set=1),selection='minimum validation total',decoder_epochs=100,decoder_patience=10,decoder_lr=.001,sampling='shuffle parquet groups; all studies once')

IMAGE_CACHE=ROOT/'cache/clear_images_448'
@lru_cache(maxsize=64)
def read_group(path,group):return np.load(IMAGE_CACHE/Path(path).stem/f'{group:06d}.npy',mmap_mode='r')

@lru_cache(maxsize=1)
def pixel_values():return torch.arange(256,dtype=torch.float32).div_(255).sub_(101.48761/255).div_(83.43944/255).cuda()

def prepare_images(images):
    return pixel_values()[images.cuda(non_blocking=True).long()].expand(-1,3,-1,-1)

class Studies(Dataset):
    def __init__(self,rows,images,features,targets):self.rows=rows;self.images=images;self.features=features;self.targets=targets
    def __getstate__(self):
        state=self.__dict__.copy();state['features']=None;return state
    def __setstate__(self,state):
        self.__dict__.update(state);self.features=np.load(ROOT/'cache/clear_text/sentences.npy',mmap_mode='r')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];imgs=[]
        for ref in self.images[r[0]]:
            raw=read_group(ref['parquet_path'],int(ref['row_group']))[int(ref['row_in_group'])]
            imgs.append(torch.from_numpy(np.array(raw))[None])
        assert imgs and r[2],r[0]
        return r[0],torch.stack(imgs),torch.from_numpy(np.array(self.features[r[2]])),torch.tensor(r[4] if r[4] is not None else [-1]*14),self.targets[0][self.targets[1][r[0]]]
class StudyBatches:
    def __init__(self,dataset,shuffle):
        self.counts=np.array([len(dataset.images[r[0]]) for r in dataset.rows]);self.shuffle=shuffle;self.epoch=0
        groups={}
        for i,r in enumerate(dataset.rows):
            ref=dataset.images[r[0]][0];groups.setdefault((ref['parquet_path'],int(ref['row_group'])),[]).append(i)
        self.groups=[np.array(v) for v in groups.values()]
    def __iter__(self):
        rng=np.random.RandomState(CFG['seed']+self.epoch);self.epoch+=1
        order=np.concatenate([rng.permutation(self.groups[i]) for i in rng.permutation(len(self.groups))]) if self.shuffle else np.arange(len(self.counts))
        # Shuffle archive groups and studies; every study appears once. Group views within 512-study windows.
        for start in range(0,len(order),CFG['batch']):
            window=order[start:start+CFG['batch']]
            for views in np.unique(self.counts[window]):
                group=window[self.counts[window]==views];size=max(1,min(CFG['microbatch'],int(CFG['microbatch']*2/views)))
                for j in range(0,len(group),size):yield group[j:j+size].tolist()

def collate(items):
    sid,images,e,y,target=zip(*items);counts=[len(x) for x in images];lengths=[len(x) for x in e]
    return list(sid),torch.cat(images),counts,pad_sequence(e,batch_first=True),torch.arange(max(lengths))[None]<torch.tensor(lengths)[:,None],torch.stack(y),[v[0].item()>=0 for v in y],torch.stack(target)

class ReportDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(288,256),nn.GELU(),nn.Linear(256,768))
        self.register_buffer('frequency',torch.exp(-torch.arange(16).float()*(__import__('math').log(10000)/16)))
    def forward(self,a,length):
        phase=torch.arange(length,device=a.device).float()[:,None]*self.frequency[None];position=torch.cat((phase.sin(),phase.cos()),-1)
        return self.net(torch.cat((a[:,None].expand(-1,length,-1),position[None].expand(len(a),-1,-1)),-1))

def label_context(a,teacher):
    h=a[:,None].expand(-1,14,-1)
    for _ in range(2):
        q=torch.einsum('bkd,kdf->bkf',h,teacher.query);k=torch.einsum('bkd,kdf->bkf',h,teacher.key)
        w=((q*k).sum(-1)/(32**.5)).sigmoid();v=torch.einsum('bkd,kdf->bkf',h,teacher.value)
        msg=w[...,None]*v/w[...,None].clamp_min(1)
        h=h+F.gelu(torch.einsum('bkd,kdf->bkf',torch.cat((h,msg),-1),teacher.message)+teacher.message_bias)
    alpha=(h*teacher.read).sum(-1).add(teacher.read_bias).sigmoid();v=F.gelu(torch.einsum('bkd,kdf->bkf',h,teacher.phi)+teacher.phi_bias)
    pooled=alpha[...,None]*v/alpha[...,None].clamp_min(1)
    return F.gelu(torch.einsum('bkd,kdf->bkf',pooled,teacher.rho)+teacher.rho_bias)

class ImageModel(nn.Module):
    def __init__(self,teacher):
        super().__init__();backbone=torch.hub.load(str(ROOT/'third_party/dinov2'),'dinov2_vitb14_reg',source='local',pretrained=False,verbose=False)
        self.visual=_DinoV2Visual(backbone)
        clear=_extract_state_dict(torch.load(ROOT/'ckpt/CLEAR/best_model.pt',weights_only=True,map_location='cpu'))
        self.visual.load_state_dict({k.removeprefix('visual.'):v for k,v in clear.items() if k.startswith('visual.')},strict=True)
        assert len(backbone.blocks)==12
        for block in backbone.blocks[3:]:block.requires_grad_(False)
        self.encode=copy.deepcopy(teacher.encode).requires_grad_(True)
    def forward(self,images,counts):
        parts=[]
        for im in images.split(CFG['image_chunk']):
            v=self.visual.backbone.forward_features(im)['x_norm_clstoken']
            parts.append(F.normalize(self.visual.projection(v).float(),dim=-1))
        z=torch.cat(parts);study=torch.stack([x.mean(0) for x in z.split(counts)])
        return self.encode(study)

def objective(model,teacher,decoder,images,counts,e,mask,y,labeled,target,score=False):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a=model(images,counts);reconstructed=decoder(a,e.shape[1])
    align=(a.float()-target).square().mean(-1)
    preserve=((reconstructed.float()-e).square().mean(-1)*mask).sum(-1)/mask.sum(-1)
    set_loss=align*0;pred=None
    if any(labeled):
        ids=torch.tensor([i for i,v in enumerate(labeled) if v],device=a.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):c=label_context(a[ids],teacher)
        order=teacher.order(c.float())
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=teacher.classify(c,y[ids],order=order)
        values=F.cross_entropy(logits.float().flatten(0,1),y[ids].flatten(),reduction='none').reshape(-1,14).sum(-1);set_loss=set_loss.index_copy(0,ids,values)
        if score:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):pred=(ids,teacher.classify(c.detach(),order=order).argmax(-1))
    return torch.stack((align,preserve,set_loss),-1),pred

def setup():
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    z=torch.load(ROOT/'cache/clear_text/inputs.pt',weights_only=True,map_location='cpu');rows=z['rows'];key=z['key'];labels=z['labels'];del z
    ck=torch.load(ROOT/CFG['teacher'],weights_only=False,map_location='cpu');assert ck['cache_key']==key and ck['labels']==labels
    teacher=SentenceAttention();teacher.configure_order([r[4] for r in rows if r[1]=='train' and r[4] is not None]);teacher.load_state_dict(ck['model']);teacher.requires_grad_(False).cuda().eval()
    features=np.load(ROOT/'cache/clear_text/sentences.npy',mmap_mode='r')
    df=pd.read_parquet(ROOT/'data/mimic_cxr_study_metadata/studies.parquet',columns=['study_id','images']);images=dict(zip(df.study_id,df.images))
    return teacher,rows,images,features,key,labels

def prepare_report(teacher,rows,features,key):
    import hashlib
    cache=ROOT/'cache/clear_text/stage2_cls_report.pt';signature=hashlib.sha256((ROOT/CFG['teacher']).read_bytes()).hexdigest()
    decoder=ReportDecoder().cuda();lookup={r[0]:i for i,r in enumerate(rows)}
    if cache.exists():
        saved=torch.load(cache,weights_only=False,map_location='cpu')
        assert saved['cache_key']==key and saved['teacher_sha']==signature
        if saved.get('complete'):
            decoder.load_state_dict(saved['decoder']);decoder.requires_grad_(False).eval();print('REPORT_DECODER_CACHE',saved['best_epoch'],saved['best'],flush=True)
            return decoder,(saved['targets'],lookup)
        del saved
    print('REPORT_TARGETS full report mean of frozen BEST sentence vectors',flush=True)
    x=torch.from_numpy(np.array(features)).cuda();encoded=[]
    with torch.inference_mode():
        for chunk in x.split(8192):encoded.append(teacher.encode(chunk))
        latent=torch.cat(encoded);del encoded;targets=[]
        for start in range(0,len(rows),512):
            groups=[r[2] for r in rows[start:start+512]];n=max(map(len,groups));ids=np.zeros((len(groups),n),dtype=np.int64);mask=np.zeros_like(ids,dtype=bool)
            for j,g in enumerate(groups):ids[j,:len(g)]=g;mask[j,:len(g)]=True
            ids=torch.as_tensor(ids,device='cuda');mask=torch.as_tensor(mask,device='cuda');targets.append((latent[ids]*mask[...,None]).sum(1)/mask.sum(1,keepdim=True))
        targets=torch.cat(targets)
    del latent;torch.cuda.empty_cache();cpu_targets=targets.cpu()
    train=np.array([i for i,r in enumerate(rows) if r[1]=='train']);valid=np.array([i for i,r in enumerate(rows) if r[1]=='validate'])
    # Fixed sentence indices avoid repeated text encoding and CPU/GPU transfers.
    width=max(len(r[2]) for r in rows);sentence_ids=np.zeros((len(rows),width),dtype=np.int64);lengths=[]
    for i,r in enumerate(rows):sentence_ids[i,:len(r[2])]=r[2];lengths.append(len(r[2]))
    sentence_ids=torch.as_tensor(sentence_ids,device='cuda');lengths=np.array(lengths);opt=torch.optim.AdamW(decoder.parameters(),lr=CFG['decoder_lr'],weight_decay=0);best=float('inf');best_epoch=0;history=[];rng=np.random.RandomState(42)
    for epoch in range(1,CFG['decoder_epochs']+1):
        start=time.monotonic();vals=[]
        for indices,training in ((rng.permutation(train),True),(valid,False)):
            decoder.train(training);total=torch.zeros((),device='cuda')
            with torch.set_grad_enabled(training):
                for start_idx in range(0,len(indices),512):
                    idx=indices[start_idx:start_idx+512];n=int(lengths[idx].max());ii=torch.as_tensor(idx,device='cuda');mask=torch.arange(n,device='cuda')[None]<torch.as_tensor(lengths[idx],device='cuda')[:,None];truth=x[sentence_ids[ii,:n]]
                    with torch.autocast('cuda',dtype=torch.bfloat16):pred=decoder(targets[ii],n)
                    loss=(((pred.float()-truth).square().mean(-1)*mask).sum(-1)/mask.sum(-1)).mean()
                    if training:opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    total+=loss.detach()*len(idx)
            vals.append((total/len(indices)).item())
        improved=vals[1]<best
        if improved:best=vals[1];best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in decoder.state_dict().items()}
        history.append(dict(epoch=epoch,train_mse=vals[0],valid_mse=vals[1]));print('REPORT_DECODER',epoch,'train_mse',vals[0],'valid_mse',vals[1],'best_epoch',best_epoch,'seconds',round(time.monotonic()-start,2),flush=True)
        if improved:torch.save(dict(cache_key=key,teacher_sha=signature,targets=cpu_targets,decoder=best_state,best=best,best_epoch=best_epoch,history=history,complete=False),cache)
        if epoch-best_epoch>=CFG['decoder_patience']:break
    decoder.load_state_dict(best_state);decoder.requires_grad_(False).eval()
    torch.save(dict(cache_key=key,teacher_sha=signature,targets=cpu_targets,decoder=best_state,best=best,best_epoch=best_epoch,history=history,complete=True),cache)
    print('REPORT_DECODER_READY',best_epoch,best,flush=True)
    del x,targets,sentence_ids,opt;torch.cuda.empty_cache()
    return decoder,(cpu_targets,lookup)

def save_plot(history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (OUT/'metric.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,k in zip(axes,('total','set','macro_f1')):
        for split in ('train','valid'):
            col=f'{split}_{k}'
            if col in history[0]:ax.plot([r['epoch'] for r in history],[r[col] for r in history],label=split)
        ax.set(xlabel='Epoch',ylabel=k);ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'metric.png',dpi=140);plt.close(fig)

def main():
    assert (IMAGE_CACHE/'complete').exists(),'Build code/cache_stage2_images.py first'
    resume=OUT/'last.pt'
    if OUT.exists() and any(OUT.iterdir()) and not resume.exists():raise FileExistsError(OUT)
    teacher,rows,images,features,key,labels=setup()
    decoder,targets=prepare_report(teacher,rows,features,key)
    model=ImageModel(teacher).cuda()
    datasets={s:Studies([r for r in rows if r[1]==s],images,features,targets) for s in ('train','validate')}
    loaders={s:DataLoader(d,batch_sampler=StudyBatches(d,s=='train'),num_workers=4,collate_fn=collate,pin_memory=True,persistent_workers=True,prefetch_factor=2) for s,d in datasets.items()}
    opt=torch.optim.AdamW([{'params':model.visual.parameters(),'lr':CFG['image_lr']},{'params':model.encode.parameters(),'lr':CFG['projection_lr']}],weight_decay=0)
    OUT.mkdir(exist_ok=True);history=[];best=float('inf');best_epoch=0;print('START',CFG,{s:len(d) for s,d in datasets.items()},flush=True)
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        assert state['config']==CFG and state['cache_key']==key and state['labels']==labels
        history,best,best_epoch=state['metrics'],state['best'],state['best_epoch']
        assert len(history)==history[-1]['epoch']==state['epoch']
        if len(history)-best_epoch>=CFG['patience']:return
        model.load_state_dict(state['model'])
        decoder.load_state_dict(state['report_decoder'])
        opt.load_state_dict(state['optimizer'])
        loaders['train'].batch_sampler.epoch=len(history)
        print('RESUME',state['epoch'],'best_epoch',best_epoch,'valid_total',best,flush=True)
        del state
    for epoch in range(len(history)+1,CFG['epochs']+1):
        started=time.monotonic();row=dict(epoch=epoch)
        for split,loader in loaders.items():
            training=split=='train';model.train(training);sums=torch.zeros(3,device='cuda');cm=torch.zeros(14,4,4,device='cuda',dtype=torch.long);labeled_count=0;done=0;last=time.monotonic();timed=None;last_done=0;opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
            with torch.set_grad_enabled(training):
                for step,(sid,img,counts,e,emask,y,labeled,target) in enumerate(loader):
                    if timed is None:timed=time.monotonic();last=timed
                    img=prepare_images(img);e=e.cuda(non_blocking=True);emask=emask.cuda(non_blocking=True);y=y.cuda(non_blocking=True);target=target.cuda(non_blocking=True)
                    losses,pred=objective(model,teacher,decoder,img,counts,e,emask,y,labeled,target,score=not training)
                    if training:
                        size=min(CFG['batch'],len(datasets[split])-(done//CFG['batch'])*CFG['batch']);(losses.sum()/size).backward()
                    done+=len(sid);labeled_count+=sum(labeled);sums+=losses.detach().sum(0)
                    if training and (done%CFG['batch']==0 or done==len(datasets[split])):opt.step();opt.zero_grad(set_to_none=True)
                    if pred is not None:
                        ids,p=pred;cm+=torch.bincount((torch.arange(14,device='cuda')[None]*16+y[ids]*4+p).flatten(),minlength=224).reshape(14,4,4)
                    if step==0 or time.monotonic()-last>=60:
                        torch.cuda.synchronize();now=time.monotonic();vals=(sums/done).tolist()
                        if not np.isfinite(vals).all():raise FloatingPointError((sid,vals))
                        print('PROGRESS',epoch,split,done,len(datasets[split]),'losses',vals,'study_per_sec',round((done-last_done)/(now-last),3),'elapsed_sec',round(now-timed,2),'images',len(img),'actual_batch',len(sid),'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True);last=now;last_done=done
            vals=(sums/torch.tensor([done,done,max(labeled_count,1)],device='cuda')).tolist()
            prefix='train' if training else 'valid'
            row.update({f'{prefix}_{k}':v for k,v in zip(('align','preserve','set'),vals)});row[f'{prefix}_total']=sum(vals)
            if not training:
                tp=cm.diagonal(dim1=-2,dim2=-1);den=cm.sum(-1)+cm.sum(-2);row['valid_macro_f1']=torch.where(den>0,2*tp/den,0).mean().item()
        row['epoch_seconds']=time.monotonic()-started;history.append(row);improved=row['valid_total']<best;best=min(best,row['valid_total'])
        if improved:best_epoch=epoch
        state=dict(model=model.state_dict(),report_decoder=decoder.state_dict(),optimizer=opt.state_dict(),epoch=epoch,config=CFG,labels=labels,cache_key=key,best=best,best_epoch=best_epoch,metrics=history)
        torch.save(state,OUT/'last.pt')
        if improved:torch.save(state,OUT/'best.pt')
        save_plot(history);print('RESULT',row,flush=True)
        if epoch-best_epoch>=CFG['patience']:
            print('EARLY_STOP','epoch',epoch,'best_epoch',best_epoch,'valid_total',best,flush=True);break
if __name__=='__main__':main()
