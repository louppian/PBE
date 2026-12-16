import hashlib,pickle,time
import STAGE2_TEMP as s
import numpy as np
import torch

OUT=s.ROOT/'cache/clear_cls_fp32'

def signature():
    return tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (s.ROOT/'ckpt/CLEAR/best_model.pt',s.IMAGE_CACHE/'manifest.pkl'))

@torch.no_grad()
def main():
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    key=signature()
    if (OUT/'complete').exists():
        assert (OUT/'complete').read_text()==str(key)
        return
    with (s.IMAGE_CACHE/'manifest.pkl').open('rb') as f:groups=pickle.load(f)['groups']
    n=sum(map(len,groups.values()))
    assert n==int((s.IMAGE_CACHE/'complete').read_text())
    backbone=s.torch.hub.load(str(s.ROOT/'third_party/dinov2'),'dinov2_vitb14_reg',source='local',pretrained=False,verbose=False)
    visual=s._DinoV2Visual(backbone)
    weights=s._extract_state_dict(torch.load(s.ROOT/'ckpt/CLEAR/best_model.pt',weights_only=True,map_location='cpu'))
    visual.load_state_dict({k.removeprefix('visual.'):v for k,v in weights.items() if k.startswith('visual.')})
    backbone.requires_grad_(False).eval().cuda()
    cls=torch.empty((n,768),device='cuda')
    ids=[];start=last=time.monotonic()
    print('START',n,key,flush=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for (path,group),refs in sorted(groups.items()):
            raw=s.read_group(path,group)
            indices=sorted(refs)
            for j in range(0,len(indices),32):
                idx=indices[j:j+32]
                images=s.prepare_images(torch.from_numpy(raw[idx])[:,None])
                v=backbone.forward_features(images)['x_norm_clstoken']
                cls[len(ids):len(ids)+len(idx)].copy_(v)
                ids.extend(refs[i] for i in idx)
            if last==start or time.monotonic()-last>=30:
                torch.cuda.synchronize();last=time.monotonic()
                print('CLS',len(ids),n,'images/s',round(len(ids)/(last-start),2),flush=True)
    assert len(set(ids))==n and torch.isfinite(cls).all()
    np.save(OUT/'cls.npy',cls.cpu().numpy())
    with (OUT/'ids.pkl').open('wb') as f:pickle.dump(ids,f)
    (OUT/'complete').write_text(str(key))
    print('COMPLETE',n,time.monotonic()-start,flush=True)

if __name__=='__main__':main()
