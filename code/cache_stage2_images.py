"""Cache the exact CLEAR RGB bicubic resize, storing equal RGB channels once."""
import os,time,pickle
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import imagecodecs
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA_ROOT=Path('D:/Oblique/data/mimic-cxr-jpg-2.1.0-archives')
CACHE=ROOT/'cache/clear_images_448'

@lru_cache(maxsize=32)
def parquet(path):return pq.ParquetFile(DATA_ROOT/Path(path).name)

def build_group(task):
    path,group,refs=task;dest=CACHE/Path(path).stem/f'{group:06d}.npy'
    if dest.exists():
        array=np.load(dest,mmap_mode='r')
        assert array.shape==(max(refs)+1,448,448) and array.dtype==np.uint8
        return len(refs),0
    raw=parquet(path).read_row_group(group,columns=['dicom_id','jxl'],use_threads=False).to_pylist()
    array=np.zeros((max(refs)+1,448,448),dtype=np.uint8)
    for idx,dicom in refs.items():
        assert raw[idx]['dicom_id']==dicom
        image=imagecodecs.jpegxl_decode(raw[idx]['jxl'],numthreads=1)
        assert image.dtype==np.uint8,(dicom,image.dtype)
        if image.ndim==3:
            assert image.shape[-1]==3 and np.array_equal(image[...,0],image[...,1]) and np.array_equal(image[...,0],image[...,2]),dicom
            image=image[...,0]
        assert image.ndim==2,(dicom,image.shape)
        array[idx]=np.asarray(Image.fromarray(image).resize((448,448),Image.Resampling.BICUBIC))
    temporary=dest.with_suffix('.partial')
    with temporary.open('wb') as f:np.save(f,array)
    os.replace(temporary,dest)
    return len(refs),array.nbytes

def main():
    CACHE.mkdir(exist_ok=True);groups={}
    df=pd.read_parquet(ROOT/'data/mimic_cxr_study_metadata/studies.parquet',columns=['images'])
    for refs in df.images:
        for ref in refs:
            key=(ref['parquet_path'],int(ref['row_group']));idx=int(ref['row_in_group'])
            existing=groups.setdefault(key,{}).setdefault(idx,ref['dicom_id']);assert existing==ref['dicom_id']
    for path,_ in groups:(CACHE/Path(path).stem).mkdir(exist_ok=True)
    tasks=[(path,group,refs) for (path,group),refs in sorted(groups.items())]
    print('START',len(tasks),'groups',sum(len(t[2]) for t in tasks),'images','workers',16,flush=True)
    start=last=time.monotonic();done=written=0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for n,(count,size) in enumerate(pool.map(build_group,tasks),1):
            done+=count;written+=size;now=time.monotonic()
            if now-last>=30 or n==len(tasks):
                print('CACHE',n,len(tasks),'images',done,'images_sec',round(done/(now-start),2),'GiB',round(written/2**30,2),'seconds',round(now-start,1),flush=True);last=now
    with (CACHE/'manifest.pkl').open('wb') as f:pickle.dump(dict(groups=groups,images=done,size=448,interpolation='PIL RGB BICUBIC',dtype='uint8',channels='identical RGB stored once'),f)
    (CACHE/'complete').write_text(str(done))
    print('COMPLETE',done,'seconds',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':main()
