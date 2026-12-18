from pathlib import Path
import sys,re,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
from transformers import BertConfig,BertModel,BertTokenizer
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'src'),str(ROOT/'code/vendor/mimic_cxr')]
from models.bert_labeler import bert_labeler
from constants import CONDITIONS
import section_parser as sp
torch.set_num_threads(8)
torch.manual_seed(42)
path=HERE/'weights/chexbert.pth'
digest=hashlib.sha256(path.read_bytes()).hexdigest()
assert digest=='6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1',digest
state=torch.load(path,map_location='cpu',weights_only=True)
state=state.get('model_state_dict',state)
state={k.removeprefix('module.'):v for k,v in state.items()}
cfg=BertConfig.from_pretrained(HERE/'weights/bert-base-uncased',local_files_only=True)
with patch('models.bert_labeler.BertModel.from_pretrained',side_effect=lambda *a,**k:BertModel(cfg)):
    model=bert_labeler()
model.load_state_dict(state,strict=True);model.cuda().eval()
tokenizer=BertTokenizer(vocab_file=str(HERE/'weights/bert-base-uncased/vocab.txt'),do_lower_case=True)
df=pd.read_parquet(ROOT/'data/mimic_cxr_study_metadata/studies.parquet',columns=['study_id','split','report_raw','chexpert'])
df=df[df.split=='test'].reset_index(drop=True)
names,indices=sp.custom_mimic_cxr_rules()
texts=[]
for row in df.itertuples():
    sid='s'+str(row.study_id);text=row.report_raw
    if sid in indices:
        begin,end=indices[sid];text=text[begin:end]
    else:
        sections,heads,_=sp.section_text(text)
        candidates=[names[sid]] if sid in names else ['impression','findings','last_paragraph','comparison']
        selected=next((len(heads)-1-heads[::-1].index(h) for h in candidates if h in heads),None)
        assert selected is not None,sid
        text=sections[selected].strip()
    texts.append(re.sub(r'\s+',' ',text).strip())
truth=np.array([[1 if row[name]==1 else 2 if row[name]==0 else 3 if row[name]==-1 else 0 for name in CONDITIONS] for row in df.chexpert])
prediction=[];start=time.monotonic()
with torch.inference_mode():
    for i in range(0,len(texts),64):
        tokens=tokenizer(texts[i:i+64],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
        prediction.append(torch.stack([v.argmax(-1) for v in model(tokens['input_ids'],tokens['attention_mask'])],1).cpu().numpy())
        if i%640==0:print('CheXbert',min(i+64,len(texts)),len(texts),round(time.monotonic()-start,1),flush=True)
prediction=np.concatenate(prediction)
values=[]
for i,name in enumerate(CONDITIONS):
    a=truth[:,i]==1;b=prediction[:,i]==1;po=(a==b).mean();p=(a.mean()+b.mean())/2;pe=p*p+(1-p)**2;k=(po-pe)/(1-pe);values.append(k)
    print(name,f'{k:.6f}',flush=True)
print('MEAN_14',np.mean(values),'MEDIAN_13',np.median(values[:13]),'IQR_13',np.quantile(values[:13],[.25,.75]),flush=True)
np.savez(ROOT/'tmp/chexbert_test_predictions.npz',study_id=df.study_id.to_numpy(),truth=truth,prediction=prediction,labels=np.array(CONDITIONS))
