"""Run the supplied model unchanged, with observational match/backoff metrics."""
import inspect,textwrap,torch
from torch.nn import functional as F
import train_sentence_dynamic_order_shared as supplied
import train_sentence_subset_scaled as base

# Add one diagnostic assignment; preserve the supplied ordering computation.
source=textwrap.dedent(inspect.getsource(supplied.SentenceAttention.order_from_prediction))
source=source.replace('    return order','    self.matched_length = matched_length.detach()\n    return order')
namespace=dict(supplied.__dict__);exec(source,namespace)
observed_order=namespace['order_from_prediction']
GROUP_FIELDS=('studies','nll','macro_f1','positive_recall','corrected_items','new_errors','changed_items')
EXTRA=tuple(group+'_'+key for group in ('matched','backoff') for key in GROUP_FIELDS)+('mean_matched_length','unseen_state_studies')+tuple('matched_length_'+str(i) for i in range(15))

class Monitored(supplied.SentenceAttention):
    order_from_prediction=observed_order
    def classify(self,c,y=None,order=None):
        logits=super().classify(c,y,order)
        if not hasattr(self,'monitor_totals'):return logits
        if y is not None:
            with torch.no_grad():
                first=self.sentence_logits(c).argmax(-1)
                nll=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape(-1,14).sum(1)
                self.pending=(y.detach(),first,nll,self.matched_length.clone())
        elif hasattr(self,'pending'):
            with torch.no_grad():
                target,first,nll,length=self.pending;del self.pending
                prediction=logits.argmax(-1);group=(length<14).long();batch=len(c)
                corrected=((first!=target)&(prediction==target)).sum(1)
                new_errors=((first==target)&(prediction!=target)).sum(1)
                changed=(first!=prediction).sum(1)
                values=torch.stack((torch.ones_like(nll),nll,corrected,new_errors,changed),-1)
                self.monitor_totals.index_add_(0,group,values)
                ix=group[:,None]*224+torch.arange(14,device=c.device)[None]*16+target*4+prediction
                self.monitor_conf+=torch.bincount(ix.flatten(),minlength=448).reshape(2,14,4,4)
                self.monitor_lengths+=torch.bincount(length,minlength=15)
                supported=self.state_support[torch.arange(14,device=c.device)[None],first]
                self.monitor_unseen+=(supported==0).any(1).sum()
                if not self.training:self.monitor_examples.append((first,prediction,target,length,nll))
        return logits

original_epoch=base.epoch
original_metrics=base.METRICS

def monitored_epoch(model,indices,rows,x,opt=None):
    model.monitor_totals=torch.zeros(2,5,device=x.device)
    model.monitor_conf=torch.zeros(2,14,4,4,device=x.device,dtype=torch.long)
    model.monitor_lengths=torch.zeros(15,device=x.device,dtype=torch.long)
    model.monitor_unseen=torch.zeros((),device=x.device,dtype=torch.long)
    model.monitor_examples=[]
    result=original_epoch(model,indices,rows,x,opt)
    cm=model.monitor_conf;tp=cm.diagonal(dim1=-2,dim2=-1).float()
    f1=(2*tp/(cm.sum(-1)+cm.sum(-2)).clamp_min(1)).mean((1,2))
    positive=tp[:,:,0].sum(1)/cm[:,:,0,:].sum((1,2)).clamp_min(1)
    totals=model.monitor_totals;den=totals[:,0].clamp_min(1)
    values=torch.stack((totals[:,0],totals[:,1]/den,f1,positive,totals[:,2],totals[:,3],totals[:,4]),-1).flatten()
    lengths=model.monitor_lengths
    mean=(lengths*torch.arange(15,device=x.device)).sum()/lengths.sum().clamp_min(1)
    extra=torch.cat((values,mean[None],model.monitor_unseen[None],lengths)).cpu().tolist()
    if opt is None:
        model.validation_epoch=getattr(model,'validation_epoch',0)+1
        print('MATCH_MONITOR',model.validation_epoch,dict(zip(EXTRA,extra)),flush=True)
        if model.validation_epoch==1 or model.validation_epoch%5==0:
            records=[rows[i] for i in indices if rows[i][3] and rows[i][4] is not None]
            arrays=[torch.cat([v[k] for v in model.monitor_examples]).cpu() for k in range(5)]
            for matched in (True,False):
                ids=((arrays[3]==14) if matched else (arrays[3]<14)).nonzero().flatten()[:2]
                for j in ids.tolist():
                    differences=(arrays[0][j]!=arrays[1][j]).nonzero().flatten().tolist()
                    changes=[(i,arrays[0][j,i].item(),arrays[1][j,i].item(),arrays[2][j,i].item()) for i in differences]
                    print('MATCH_SAMPLE',records[j][0],'full_train_match',matched,'initial_supported_length',arrays[3][j].item(),'joint_nll',arrays[4][j].item(),'label_initial_final_truth',changes,flush=True)
    del model.monitor_totals;model.monitor_examples=[]
    return result+extra

if __name__=='__main__':
    original_load=base.load
    def load():
        rows,labels,x,key=original_load();train_y=[r[4] for r in rows if r[1]=='train' and r[4] is not None]
        class ConfiguredModel(Monitored):
            def __init__(self):
                super().__init__();self.configure_order(train_y)
                self.state_support=self.weighted_states.sum(0).reshape(14,4).to(x.device)
        base.SentenceAttention=ConfiguredModel
        print('SUPPLIED_SHARED_BACKOFF train_frequency_rows',len(train_y),'match=all14 sentence-only predicted states jointly observed in train; backoff=shorter supported subset; state indices 0=positive 1=negative 2=uncertain 3=unmentioned',flush=True)
        return rows,labels,x,key
    base.load=load;base.epoch=monitored_epoch;base.METRICS=original_metrics+EXTRA
    base.OUT=base.ROOT/'results/sentence_subset_greedy_frequency_shared_backoff'
    base.CFG=dict(base.CFG,head='one shared 120 -> 128 -> 4',order='supplied global-pair greedy expansion with observed-subset backoff',initialization='from scratch',frequency_source='train nonmissing original label rows only',monitor='matched=all14 zero-prefix prediction observed in train; backoff=shorter matched subset; subgroup NLL uses truth prefix, F1 uses predicted prefix',source_file='train_sentence_dynamic_order_shared.py',source_sha256='C4CADA640744E63D226FA00B2C1E9A5DFFF706EC4E72EDA9276DC1FCEF6F3852')
    base.main()
