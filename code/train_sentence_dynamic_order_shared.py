"""Input-dependent label order from train subset frequencies; shared state head and observed-subset backoff."""
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_sentence_subset_scaled as base

def subset_backoff(prediction, prefix, state_rows, all_rows):
    """Keep the largest supported context, then choose by training frequency."""
    order = list(prefix)
    context = tuple(prefix)
    remaining = [label for label in range(len(prediction)) if label not in order]
    matches = [state_rows[label][state] for label, state in enumerate(prediction)]
    while remaining:
        best_count = 0
        best_label = None
        best_context = ()
        for size in range(len(context), -1, -1):
            for subset in combinations(sorted(context), size):
                rows = all_rows
                for label in subset:
                    rows &= matches[label]
                if not rows:
                    continue
                for label in remaining:
                    count = (rows & matches[label]).bit_count()
                    if count > best_count or (
                        count == best_count > 0 and label < best_label
                    ):
                        best_count = count
                        best_label = label
                        best_context = subset
            if best_label is not None:
                break
        if best_label is None:
            order.extend(remaining)
            break
        order.append(best_label)
        remaining.remove(best_label)
        context = (*best_context, best_label)
    return order


class SentenceAttention(base.SentenceAttention):
    def __init__(self):
        super().__init__()
        del self.head
        self.head = nn.Sequential(nn.Linear(120, 128), nn.GELU(), nn.Linear(128, 4))

    def configure_order(self,train_y):
        train_array = np.asarray(train_y, dtype=np.int64)
        # Each bit represents one training study, including repeated label vectors.
        self.state_rows = tuple(
            tuple(
                int.from_bytes(np.packbits(column == state, bitorder='little').tobytes(), 'little')
                for state in range(4)
            )
            for column in train_array.T
        )
        self.all_rows = (1 << len(train_array)) - 1
        patterns,counts=torch.unique(torch.as_tensor(train_array),dim=0,return_counts=True)
        encoded=F.one_hot(patterns,4).flatten(1).float()
        pairs=torch.combinations(torch.arange(14),r=2)
        joint=(encoded.T@(encoded*counts[:,None])).reshape(14,4,14,4)
        self.register_buffer('patterns',patterns)
        self.register_buffer('pattern_counts',counts)
        self.register_buffer('weighted_states',encoded*counts[:,None])
        self.register_buffer('pairs',pairs)
        self.register_buffer('pair_counts',joint[pairs[:,0],:,pairs[:,1],:])

    def sentence_logits(self,c):
        return self.head(torch.cat((c, c.new_zeros((*c.shape[:-1], 56))), dim=-1))

    @torch.no_grad()
    def order_from_prediction(self,prediction):
        b=len(prediction);device=prediction.device;batch=torch.arange(b,device=device)
        scores=self.pair_counts[torch.arange(len(self.pairs),device=device)[None],prediction[:,self.pairs[:,0]],prediction[:,self.pairs[:,1]]]
        best=scores.argmax(-1);active=scores[batch,best]>0
        first=torch.where(active[:,None],self.pairs[best],torch.tensor([0,1],device=device)[None])
        selected=torch.zeros(b,14,device=device,dtype=torch.bool).scatter(1,first,True)
        compatible=(self.patterns[:,first[:,0]].T==prediction.gather(1,first[:,0:1]))&(self.patterns[:,first[:,1]].T==prediction.gather(1,first[:,1:2]))
        order=[first[:,0],first[:,1]]
        matched_length = active.long() * 2
        for _ in range(2,14):
            counts=(compatible.float()@self.weighted_states).reshape(b,14,4)
            score=counts.gather(2,prediction[...,None]).squeeze(-1).masked_fill(selected,-1)
            candidate=score.argmax(-1);active=active&(score[batch,candidate]>0)
            matched_length += active.long()
            fallback=(~selected).long().argmax(-1);label=torch.where(active,candidate,fallback)
            order.append(label);selected.scatter_(1,label[:,None],True)
            compatible=compatible&(self.patterns[:,label].T==prediction.gather(1,label[:,None]))
        order = torch.stack(order, dim=1)
        needs_backoff = (matched_length < order.shape[1]).nonzero(as_tuple=True)[0]
        if needs_backoff.numel():
            inputs = torch.cat(
                (prediction[needs_backoff], order[needs_backoff], matched_length[needs_backoff, None]),
                dim=1,
            ).tolist()
            backed_off = [
                subset_backoff(row[:14], row[14:14 + row[-1]], self.state_rows, self.all_rows)
                for row in inputs
            ]
            order[needs_backoff] = torch.as_tensor(backed_off, device=device, dtype=order.dtype)
        return order

    @torch.no_grad()
    def order(self,c):
        return self.order_from_prediction(self.sentence_logits(c).argmax(-1))

    def classify(self,c,y=None,order=None):
        if order is None:order=self.order(c)
        batch=torch.arange(len(c),device=c.device);prefix=c.new_zeros(len(c),14,4);outputs=[]
        for step in range(14):
            label=order[:,step]
            inputs=torch.cat((c[batch,label],prefix.flatten(1)),-1)
            logits = self.head(inputs)
            outputs.append(logits)
            state=logits.argmax(-1) if y is None else y[batch,label]
            prefix=prefix.clone();prefix[batch,label]=F.one_hot(state,4).to(c.dtype)
        ordered=torch.stack(outputs,1)
        return ordered.gather(1,order.argsort(-1)[...,None].expand(-1,-1,4))

if __name__=='__main__':
    original_load=base.load
    def load():
        rows,labels,x,key=original_load()
        train_y=[r[4] for r in rows if r[1]=='train' and r[4] is not None]
        class ConfiguredModel(SentenceAttention):
            def __init__(self):
                super().__init__();self.configure_order(train_y)
        base.SentenceAttention=ConfiguredModel
        print('ORDER: global observed pair frequency -> matched-set expansion with subset backoff; ties by label ID; zero-prefix shared head; train rows',len(train_y),flush=True)
        return rows,labels,x,key
    base.load=load
    base.OUT=base.ROOT/'results/sentence_subset_greedy_frequency_shared_backoff'
    base.CFG=dict(base.CFG,head='one shared head, 120 -> 128 -> 4; fixed label-ID prefix',initialization='from scratch, baseline configuration of F1 0.7757',order='global most frequent matching pair, then most frequent matching observed one-label extension',ordering_prediction='shared head with all-zero prefix',prefix='fixed original label-ID state slots',ties='ascending label ID',stop_expansion='keep largest supported context, then maximize empirical joint frequency; label ID fallback for unseen states',frequency_source='train original nonmissing label rows only')
    base.main()
