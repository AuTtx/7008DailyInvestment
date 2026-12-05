"""Graph Transformer guided exact portfolio search. Run from repository root."""
import argparse
import heapq
import itertools
import json
import time
from pathlib import Path

import torch
from torch import nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import daily_experiment as lab

ROOT = Path(__file__).resolve().parent.parent


def graph(prices, meta):
    returns, candidates, *_ = lab.screen(prices, meta)
    names = sorted(candidates.index)
    r = returns[names]
    features = []
    for days in (5, 20, 60):
        tail = r.tail(days)
        features.extend([tail.std().to_numpy()*np.sqrt(252),
                         np.sqrt(tail.clip(upper=0).pow(2).mean().to_numpy()*252),
                         (1+tail).prod().to_numpy()-1])
    x = np.stack(features, axis=1)
    sectors = candidates.loc[names, 'sector'].to_numpy()
    edge = np.stack([r.tail(20).corr().to_numpy(), r.tail(60).corr().to_numpy(),
                     (sectors[:, None] == sectors[None, :]).astype(float)], axis=-1)
    return names, x, edge, lab.shrunk_cov(r.to_numpy()), r.tail(60).std().to_numpy(), sectors


def exact_table(cov, sd, sectors):
    ids = np.array(list(itertools.combinations(range(len(sd)), 5)))
    w = 1/sd[ids]
    w /= w.sum(axis=1, keepdims=True)
    counts = (sectors[ids][:, None, :] == sectors[ids][:, :, None]).sum(axis=2).max(axis=1)
    valid = (w.max(axis=1) <= .30) & (counts <= 2)
    ids, w = ids[valid], w[valid]
    for combination in ids:
        assert lab.portfolio_weights(combination, sd, sectors) is not None
    risks = np.sqrt(252*np.einsum('bi,bij,bj->b', w, cov[ids[:,:,None],ids[:,None,:]], w))
    targets = {}
    for combo, risk in zip(ids, risks):
        for size in range(1, 6):
            for subset in itertools.combinations(combo, size):
                targets[subset] = min(targets.get(subset, np.inf), risk)
    return ids, w, risks, targets


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(64), nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.edge = nn.Linear(3, 4)
        self.out = nn.Linear(64, 64)
        self.ff = nn.Sequential(nn.Linear(64,128), nn.GELU(), nn.Linear(128,64))

    def forward(self, x, edge):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b,n,3,4,16).permute(2,0,3,1,4)
        attention = ((q @ k.transpose(-1,-2))/4 + self.edge(edge).permute(0,3,1,2)).softmax(-1)
        x = x + self.out((attention @ v).transpose(1,2).reshape(b,n,64))
        return x + self.ff(self.norm2(x))


class PortfolioTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(10,64)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.head = nn.Sequential(nn.Linear(192,64), nn.GELU(), nn.Linear(64,1))

    def forward(self, features, edges, held):
        x = self.input(torch.cat([features,held.unsqueeze(-1)],dim=-1))
        for block in self.blocks:
            x = block(x,edges)
        pool = (x*held.unsqueeze(-1)).sum(1)/held.sum(1,keepdim=True).clamp_min(1)
        context = x.mean(1)
        return self.head(torch.cat([x,pool[:,None].expand_as(x),context[:,None].expand_as(x)],-1)).squeeze(-1)


def state_examples(targets, rng, count):
    states = [()] + [s for s in targets if len(s) < 5]
    chosen = [states[i] for i in rng.choice(len(states), min(count,len(states)),replace=False)]
    held, labels = [], []
    for state in chosen:
        mask = np.zeros(20, np.float32)
        mask[list(state)] = 1
        y = np.full(20,np.nan,np.float32)
        for j in range(20):
            if j not in state:
                y[j] = targets.get(tuple(sorted((*state,j))), np.nan)*100
        held.append(mask)
        labels.append(y)
    return np.array(held), np.array(labels)


def predict(model, x, edge, held, device):
    result = []
    with torch.no_grad():
        for start in range(0,len(held),128):
            mask = torch.tensor(held[start:start+128],device=device)
            result.append(model(torch.tensor(x,device=device).expand(len(mask),-1,-1),
                                torch.tensor(edge,device=device).expand(len(mask),-1,-1,-1),mask).cpu().numpy()/100)
    return np.concatenate(result)


def run(epochs=150, budget=2700):
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = ROOT/'reports'/'graph_transformer'
    out.mkdir(parents=True,exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    prices, meta = lab.read_history(ROOT/'data')
    snapshots = []
    # Rebuild candidates at each date; fixed archive membership/liquidity metadata is disclosed.
    for end in range(253,len(prices)-1):
        data = graph(prices.iloc[:end+1],meta)
        if len(data[0]) != 20:
            continue
        ids,w,risk,targets = exact_table(*data[3:])
        held,y = state_examples(targets,rng,256)
        snapshots.append((str(prices.index[end].date()),data[1],data[2],held,y))
    split = int(len(snapshots)*.8)
    center = np.concatenate([s[1] for s in snapshots[:split]]).mean(0)
    scale = np.concatenate([s[1] for s in snapshots[:split]]).std(0).clip(1e-6)
    def pack(rows):
        return [torch.tensor(np.concatenate(values),device=device) for values in zip(*[
            (np.broadcast_to(((x-center)/scale).astype(np.float32),(len(h),20,9)),
             np.broadcast_to(e.astype(np.float32),(len(h),20,20,3)),h,y)
            for _,x,e,h,y in rows])]
    train, validation = pack(snapshots[:split]), pack(snapshots[split:])
    model = PortfolioTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    best, stale, history = np.inf, 0, []
    for epoch in range(epochs):
        model.train()
        losses=[]
        for index in torch.randperm(len(train[0]),device=device).split(128):
            x,e,h,y = [v[index] for v in train]
            prediction = model(x,e,h)
            valid = torch.isfinite(y)
            loss = nn.functional.huber_loss(prediction[valid],y[valid],delta=1.)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            losses_val=[]
            correct=[]
            for start in range(0,len(validation[0]),128):
                x,e,h,y = [v[start:start+128] for v in validation]
                p = model(x,e,h)
                valid=torch.isfinite(y)
                losses_val.append((nn.functional.huber_loss(p[valid],y[valid]).item(),valid.sum().item()))
                correct.extend((p.masked_fill(~valid,float('inf')).argmin(1)==y.nan_to_num(nan=float('inf')).argmin(1)).cpu().tolist())
            val=sum(a*b for a,b in losses_val)/sum(b for _,b in losses_val)
        history.append(dict(epoch=epoch+1,train_loss=np.mean(losses),validation_loss=val,top1=np.mean(correct)))
        if val < best:
            best,stale=val,0
            checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_epoch=epoch+1
        else:
            stale+=1
        if epoch%10==0:
            print(f'epoch {epoch+1} validation {val:.5f} top1 {np.mean(correct):.3f}',flush=True)
        if stale>=20 or time.monotonic()-started>budget:
            break
    model.load_state_dict(checkpoint)
    torch.save(dict(state_dict=checkpoint,center=center.tolist(),scale=scale.tolist(),epoch=best_epoch),ROOT/'models'/'graph_transformer.pt')
    names,x,e,cov,sd,sectors = graph(prices,meta)
    ids,weights,risks,targets = exact_table(cov,sd,sectors)
    states=[()]+[s for s in targets if len(s)<5]
    masks=np.zeros((len(states),20),np.float32)
    for i,state in enumerate(states):
        masks[i,list(state)]=1
    x=((x-center)/scale).astype(np.float32)
    e=e.astype(np.float32)
    scores=predict(model,x,e,masks,device)
    score_map=dict(zip(states,scores))
    # A full-universe eigenvalue gives a conservative, valid bound for every completion.
    lower=np.sqrt(252*max(0,np.linalg.eigvalsh(cov)[0])/5)
    table={tuple(c):(float(r),w) for c,r,w in zip(ids,risks,weights)}
    queue=[(0.,())]
    visited={()}
    incumbent=np.inf
    trace=[]
    evaluations=0
    while queue:
        _,state=heapq.heappop(queue)
        if lower>incumbent:
            continue
        if len(state)==5:
            if state not in table:
                continue
            risk,w=table[state]
            evaluations+=1
            if risk<incumbent:
                incumbent,best_state,best_weights=risk,state,w
                trace.append(dict(evaluated=evaluations,risk=risk,stocks=','.join(names[i] for i in state)))
            continue
        for j in range(20):
            child=tuple(sorted((*state,j)))
            if j in state or child in visited:
                continue
            visited.add(child)
            if child not in targets:
                continue
            heapq.heappush(queue,(float(score_map[state][j]),child))
    np.testing.assert_allclose(incumbent,risks.min(),atol=1e-12)
    assert lower <= risks.min() + 1e-12
    shuffled = graph(prices[prices.columns[::-1]], meta.iloc[::-1])
    assert shuffled[0] == names
    np.testing.assert_allclose(shuffled[3], cov)
    original_returns, original_candidates, *_ = lab.screen(prices, meta)
    original = lab.reproduce(original_returns, original_candidates, ROOT/'data')
    selected=pd.DataFrame({'symbol':[names[i] for i in best_state],'weight':best_weights}).sort_values('weight',ascending=False)
    selected.to_csv(out/'selected_stocks.csv',index=False)
    np.testing.assert_allclose(selected.set_index('symbol').weight.sort_index(), original.sort_index())
    # Verify permutation equivariance on the deployed network.
    permutation=rng.permutation(20)
    actual=predict(model,x[permutation],e[permutation][:,permutation],masks[:1,permutation],device)[:,np.argsort(permutation)]
    np.testing.assert_allclose(actual,scores[:1],atol=1e-6)
    np.linalg.cholesky(cov)
    expected={'L','SNA','FE','FRT','LIN'} # acceptance only, after selection completes
    assert set(selected.symbol)==expected
    sna=names.index('SNA')
    four=tuple(i for i in best_state if i!=sna)
    cases=[]
    for j in range(20):
        combo=tuple(sorted((*four,j)))
        if j not in four and combo in table:
            cases.append(dict(symbol=names[j],predicted_risk=score_map[four][j],exact_risk=table[combo][0]))
    case=pd.DataFrame(cases).sort_values('predicted_risk')
    case.to_csv(out/'fifth_seat.csv',index=False)
    pd.DataFrame(history).to_csv(out/'training_curve.csv',index=False)
    pd.DataFrame(trace).to_csv(out/'search_trace.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4))
    case.set_index('symbol')[['predicted_risk','exact_risk']].mul(100).plot.bar(ax=ax)
    ax.set_ylabel('Annualized portfolio volatility (%)')
    fig.tight_layout(); fig.savefig(out/'fifth_seat.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.step([t['evaluated'] for t in trace],[t['risk']*100 for t in trace],where='post')
    ax.set(xlabel='Exact feasible portfolio evaluations',ylabel='Best annualized volatility (%)')
    fig.tight_layout(); fig.savefig(out/'search_trace.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    pd.DataFrame(history).set_index('epoch')[['train_loss','validation_loss']].plot(ax=ax)
    ax.set_ylabel('Huber loss (percentage-point targets)')
    fig.tight_layout(); fig.savefig(out/'training_curve.png',dpi=160); plt.close(fig)
    metrics=dict(device=device,parameters=sum(p.numel() for p in model.parameters()),elapsed_seconds=time.monotonic()-started,
                 best_epoch=best_epoch,validation=history[best_epoch-1],training_windows=split,validation_windows=len(snapshots)-split,
                 last_training_date=snapshots[split-1][0],first_validation_date=snapshots[split][0],
                 exact_risk=incumbent,feasible_combinations=len(ids),evaluated=evaluations,first_optimum_evaluation=trace[-1]['evaluated'],
                 sna_predicted_rank=int(np.flatnonzero(case.symbol.to_numpy()=='SNA')[0]+1),lower_bound=lower,
                 pruning='Conservative eigenvalue bound; search may evaluate all feasible portfolios.',
                 data_scope='Fixed archived membership, turnover and split metadata; historical risk-formula imitation, chronological window validation.')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(selected.to_string(index=False));print(json.dumps(metrics,indent=2),flush=True)
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=150)
    parser.add_argument('--budget',type=int,default=2700)
    args=parser.parse_args()
    run(args.epochs,args.budget)
