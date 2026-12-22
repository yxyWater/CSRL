#!/usr/bin/env python3
"""Paper-inspired supervised backbone + support-only linear probe for external ocular lesions.

The paper classifiers are replaced after Base supervised training by a support-only
ridge linear probe, matching the supplied protocol image: support features train a
lightweight classifier and Query is predicted independently. No Query labels are
used for lambda selection or training.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from train_primary_ddp import sample_episode, set_seed

ROOT = Path(__file__).resolve().parents[1]
NORM = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])


def load_weights(path: Path) -> dict:
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    out = {}
    for k, v in state.items():
        k = k.removeprefix('module.')
        # Older torchvision DenseNet checkpoints use dotted parameter names
        # (norm.1/conv.1); torchvision 0.22 uses norm1/conv1.
        for old, new in ((".norm.1", ".norm1"), (".norm.2", ".norm2"),
                         (".conv.1", ".conv1"), (".conv.2", ".conv2")):
            k = k.replace(old, new)
        out[k] = v
    return out


def make_model(name: str, weights: Path, n_classes: int):
    if name == 'densenet121':
        model = models.densenet121(weights=None)
        model.load_state_dict(load_weights(weights), strict=True)
        in_dim = model.classifier.in_features
        model.classifier = nn.Linear(in_dim, n_classes)
        def encode(x):
            x = model.features(x)
            x = F.relu(x, inplace=False)
            return F.adaptive_avg_pool2d(x, 1).flatten(1)
    elif name == 'efficientnet_v2_s':
        model = models.efficientnet_v2_s(weights=None)
        model.load_state_dict(load_weights(weights), strict=True)
        in_dim = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_dim, n_classes)
        def encode(x):
            x = model.features(x)
            x = model.avgpool(x)
            return torch.flatten(x, 1)
    else:
        raise ValueError(name)
    return model, encode, in_dim


def read_split(root: Path, split: str):
    classes = sorted(p.name for p in (root/split).iterdir() if p.is_dir())
    tensors, labels = [], []
    tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORM])
    for y, c in enumerate(classes):
        for p in sorted((root/split/c).iterdir()):
            if p.suffix.lower() not in {'.jpg','.jpeg','.png'} or p.name.startswith('._'):
                continue
            tensors.append(tfm(Image.open(p).convert('RGB'))); labels.append(y)
    return torch.stack(tensors), torch.tensor(labels, dtype=torch.long), classes


def ci(vals):
    x=np.asarray(vals, dtype=np.float64); return float(x.mean()), float(1.96*x.std()/math.sqrt(max(1,len(x))))


def episode_eval(features: Dict[str, torch.Tensor], classes: List[str], shot: int, episodes: int,
                 seed: int, lam: float, n_query: int = 15):
    accs=[]
    for ep in range(episodes):
        support, query, yq = sample_episode(features, classes, 3, shot, n_query,
                                             episode_index=ep, seed=seed)
        X=F.normalize(support, dim=1); Q=F.normalize(query, dim=1)
        Y=F.one_hot(torch.arange(3).repeat_interleave(shot), 3).float()
        gram=X@X.T + lam*torch.eye(X.size(0))
        alpha=torch.linalg.solve(gram, Y)
        pred=(Q@X.T@alpha).argmax(1)
        accs.append(float((pred==yq).float().mean()))
    mean,conf=ci(accs); return {'acc':mean,'ci':conf,'episodes':episodes,'seed':seed,'lambda':lam}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['densenet121','efficientnet_v2_s'])
    p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--data_root',required=True,type=Path)
    p.add_argument('--out_dir',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch_size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max_train_batches',type=int,default=None)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--head_lr',type=float,default=1e-3)
    p.add_argument('--eval_seed',type=int,default=10000); p.add_argument('--test_seed',type=int,default=20000)
    p.add_argument('--val_episodes',type=int,default=1000); p.add_argument('--test_episodes',type=int,default=2000)
    p.add_argument('--lambdas',default='0.0001,0.001,0.01,0.1,1.0,10.0')
    args=p.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    set_seed(args.seed, 0)
    rank_device='npu:0' if hasattr(torch,'npu') and torch.npu.is_available() else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    if str(rank_device).startswith('npu'): torch.npu.set_device(0)
    device=torch.device(rank_device)
    base_x,base_y,base_classes=read_split(args.data_root,'base')
    val_x,_,val_classes=read_split(args.data_root,'val')
    test_x,_,test_classes=read_split(args.data_root,'test')
    model,encode,feature_dim=make_model(args.model,args.weights,len(base_classes)); model.to(device)
    head_prefix='classifier'
    head=[p for n,p in model.named_parameters() if n.startswith(head_prefix)]
    backbone=[p for n,p in model.named_parameters() if not n.startswith(head_prefix)]
    opt=torch.optim.AdamW([{'params':backbone,'lr':args.lr},{'params':head,'lr':args.head_lr}],weight_decay=1e-4)
    loader=DataLoader(TensorDataset(base_x,base_y),batch_size=args.batch_size,shuffle=True,num_workers=0)
    hist=[]
    for epoch in range(1,args.epochs+1):
        model.train(); loss_sum=acc_sum=n=0; started=time.time()
        for step, (x,y) in enumerate(loader):
            if args.max_train_batches is not None and step >= args.max_train_batches:
                break
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); z=encode(x); logits=model.classifier(z)
            loss=F.cross_entropy(logits,y); loss.backward(); opt.step(); loss_sum+=float(loss.detach())*len(y); acc_sum+=int((logits.argmax(1)==y).sum()); n+=len(y)
        rec={'epoch':epoch,'loss':loss_sum/n,'train_acc':acc_sum/n,'seconds':time.time()-started}; hist.append(rec); print(rec,flush=True)
    model.eval(); split_feats={}
    with torch.no_grad():
        for split,x,classes in [('val',val_x,val_classes),('test',test_x,test_classes)]:
            allf=[]
            for i in range(0,len(x),args.batch_size): allf.append(encode(x[i:i+args.batch_size].to(device)).cpu())
            f=torch.cat(allf)
            # tensors are grouped by class in read_split; reconstruct contiguous ranges
            cursor=0; mapping={}
            for c in classes:
                cnt=sum(1 for p in (args.data_root/split/c).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'} and not p.name.startswith('._'))
                mapping[c]=f[cursor:cursor+cnt]; cursor+=cnt
            split_feats[split]=mapping
    lambdas=[float(x) for x in args.lambdas.split(',') if x]
    val_rows={str(shot):[] for shot in (3,5)}; test_rows={}
    for shot in (3,5):
        for lam in lambdas:
            row=episode_eval(split_feats['val'],val_classes,shot,args.val_episodes,args.eval_seed,lam); val_rows[str(shot)].append(row); print('VAL',shot,row,flush=True)
        best=max(val_rows[str(shot)],key=lambda r:(r['acc'],-r['lambda'])); test=episode_eval(split_feats['test'],test_classes,shot,args.test_episodes,args.test_seed,best['lambda']); test_rows[str(shot)]={'selected_val':best,'test':test}; print('TEST',shot,test,flush=True)
    payload={'model':args.model,'paper_adaptation':'supervised Base feature extractor; original classifier replaced by support-only ridge linear probe','weights_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest(),'feature_dim':feature_dim,'base_classes':base_classes,'val_classes':val_classes,'test_classes':test_classes,'epochs':args.epochs,'history':hist,'validation':val_rows,'results':test_rows,'protocol':{'n_way':3,'shots':[3,5],'n_query':15,'val_episodes':args.val_episodes,'test_episodes':args.test_episodes,'eval_seed':args.eval_seed,'test_seed':args.test_seed,'strict_without_replacement':True}}
    payload['args'] = vars(args)
    torch.save(model.state_dict(), args.out_dir / 'backbone.pt')
    (args.out_dir/'paper_linear_probe_results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=str)+'\n', encoding='utf-8')

if __name__=='__main__': main()
