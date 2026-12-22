#!/usr/bin/env python3
"""Train and evaluate the 13 few-shot baselines on one device or with NPU DDP."""
from __future__ import annotations
import argparse,json,os,random,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from episode_feature_cache import EpisodeFeatureCache
from external_baselines import ExternalFewShotModel, RemainingFewShotModel
from train_primary_ddp import EpisodeBank


def set_seed(seed,rank=0):
 random.seed(seed+rank); np.random.seed(seed+rank); torch.manual_seed(seed+rank)


def setup_distributed():
 rank=int(os.environ.get('RANK','0')); local=int(os.environ.get('LOCAL_RANK','0')); world=int(os.environ.get('WORLD_SIZE','1'))
 try: import torch_npu  # noqa
 except Exception as exc:
  if world>1: raise RuntimeError('NPU DDP requires torch_npu') from exc
 if world>1:
  torch.npu.set_device(local); dist.init_process_group('hccl',init_method='env://'); dev=torch.device(f'npu:{local}')
 elif hasattr(torch,'npu') and torch.npu.is_available(): torch.npu.set_device(local); dev=torch.device(f'npu:{local}')
 elif torch.cuda.is_available(): torch.cuda.set_device(local); dev=torch.device(f'cuda:{local}')
 else: dev=torch.device('cpu')
 return rank,local,world,dev


def cleanup():
 if dist.is_available() and dist.is_initialized(): dist.destroy_process_group()


def configure_method(model):
 if isinstance(model,ExternalFewShotModel):
  active={'frn':'frn.','feat':'feat.','msenet':'msenet.'}.get(model.method)
  for name,p in model.named_parameters():
   if name.startswith(('frn.','feat.','msenet.')): p.requires_grad=bool(active and name.startswith(active))
 else:
  active={'relationnet':('map_reduce.','relation.'),'trna':('trna.',),'dsn':('dsn.',),
          'ctx':('ctx.',),'labelprop':('labelprop.',),'deepbdc':('deepbdc.',),
          'qsformer':('qsformer.',),'helavfa':('helavfa.',)}[model.method]
  heads=('map_reduce.','relation.','trna.','dsn.','ctx.','labelprop.','deepbdc.','qsformer.','helavfa.')
  for name,p in model.named_parameters():
   if name.startswith(heads): p.requires_grad=name.startswith(active)
 return model


@torch.no_grad()
def evaluate(model,bank,device,args,rank,world,seed,episodes):
 model.eval(); raw=model.module if isinstance(model,DDP) else model
 totals=torch.zeros(4,device=device,dtype=torch.float32)
 cache = EpisodeFeatureCache.for_evaluation(
     bank, device, raw.backbone, args.n_way, args.k_shot, args.n_query, world, episodes)
 for epi in range(rank,episodes,world):
  sample_bank = cache.index_bank if cache is not None else bank
  s,q,y=sample_bank.sample(args.n_way,args.k_shot,args.n_query,True,epi,seed); y=y.to(device)
  if cache is not None:
   logits, valid = cache.score(raw, s, q, args.n_way, args.k_shot, verify=epi < 3)
   if not valid: cache = None
  else:
   logits = raw(s.to(device),q.to(device),args.n_way,args.k_shot)
  acc=(logits.argmax(1)==y).float().mean(); totals[0]+=acc; totals[1]+=acc.square(); totals[2]+=1; totals[3]+=F.cross_entropy(logits,y)
 if world>1: dist.all_reduce(totals)
 c=totals[2].clamp_min(1); mean=totals[0]/c; var=(totals[1]/c-mean.square()).clamp_min(0)
 return {'acc':float(mean.cpu()),'ci':float((1.96*torch.sqrt(var/c)).cpu()),'loss':float((totals[3]/c).cpu())}


def parser():
 p=argparse.ArgumentParser()
 p.add_argument('--method',required=True,choices=sorted(ExternalFewShotModel.METHODS|RemainingFewShotModel.METHODS))
 p.add_argument('--data_root',required=True); p.add_argument('--out_dir',required=True)
 p.add_argument('--arch',default='resnet18',choices=['resnet18','resnet34'])
 p.add_argument('--n_way',type=int,default=3); p.add_argument('--k_shot',type=int,default=5); p.add_argument('--n_query',type=int,default=15)
 p.add_argument('--epochs',type=int,default=20); p.add_argument('--steps',type=int,default=100); p.add_argument('--episode_batch',type=int,default=4)
 p.add_argument('--lr',type=float,default=5e-4); p.add_argument('--backbone_mult',type=float,default=.1); p.add_argument('--wd',type=float,default=1e-3)
 p.add_argument('--label_smoothing',type=float,default=.05); p.add_argument('--eval_ep',type=int,default=600); p.add_argument('--final_ep',type=int,default=2000)
 p.add_argument('--eval_every',type=int,default=1); p.add_argument('--patience',type=int,default=5)
 p.add_argument('--grid_sizes',default='1,2,3'); p.add_argument('--frn_ridge',type=float,default=.01)
 p.add_argument('--emd_epsilon',type=float,default=.05); p.add_argument('--emd_iterations',type=int,default=10)
 p.add_argument('--feat_heads',type=int,default=8); p.add_argument('--msenet_dim',type=int,default=256)
 p.add_argument('--no_pretrained',action='store_true'); p.add_argument('--resume',default=''); p.add_argument('--eval_only',action='store_true'); p.add_argument('--run_test',action='store_true')
 p.add_argument('--eval_seed',type=int,default=10000); p.add_argument('--test_seed',type=int,default=20000); p.add_argument('--seed',type=int,default=42)
 return p


def main():
 args=parser().parse_args(); rank,local,world,dev=setup_distributed(); set_seed(args.seed,rank)
 out=Path(args.out_dir)
 if rank==0: out.mkdir(parents=True,exist_ok=True); print(f'[cfg] {args.method} {args.n_way}way{args.k_shot}shot world={world}',flush=True)
 train=None if args.eval_only else EpisodeBank(args.data_root,'base',rank); val=EpisodeBank(args.data_root,'val',rank); test=EpisodeBank(args.data_root,'test',rank) if args.run_test else None
 grids=tuple(int(x) for x in args.grid_sizes.split(',') if x)
 model_obj=(ExternalFewShotModel(args.method,args.arch,not args.no_pretrained,grids,args.frn_ridge,args.emd_epsilon,args.emd_iterations,args.feat_heads,args.msenet_dim)
            if args.method in ExternalFewShotModel.METHODS else RemainingFewShotModel(args.method,args.arch,not args.no_pretrained,grids))
 model=configure_method(model_obj).to(dev)
 if args.resume:
  state=torch.load(args.resume,map_location='cpu'); model.load_state_dict(state['model'])
 if world>1: model=DDP(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True)
 raw=model.module if isinstance(model,DDP) else model
 if args.eval_only:
  payload={'val':evaluate(model,val,dev,args,rank,world,args.eval_seed,args.eval_ep),'args':vars(args)}
  if args.run_test: payload['test']=evaluate(model,test,dev,args,rank,world,args.test_seed,args.final_ep)
  if rank==0: (out/'evaluation.json').write_text(json.dumps(payload,indent=2)); print('EVAL',json.dumps(payload),flush=True)
  cleanup(); return
 backbone=[p for n,p in raw.named_parameters() if n.startswith('backbone.') and p.requires_grad]
 head=[p for n,p in raw.named_parameters() if not n.startswith('backbone.') and p.requires_grad]
 groups=[{'params':backbone,'lr':args.lr*args.backbone_mult}]
 if head: groups.append({'params':head,'lr':args.lr})
 opt=torch.optim.AdamW(groups,weight_decay=args.wd); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
 start,best,stale=1,-1.,0; history=[]
 if args.resume:
  opt.load_state_dict(state['opt']); sched.load_state_dict(state['sched']); start=int(state['epoch'])+1; best=float(state['best'])
 for epoch in range(start,args.epochs+1):
  model.train(); t0=time.time(); loss_sum=acc_sum=0.
  for step in range(args.steps):
   opt.zero_grad(set_to_none=True)
   for batch in range(args.episode_batch):
    epi=(((epoch-1)*args.steps+step)*args.episode_batch*world+batch*world+rank)
    s,q,y=train.sample(args.n_way,args.k_shot,args.n_query,True,epi,args.seed); y=y.to(dev)
    logits=model(s.to(dev),q.to(dev),args.n_way,args.k_shot)
    loss=F.cross_entropy(logits,y,label_smoothing=args.label_smoothing)
    (loss/args.episode_batch).backward(); loss_sum+=float(loss.detach().cpu()); acc_sum+=float((logits.argmax(1)==y).float().mean().detach().cpu())
   torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
  sched.step(); result=evaluate(model,val,dev,args,rank,world,args.eval_seed,args.eval_ep) if epoch%args.eval_every==0 else None
  if rank==0:
   rec={'epoch':epoch,'loss':loss_sum/(args.steps*args.episode_batch),'train_acc':acc_sum/(args.steps*args.episode_batch),'val':result}; history.append(rec); (out/'history.json').write_text(json.dumps(history,indent=2))
   improved=result is not None and result['acc']>best
   if improved: best=result['acc']; stale=0
   elif result is not None: stale+=1
   pay={'model':raw.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'epoch':epoch,'best':best,'args':vars(args)}; torch.save(pay,out/'last.pt')
   if improved: torch.save(pay,out/'best.pt')
   print(f"Ep{epoch:03d} loss={rec['loss']:.4f} val={result} t={time.time()-t0:.1f}s",flush=True)
  stop=torch.tensor(1 if args.patience and stale>=args.patience else 0,device=dev,dtype=torch.int32)
  if world>1: dist.broadcast(stop,0); dist.barrier()
  if stop.item(): break
 if (out/'best.pt').exists(): raw.load_state_dict(torch.load(out/'best.pt',map_location='cpu')['model'])
 final={'best_val':best,'args':vars(args)}
 if args.run_test: final['test']=evaluate(model,test,dev,args,rank,world,args.test_seed,args.final_ep)
 if rank==0: (out/'final.json').write_text(json.dumps(final,indent=2)); print('FINAL',json.dumps(final),flush=True)
 cleanup()

if __name__=='__main__': main()
