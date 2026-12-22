"""Shared ResNet backbone and scoring models for the 13 few-shot baselines."""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetFeaturePyramid(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        super().__init__()
        if arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
            self.channels = (128, 256, 512)
        elif arch == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet34(weights=weights)
            self.channels = (128, 256, 512)
        else:
            raise ValueError(f"unsupported arch: {arch}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3, self.layer4 = net.layer2, net.layer3, net.layer4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f2, f3, f4


# Baseline scoring modules.


class DN4Metric(nn.Module):
    @staticmethod
    def forward(query_tokens: torch.Tensor, support_tokens: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        q = F.normalize(query_tokens, dim=-1)
        s = F.normalize(support_tokens, dim=-1)
        local, channels = s.shape[1:]
        class_tokens = s.reshape(n_way, k_shot * local, channels)
        relation = torch.einsum("qlc,nmc->qnlm", q, class_tokens)
        return relation.max(-1).values.mean(-1)


class FRNMetricExact(nn.Module):
    """Ridge feature reconstruction using a batched support-space linear solve."""

    def __init__(self, ridge: float = 1e-2, cg_iterations: int = 8):
        super().__init__()
        if ridge <= 0 or cg_iterations < 1:
            raise ValueError("ridge and cg_iterations must be positive")
        self.log_ridge = nn.Parameter(torch.tensor(float(ridge)).log())
        self.log_scale = nn.Parameter(torch.tensor(100.0).log())
        self.cg_iterations = int(cg_iterations)

    def forward(self, query_tokens: torch.Tensor, support_tokens: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        q = F.normalize(query_tokens, dim=-1)
        s = F.normalize(support_tokens, dim=-1)
        local, channels = s.shape[1:]
        s = s.reshape(n_way, k_shot * local, channels)
        m = s.size(1)
        ridge = self.log_ridge.exp().clamp(1e-5, 10.0)
        gram = torch.matmul(s, s.transpose(-1, -2))
        eye = torch.eye(m, device=s.device, dtype=s.dtype).unsqueeze(0)
        gram = gram + ridge * eye
        # cross: [N, Q*L, M]. Solve the ridge system with batched conjugate
        # gradients (matmul-only, avoiding NPU-to-CPU linalg fallback).
        q_flat = q.reshape(-1, channels)
        cross = torch.einsum("ac,nmc->nam", q_flat, s)
        rhs = cross.transpose(1, 2)
        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
        direction = residual.clone()
        rr = (residual * residual).sum(1, keepdim=True)
        for _ in range(self.cg_iterations):
            ad = torch.matmul(gram, direction)
            alpha = rr / (direction * ad).sum(1, keepdim=True).clamp_min(1e-10)
            solution = solution + alpha * direction
            residual = residual - alpha * ad
            rr_new = (residual * residual).sum(1, keepdim=True)
            direction = residual + (rr_new / rr.clamp_min(1e-10)) * direction
            rr = rr_new
        coeff = solution.transpose(1, 2)
        recon = torch.einsum("nam,nmc->nac", coeff, s)
        error = (q_flat.unsqueeze(0) - recon).square().mean(-1)
        error = error.reshape(n_way, q.size(0), q.size(1)).mean(-1).transpose(0, 1)
        return -error * self.log_scale.exp()


class SinkhornEMD(nn.Module):
    """Entropic optimal transport approximation of DeepEMD's local matching."""

    def __init__(self, epsilon: float = 0.05, iterations: int = 10,
                 cross_reference: bool = True):
        super().__init__()
        if epsilon <= 0 or iterations < 1:
            raise ValueError("invalid Sinkhorn configuration")
        self.epsilon = float(epsilon)
        self.iterations = int(iterations)
        self.cross_reference = bool(cross_reference)

    def forward(self, query_tokens: torch.Tensor, support_tokens: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        q = F.normalize(query_tokens, dim=-1)
        s = F.normalize(support_tokens, dim=-1)
        local, channels = s.shape[1:]
        class_tokens = s.reshape(n_way, k_shot * local, channels)
        sim = torch.einsum("qlc,nmc->qnlm", q, class_tokens)
        qn, n, lq, ls = sim.shape
        if self.cross_reference:
            center = sim.mean(dim=(-1, -2), keepdim=True)
            a = (sim.mean(-1, keepdim=True) - center).squeeze(-1).relu() + 1e-4
            b = (sim.mean(-2, keepdim=True) - center).squeeze(-2).relu() + 1e-4
            a = a / a.sum(-1, keepdim=True)
            b = b / b.sum(-1, keepdim=True)
        else:
            a = torch.full((qn, n, lq), 1.0 / lq, device=sim.device, dtype=sim.dtype)
            b = torch.full((qn, n, ls), 1.0 / ls, device=sim.device, dtype=sim.dtype)
        kernel = torch.exp((sim - 1.0) / self.epsilon).clamp_min(1e-8)
        u = torch.ones_like(a)
        v = torch.ones_like(b)
        for _ in range(self.iterations):
            u = a / torch.einsum("qnlm,qnm->qnl", kernel, v).clamp_min(1e-8)
            v = b / torch.einsum("qnlm,qnl->qnm", kernel, u).clamp_min(1e-8)
        flow = u.unsqueeze(-1) * kernel * v.unsqueeze(-2)
        return (flow * sim).sum(dim=(-1, -2))


class FEATAdapter(nn.Module):
    def __init__(self, dim: int = 512, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1)

    def forward(self, support_features: torch.Tensor, query_features: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        prototypes = support_features.reshape(n_way, k_shot, -1).mean(1).unsqueeze(0)
        adapted = self.encoder(prototypes).squeeze(0)
        return F.normalize(query_features, dim=-1) @ F.normalize(adapted, dim=-1).t()


class MultiScaleEmbedding(nn.Module):
    """MSENet-style multi-scale learnable embeddings and dual attention."""

    def __init__(self, channels=(128, 256, 512), dim: int = 256, heads: int = 4):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(c, dim) for c in channels])
        self.scale_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.scale_logits = nn.Parameter(torch.zeros(len(channels)))
        self.channel_gate = nn.Sequential(nn.Linear(dim, dim // 4), nn.GELU(),
                                          nn.Linear(dim // 4, dim), nn.Sigmoid())

    def forward(self, maps: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        tokens = []
        for fmap, projection in zip(maps, self.projections):
            tokens.append(projection(F.adaptive_avg_pool2d(fmap, 1).flatten(1)))
        x = torch.stack(tokens, dim=1)
        attended, _ = self.scale_attention(x, x, x, need_weights=False)
        x = self.norm(x + attended)
        weights = F.softmax(self.scale_logits, dim=0)
        fused = (x * weights[None, :, None]).sum(1)
        return fused * (1.0 + self.channel_gate(fused))


def cg_solve(matrix: torch.Tensor, rhs: torch.Tensor, iterations: int = 8):
    """Batched conjugate-gradient solve using matmul-only NPU operations."""
    x=torch.zeros_like(rhs); r=rhs.clone(); p=r.clone(); rr=(r*r).sum(-2,keepdim=True)
    for _ in range(iterations):
        ap=matrix@p; alpha=rr/(p*ap).sum(-2,keepdim=True).clamp_min(1e-10)
        x=x+alpha*p; r=r-alpha*ap; new=(r*r).sum(-2,keepdim=True)
        p=r+(new/rr.clamp_min(1e-10))*p; rr=new
    return x


class RelationHead(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels*2,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Linear(32,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,qmap,smap,n_way,k_shot):
        proto=smap.reshape(n_way,k_shot,*smap.shape[1:]).mean(1)
        q=qmap[:,None].expand(-1,n_way,-1,-1,-1); p=proto[None].expand(qmap.size(0),-1,-1,-1,-1)
        return self.net(torch.cat((q,p),2).reshape(-1,q.size(2)*2,q.size(3),q.size(4))).reshape(qmap.size(0),n_way)


class TRNAAttention(nn.Module):
    """Dual-attention full-relation adaptation of the thesis TRNA baseline."""
    def __init__(self,dim=512,heads=8):
        super().__init__(); self.support_attn=nn.MultiheadAttention(dim,heads,batch_first=True)
        self.query_attn=nn.MultiheadAttention(dim,heads,batch_first=True); self.norm=nn.LayerNorm(dim)
        self.bilinear=nn.Bilinear(dim,dim,1,bias=False)
        nn.init.zeros_(self.support_attn.out_proj.weight); nn.init.zeros_(self.support_attn.out_proj.bias)
        nn.init.zeros_(self.query_attn.out_proj.weight); nn.init.zeros_(self.query_attn.out_proj.bias)
        nn.init.zeros_(self.bilinear.weight)
    def forward(self,support,query,n_way,k_shot):
        proto=support.reshape(n_way,k_shot,-1).mean(1).unsqueeze(0)
        adapted,_=self.support_attn(proto,proto,proto,need_weights=False); adapted=self.norm(proto+adapted).squeeze(0)
        qctx,_=self.query_attn(query[:,None],adapted[None].expand(query.size(0),-1,-1),adapted[None].expand(query.size(0),-1,-1),need_weights=False)
        q=self.norm(query+qctx.squeeze(1)); cosine=F.normalize(q,dim=-1)@F.normalize(adapted,dim=-1).t()
        qq=q[:,None].expand(-1,n_way,-1); pp=adapted[None].expand(q.size(0),-1,-1)
        return cosine+self.bilinear(qq,pp).squeeze(-1)/math.sqrt(q.size(-1))


class DSNMetric(nn.Module):
    def __init__(self,ridge=.05):
        super().__init__(); self.log_ridge=nn.Parameter(torch.tensor(ridge).log()); self.log_scale=nn.Parameter(torch.tensor(10.).log())
    def forward(self,support,query,n_way,k_shot):
        s=F.normalize(support,dim=-1).reshape(n_way,k_shot,-1); q=F.normalize(query,dim=-1); k=s.size(1)
        gram=s@s.transpose(-1,-2)+self.log_ridge.exp()*torch.eye(k,device=s.device,dtype=s.dtype)[None]
        cross=torch.einsum('qc,nkc->nqk',q,s); coeff=cg_solve(gram,cross.transpose(1,2),6).transpose(1,2)
        recon=torch.einsum('nqk,nkc->nqc',coeff,s); err=(q[None]-recon).square().mean(-1).transpose(0,1)
        return -err*self.log_scale.exp()


class CTXMetric(nn.Module):
    def __init__(self,in_channels=256,dim=128):
        super().__init__(); self.qproj=nn.Linear(in_channels,dim); self.sproj=nn.Linear(in_channels,dim)
        self.temperature=nn.Parameter(torch.tensor(math.sqrt(dim)))
    def forward(self,qt,st,n_way,k_shot):
        q=F.normalize(self.qproj(qt),dim=-1); s=F.normalize(self.sproj(st),dim=-1); local=s.size(1)
        cls=s.reshape(n_way,k_shot*local,-1); rel=torch.einsum('qlc,nmc->qnlm',q,cls)/self.temperature.abs().clamp_min(.1)
        attn=F.softmax(rel,-1); ctx=torch.einsum('qnlm,nmc->qnlc',attn,cls)
        return -(q[:,None]-ctx).square().mean(dim=(-1,-2))


class LabelPropagationMetric(nn.Module):
    def __init__(self,iterations=20):
        super().__init__(); self.log_sigma=nn.Parameter(torch.zeros(())); self.alpha_logit=nn.Parameter(torch.tensor(2.))
        self.iterations=iterations
    def forward(self,support,query,n_way,k_shot):
        x=F.normalize(torch.cat((support,query),0),dim=-1); dist=(x[:,None]-x[None]).square().sum(-1)
        w=torch.exp(-dist/self.log_sigma.exp().clamp_min(1e-3))
        w=w*(1-torch.eye(w.size(0),device=w.device,dtype=w.dtype))
        d=w.sum(-1).clamp_min(1e-8).rsqrt(); graph=d[:,None]*w*d[None]
        y=torch.zeros(x.size(0),n_way,device=x.device,dtype=x.dtype)
        y[:support.size(0)]=F.one_hot(torch.arange(n_way,device=x.device).repeat_interleave(k_shot),n_way).to(x.dtype)
        f=y.clone(); alpha=torch.sigmoid(self.alpha_logit)
        for _ in range(self.iterations): f=alpha*(graph@f)+(1-alpha)*y
        return f[support.size(0):]


class DeepBDCMetric(nn.Module):
    def __init__(self,in_channels=256,channels=64):
        super().__init__(); self.reduce=nn.Conv2d(in_channels,channels,1,bias=False); self.temperature=nn.Parameter(torch.tensor(1.))
    def descriptor(self,fmap):
        x=self.reduce(fmap).flatten(2); sq=(x*x).sum(-1,keepdim=True)
        dist=(sq+sq.transpose(1,2)-2*x@x.transpose(1,2)).clamp_min(1e-8).sqrt()
        centered=dist-dist.mean(-1,keepdim=True)-dist.mean(-2,keepdim=True)+dist.mean(dim=(-1,-2),keepdim=True)
        return centered.flatten(1)
    def forward(self,smap,qmap,n_way,k_shot):
        s,q=self.descriptor(smap),self.descriptor(qmap); proto=s.reshape(n_way,k_shot,-1).mean(1)
        return F.normalize(q,dim=-1)@F.normalize(proto,dim=-1).t()/self.temperature.abs().clamp_min(.1)


class QSFormerMetric(nn.Module):
    def __init__(self,global_dim=512,local_dim=256,dim=128,heads=4):
        super().__init__(); self.gproj=nn.Linear(global_dim,dim); self.lproj=nn.Linear(local_dim,dim)
        layer=nn.TransformerEncoderLayer(dim,heads,dim*2,.1,'gelu',batch_first=True,norm_first=True)
        self.sampleformer=nn.TransformerEncoder(layer,1); self.fusion_logit=nn.Parameter(torch.tensor(0.))
    def forward(self,s_global,q_global,st,qt,n_way,k_shot):
        proto=s_global.reshape(n_way,k_shot,-1).mean(1); p=self.gproj(proto); q=self.gproj(q_global)
        seq=torch.cat((p[None].expand(q.size(0),-1,-1),q[:,None]),1); adapted=self.sampleformer(seq)
        global_score=torch.einsum('qc,qnc->qn',F.normalize(adapted[:,-1],dim=-1),F.normalize(adapted[:,:n_way],dim=-1))
        ql=F.normalize(self.lproj(qt),dim=-1); sl=F.normalize(self.lproj(st),dim=-1); local=sl.size(1); cls=sl.reshape(n_way,k_shot*local,-1)
        rel=torch.einsum('qlc,nmc->qnlm',ql,cls)/math.sqrt(ql.size(-1)); ctx=torch.einsum('qnlm,nmc->qnlc',F.softmax(rel,-1),cls)
        patch_score=-(ql[:,None]-ctx).square().mean(dim=(-1,-2)); w=torch.sigmoid(self.fusion_logit)
        return (1-w)*global_score+w*patch_score


class HELAVFAMetric(nn.Module):
    def __init__(self,in_channels=256,dim=128):
        super().__init__(); self.proj=nn.Conv2d(in_channels,dim,1,bias=False)
        self.attn=nn.Sequential(nn.Conv2d(dim,dim//4,1),nn.GELU(),nn.Conv2d(dim//4,1,1))
        self.log_var_floor=nn.Parameter(torch.tensor(-4.))
    def distribution(self,fmap):
        x=F.softplus(self.proj(fmap)); weights=F.softmax(self.attn(torch.sqrt(x+1e-8)).flatten(1),-1)
        tokens=x.flatten(2).transpose(1,2); mean=(weights[:,:,None]*tokens).sum(1)
        var=(weights[:,:,None]*(tokens-mean[:,None]).square()).sum(1)+self.log_var_floor.exp()
        return mean,var
    @staticmethod
    def hellinger(m1,v1,m2,v2):
        term=.25*((m1-m2).square()/(v1+v2).clamp_min(1e-8)).sum(-1)
        logbc=.25*(torch.log(v1).sum(-1)+torch.log(v2).sum(-1))-.5*torch.log((v1+v2)/2).sum(-1)-term
        return 1-torch.exp(logbc.clamp_max(0))
    def forward(self,smap,qmap,n_way,k_shot):
        sm,sv=self.distribution(smap); qm,qv=self.distribution(qmap)
        sm=sm.reshape(n_way,k_shot,-1).mean(1); sv=sv.reshape(n_way,k_shot,-1).mean(1)
        return -self.hellinger(qm[:,None],qv[:,None],sm[None],sv[None])


# Episodic models retain their parameter layouts for existing checkpoints.


class ExternalFewShotModel(nn.Module):
    METHODS = {"dn4", "frn", "deepemd", "feat", "msenet"}

    def __init__(self, method: str, arch: str = "resnet18", pretrained: bool = True,
                 grid_sizes: Iterable[int] = (1, 2, 3), frn_ridge: float = 1e-2,
                 emd_epsilon: float = 0.05, emd_iterations: int = 10,
                 feat_heads: int = 8, msenet_dim: int = 256):
        super().__init__()
        if method not in self.METHODS:
            raise ValueError(f"unknown method: {method}")
        self.method = method
        self.backbone = ResNetFeaturePyramid(arch, pretrained)
        self.grid_sizes = tuple(int(x) for x in grid_sizes)
        self.dn4 = DN4Metric()
        self.frn = FRNMetricExact(frn_ridge)
        self.deepemd = SinkhornEMD(emd_epsilon, emd_iterations)
        self.feat = FEATAdapter(512, feat_heads)
        self.msenet = MultiScaleEmbedding(self.backbone.channels, msenet_dim)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def tokens(self, fmap: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.adaptive_avg_pool2d(fmap, (g, g)).flatten(2).transpose(1, 2)
                          for g in self.grid_sizes], dim=1)

    @staticmethod
    def prototype_score(support: torch.Tensor, query: torch.Tensor,
                        n_way: int, k_shot: int) -> torch.Tensor:
        proto = support.reshape(n_way, k_shot, -1).mean(1)
        return F.normalize(query, dim=-1) @ F.normalize(proto, dim=-1).t()

    def forward(self, support: torch.Tensor, query: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        if support.size(0) != n_way * k_shot:
            raise ValueError("support count must equal n_way * k_shot")
        return self.score_maps(self.backbone(support), self.backbone(query), n_way, k_shot)

    def score_maps(self, smaps, qmaps, n_way: int, k_shot: int) -> torch.Tensor:
        if self.method in {"dn4", "frn", "deepemd"}:
            st, qt = self.tokens(smaps[1]), self.tokens(qmaps[1])
            if self.method == "dn4": score = self.dn4(qt, st, n_way, k_shot)
            elif self.method == "frn": score = self.frn(qt, st, n_way, k_shot)
            else: score = self.deepemd(qt, st, n_way, k_shot)
        elif self.method == "feat":
            sf = F.adaptive_avg_pool2d(smaps[2], 1).flatten(1)
            qf = F.adaptive_avg_pool2d(qmaps[2], 1).flatten(1)
            score = self.feat(sf, qf, n_way, k_shot)
        else:
            sf, qf = self.msenet(smaps), self.msenet(qmaps)
            score = self.prototype_score(sf, qf, n_way, k_shot)
        return score * self.scale


class RemainingFewShotModel(nn.Module):
    METHODS={'relationnet','trna','dsn','ctx','labelprop','deepbdc','qsformer','helavfa'}
    def __init__(self,method,arch='resnet18',pretrained=True,grid_sizes:Iterable[int]=(1,2,3)):
        super().__init__();
        if method not in self.METHODS: raise ValueError(method)
        self.method=method; self.backbone=ResNetFeaturePyramid(arch,pretrained); self.grid_sizes=tuple(grid_sizes)
        self.map_reduce=nn.Conv2d(256,64,1,bias=False); self.relation=RelationHead(64); self.trna=TRNAAttention()
        self.dsn=DSNMetric(); self.ctx=CTXMetric(); self.labelprop=LabelPropagationMetric(); self.deepbdc=DeepBDCMetric()
        self.qsformer=QSFormerMetric(); self.helavfa=HELAVFAMetric(); self.scale=nn.Parameter(torch.tensor(10.))
    def tokens(self,fmap): return torch.cat([F.adaptive_avg_pool2d(fmap,(g,g)).flatten(2).transpose(1,2) for g in self.grid_sizes],1)
    def forward(self,support,query,n_way,k_shot):
        return self.score_maps(self.backbone(support), self.backbone(query), n_way, k_shot)

    def score_maps(self, sm, qm, n_way, k_shot):
        sg=F.adaptive_avg_pool2d(sm[2],1).flatten(1); qg=F.adaptive_avg_pool2d(qm[2],1).flatten(1)
        if self.method=='relationnet': score=self.relation(F.adaptive_avg_pool2d(self.map_reduce(qm[1]),5),F.adaptive_avg_pool2d(self.map_reduce(sm[1]),5),n_way,k_shot)
        elif self.method=='trna': score=self.trna(sg,qg,n_way,k_shot)
        elif self.method=='dsn': score=self.dsn(sg,qg,n_way,k_shot)
        elif self.method=='ctx': score=self.ctx(self.tokens(qm[1]),self.tokens(sm[1]),n_way,k_shot)
        elif self.method=='labelprop': score=self.labelprop(sg,qg,n_way,k_shot)
        elif self.method=='deepbdc': score=self.deepbdc(sm[1],qm[1],n_way,k_shot)
        elif self.method=='qsformer': score=self.qsformer(sg,qg,self.tokens(sm[1]),self.tokens(qm[1]),n_way,k_shot)
        else: score=self.helavfa(sm[1],qm[1],n_way,k_shot)
        return score*self.scale
