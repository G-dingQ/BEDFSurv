import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import *
import numpy as np
import math
import cython_utils.similarity as cython_sim


class SEModule(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C]
        y = self.avg_pool(x.unsqueeze(-1)).squeeze(-1)  # [B, C]
        y = self.fc(y)
        return x * y
                 
class MSA_SE(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads=4, reduction=8):
        super().__init__()
        self.fc = nn.Linear(input_dim, embed_dim)
        self.act = nn.Tanh()
        self.bn = nn.BatchNorm1d(embed_dim)
        self.msa = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.se = SEModule(embed_dim, reduction)
      

    def forward(self, x):
        # x: [B, input_dim]
        x = self.fc(x)
        x = self.act(x)
        x = self.bn(x)
        # MSA expects [B, L, D]，这里L=1
        x = x.unsqueeze(1)  # [B, 1, D]
        x, _ = self.msa(x, x, x)  # [B, 1, D]
        x = x.squeeze(1)    # [B, D]
        x = self.se(x)
        return x
        
class CAF(nn.Module):
    def __init__(self, embed_dim=50, num_heads=5):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.Tanh(),  
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        # 添加自适应权重约束
        self.res_weight = nn.Parameter(torch.tensor(0.1))
        self.max_weight = 0.5  # 设置权重上限

    def forward(self, rna_feat, mirna_feat):
        rna_att = rna_feat.unsqueeze(1)
        mirna_att = mirna_feat.unsqueeze(1)
        
        # 添加残差连接
        cross_rna, _ = self.cross_attn(rna_att, mirna_att, mirna_att)
        cross_rna = rna_att + cross_rna  # 残差连接
        
        cross_mirna, _ = self.cross_attn(mirna_att, rna_att, rna_att)
        cross_mirna = mirna_att + cross_mirna  # 残差连接
        
        fused_rna = self.norm(cross_rna.squeeze(1))
        fused_mirna = self.norm(cross_mirna.squeeze(1))
        
        gate = self.fusion_gate(torch.cat([fused_rna, fused_mirna], dim=1))
        base = (rna_feat + mirna_feat) / 2
        
        # 约束权重范围
        clamped_weight = torch.clamp(self.res_weight, -self.max_weight, self.max_weight)
        return gate * fused_rna + (1 - gate) * fused_mirna + clamped_weight * base
    
class Graph_Survival_Analysis(nn.Module):
    def __init__(self, RNASeq_dim=10000, dim=50, miRNA_dim=600, device='cuda', 
                 k=7, train_scale_factor= 0.15370655728643637, val_scale_factor=0.2752255949772287,
                 rnaseq_num_heads=16, mirna_num_heads=16,caf_num_heads=8,RNASeq_reduction=8, miRNA_reduction=4): 
        super().__init__()
        self.device = device
        self.k = k
        self.train_scale_factor = train_scale_factor
        self.val_scale_factor = val_scale_factor

        self.RNASeq_encoding = MSA_SE(RNASeq_dim, dim, num_heads=rnaseq_num_heads, reduction=RNASeq_reduction)
        self.miRNA_encoding = MSA_SE(miRNA_dim, dim, num_heads=mirna_num_heads, reduction=miRNA_reduction)
        self.caf = CAF(embed_dim=dim, num_heads=caf_num_heads)
        self.caf_bn = nn.BatchNorm1d(dim)
        self.plus_bn = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(0.3)
        self.GCN_feature_fusion = nn.Sequential(
            nn.Linear(dim, dim), 
            nn.Tanh(), 
            nn.Linear(dim, 30), 
            nn.Sigmoid()
        )
        self.Cox = nn.Sequential(nn.Linear(30, 1))
        self.gene_weight = nn.Parameter(torch.tensor(0.5))
        self.mirna_weight = nn.Parameter(torch.tensor(0.5))
        self.to(device)

    def get_es_params(self):
        return [
            self.gene_weight,
            self.mirna_weight,
          
        ]
    def get_adam_params(self):
        adam_params = []
        for name, param in self.named_parameters():
            if name not in [
                'gene_weight', 'mirna_weight', 
            ]:
                adam_params.append(param)
        return adam_params

   
    def build_graph(self, features, is_train=True):
        """GPU加速的图构建函数"""
        # 行归一化标准化
        row_sum = features.sum(1, keepdim=True)
        features = features / (row_sum + 1e-6)
        
        # 使用调优的尺度因子
        scale_factor = self.train_scale_factor if is_train else self.val_scale_factor
        k = self.k
        
        # GPU加速的距离矩阵计算
        features_norm = F.normalize(features, p=2, dim=1)
        W = 1 - torch.mm(features_norm, features_norm.t())
        
        # 计算自适应缩放
        median_dist = torch.median(W.view(-1))
        W = W / (scale_factor * median_dist)
        W = torch.exp(-W)
        
        if k > 0:
            topk, indices = torch.topk(W, k, dim=1)
            mask = torch.zeros_like(W)
            mask.scatter_(1, indices, 1)
            W = W * mask
        
        # 添加自连接
        return W + torch.eye(W.shape[0], device=features.device)


    def get_normalized_graph(self, W):
      
        D = W.sum(1)
        D_inv_sqrt = torch.sqrt(1.0 / (D + 1e-6))
        return  D_inv_sqrt * W * D_inv_sqrt

    def get_RNASeq_feature(self, gene):
        gene = gene.view(gene.shape[0], -1)
        return self.RNASeq_encoding(gene)

    def get_miRNA_feature(self, miRNA):
        miRNA = miRNA.view(miRNA.shape[0], -1)
        return self.miRNA_encoding(miRNA)


    def get_survival_result(self, gene, miRNA, S):
        gene = gene.to(self.device)
        miRNA = miRNA.to(self.device)
        S = S.to(self.device)

        RNASeq_feature = self.get_RNASeq_feature(gene)
        miRNA_feature = self.get_miRNA_feature(miRNA)
        caf_fused = self.caf(RNASeq_feature, miRNA_feature)
        caf_fused = self.caf_bn(caf_fused)
        X = F.normalize(caf_fused)
        return self.Cox(self.GCN_feature_fusion(
            self.dropout(self.plus_bn(torch.mm(S, X)))))
   
    def forward(self, gene, miRNA, S):
        return self.get_survival_result(gene, miRNA, S)