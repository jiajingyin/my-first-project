import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


class BiLSTM(nn.Module):
    """双向LSTM：替代文档3.5节Bi-Mamba，捕捉轨迹时序依赖"""
    def __init__(self, d_model=256, hidden_dim=256, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,  # 双向建模，匹配文档Bi-Mamba的双向扫描
            batch_first=True
        )
        # 特征融合：将双向输出（2*hidden_dim）映射回d_model维度
        self.fuse_mlp = nn.Linear(2 * hidden_dim, d_model)

    def forward(self, x):
        # x: (B, K, T, d_model) 新增K维度（模态数）
        B, K, T, C = x.shape
        # 展平B和K维度，变为3D张量 (B*K, T, C)
        x_flat = x.view(B*K, T, C)
        # LSTM计算
        lstm_out, _ = self.lstm(x_flat)  # (B*K, T, 2*hidden_dim)
        # 融合特征并恢复原维度
        fused = self.fuse_mlp(lstm_out)  # (B*K, T, d_model)
        return fused.view(B, K, T, C)  # (B, K, T, d_model)



class TrajectoryDecoder(nn.Module):
    """分层轨迹解码器：文档3.5节，DETR-like+Bi-Mamba"""
    def __init__(self, seq_enc_cfg, pred_len=30, num_proposals=100, num_modes=6, d_model=256):
        super().__init__()
        self.pred_len = pred_len
        self.num_proposals = num_proposals
        self.num_modes = num_modes
        self.d_model = d_model

        # 1. 轨迹提案生成（保持文档3.5节DETR-like逻辑不变）
        self.proposal_cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=8, batch_first=True)
        self.proposal_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))

        # 2. K-Means聚类（保持文档3.5节逻辑不变）
        self.kmeans_temp = 0.1

        # 3. 替换Bi-Mamba为双向LSTM/Transformer编码器（二选一）
        # 方案1：使用双向LSTM
        self.seq_encoder = BiLSTM(**seq_enc_cfg)

        # 后续模态自注意力、轨迹优化MLP等（保持文档3.5节逻辑不变）
        self.mode_self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=8, batch_first=True)
        self.refine_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))
        self.mode_prob_head = nn.Linear(d_model, 1)

    def _generate_proposals(self, grt_feat, agent_feat):
        """生成轨迹提案，文档3.5节"""
        B = grt_feat.shape[0]
        N = self.num_proposals
        T = self.pred_len
        C = self.d_model

        # 每次调用时动态生成提案查询（关键修复）
        proposal_queries = torch.randn(B, N, T, C, device=grt_feat.device)  # (B, 100, T, 256)

        # 扩展意图特征和智能体特征（适配注意力）
        grt_feat_expand = grt_feat.unsqueeze(1).repeat(1, N, 1, 1)  # (B, 100, L, 256)
        agent_feat_expand = agent_feat.unsqueeze(1).unsqueeze(2).repeat(1, N, T, 1)  # (B, 100, T, 256)

        # 4维张量展平为3维（合并前两维）
        query = proposal_queries.view(B * N, T, C)  # (B*100, T, 256)
        key = grt_feat_expand.view(B * N, -1, C)  # (B*100, L, 256)
        value = key

        # 交叉注意力计算
        attn_out, _ = self.proposal_cross_attn(query=query, key=key, value=value)
        attn_out = attn_out.view(B, N, T, C)  # (B, 100, T, 256)

        # 融合智能体特征并生成提案
        fused_feat = attn_out + agent_feat_expand
        proposals = self.proposal_mlp(fused_feat)  # (B, 100, T, 2)
        return proposals

    def _cluster_proposals(self, proposals):
        """聚类提案为K个模态，文档3.5节"""
        B, N, T, _ = proposals.shape  # N=100
        # 轨迹特征：展平为(B, N, 2T)
        proposal_feat = proposals.view(B, N, 2*T)
        # 计算相似度矩阵（B, N, N）
        sim = torch.matmul(proposal_feat, proposal_feat.transpose(1, 2)) / self.kmeans_temp
        # 软聚类：分配每个提案到K个模态
        cluster_weights = F.softmax(sim, dim=-1)  # (B, N, N)
        # 选择Top-K个中心提案（基于相似度和）
        cluster_sum = cluster_weights.sum(dim=1)  # (B, N)
        topk_idx = cluster_sum.topk(self.num_modes, dim=1)[1]  # (B, K)
        # 生成模态提案（中心提案）
        mode_proposals = torch.gather(
            proposals,
            dim=1,
            index=topk_idx.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, T, 2)
        )  # (B, K, T, 2)
        return mode_proposals, topk_idx

    def forward(self, grt_feat, agent_feat):
        # grt_feat: (B, L, 256)，意图先验特征
        # agent_feat: (B, 256)，智能体全局特征
        B = grt_feat.shape[0]

        # 1. 生成轨迹提案
        proposals = self._generate_proposals(grt_feat, agent_feat)  # (B, 100, T, 2)

        # 2. 聚类提案为K个模态
        mode_proposals, topk_idx = self._cluster_proposals(proposals)  # (B, K, T, 2)

        # 3. 轨迹优化（Bi-Mamba）
        # 扩展意图特征到模态维度
        grt_feat_mode = grt_feat.unsqueeze(1).repeat(1, self.num_modes, 1, 1)  # (B, K, L, 256)
        # 扩展智能体特征到模态和时序维度
        agent_feat_mode = agent_feat.unsqueeze(1).unsqueeze(2).repeat(1, self.num_modes, self.pred_len, 1)  # (B, K, T, 256)
        # 模态提案特征化（线性映射）
        mode_feat = nn.Linear(2, self.d_model).to(mode_proposals.device)(mode_proposals)
        # 融合意图和智能体特征
        fused_mode_feat = mode_feat + agent_feat_mode  # (B, K, T, 256)

        # Bi-Mamba捕捉时序依赖
        seq_enc_out = self.seq_encoder(fused_mode_feat)  # (B, K, T, 256)

        # 模态间自注意力
        # 1. 合并K和T维度：(B, K, T, d_model) → (B, K*T, d_model)
        B, K, T, C = seq_enc_out.shape  # 获取当前维度
        query = seq_enc_out.view(B, K * T, C)  # 关键修复：展平为3D张量
        key = query  # key和value与query相同
        value = query

        # 2. 执行自注意力（使用展平后的3D张量）
        mode_attn_out, _ = self.mode_self_attn(
            query=query,  # 已修复为3D张量 (B, K*T, C)
            key=key,
            value=value
        )

        # 3. 恢复原维度：(B, K*T, d_model) → (B, K, T, d_model)
        mode_attn_out = mode_attn_out.view(B, K, T, C)

        # 生成轨迹偏移
        traj_delta = self.refine_mlp(mode_attn_out)  # (B, K, T, 2)
        # 最终轨迹：提案+偏移
        final_trajs = mode_proposals + traj_delta  # (B, K, T, 2)

        # 4. 预测模态概率
        # 聚合模态特征（时序平均）
        mode_global_feat = mode_attn_out.mean(dim=2)  # (B, K, 256)
        mode_logits = self.mode_prob_head(mode_global_feat).squeeze(-1)  # (B, K)
        mode_probs = F.softmax(mode_logits, dim=-1)  # (B, K)

        return final_trajs, mode_probs  # 多模态轨迹、模态概率