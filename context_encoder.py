import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AgentEncoder(nn.Module):
    """智能体特征编码器：文档3.3节，1D CNN提取向量化智能体特征"""
    def __init__(self, input_dim=4, hidden_dim=128, output_dim=256):
        super().__init__()
        # 文档3.3节：1D CNN编码历史轨迹特征（x,y,vel_x,vel_y）
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # 聚合时序维度，输出(N, hidden_dim, 1)
            nn.Flatten()  # 展平为(N, hidden_dim)
        )
        self.fc = nn.Linear(hidden_dim, output_dim)  # 最终输出256维特征

    def forward(self, agent_feat):
        # agent_feat: (B, seq_len, 4)，B=批量大小，seq_len=历史帧数（20/4）
        agent_feat = agent_feat.permute(0, 2, 1)  # 适配CNN输入：(B, 4, seq_len)
        feat = self.cnn(agent_feat)  # (B, hidden_dim)
        return self.fc(feat)  # (B, 256)


class MapEncoder(nn.Module):
    """地图特征编码器：文档3.3节，PointNet-like网络提取向量化地图特征"""
    def __init__(self, input_dim=2, hidden_dim=128, output_dim=256):
        super().__init__()
        # 文档3.3节：PointNet-like结构编码车道线点云
        self.point_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, map_feat, map_mask):
        # map_feat: (B, N_m, max_lane_len, 2)，N_m=车道数，max_lane_len=最大车道段长度
        # map_mask: (B, N_m)，标记每车道的有效段数
        B, N_m, max_len, _ = map_feat.shape
        map_feat = map_feat.view(B * N_m, max_len, 2)  # (B*N_m, max_len, 2)
        map_mask = map_mask.view(B * N_m)  # (B*N_m)

        # 仅对有效车道段计算特征
        point_feat = self.point_mlp(map_feat)  # (B*N_m, max_len, hidden_dim)
        # 按掩码聚合有效点（避免无效填充影响）
        mask_expand = map_mask.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, point_feat.shape[-1])  # (B*N_m, 1, hidden_dim)
        masked_feat = point_feat * mask_expand.float()  # 无效点置0
        global_feat = masked_feat.sum(dim=1) / (map_mask.unsqueeze(-1).float() + 1e-6)  # 平均池化

        # 全局特征编码
        map_feat = self.global_mlp(global_feat)  # (B*N_m, 256)
        return map_feat.view(B, N_m, 256)  # (B, N_m, 256)


class ContextEncoder(nn.Module):
    """场景上下文编码器：文档3.3节，聚合智能体+地图特征为网格tokens"""

    def __init__(self, agent_enc_cfg, map_enc_cfg, grid_size=(100, 100), hidden_dim=256):
        super().__init__()
        self.agent_encoder = AgentEncoder(**agent_enc_cfg)
        self.map_encoder = MapEncoder(**map_enc_cfg)
        self.grid_size = grid_size  # (H, W)
        self.hidden_dim = hidden_dim

        # 可学习网格查询
        self.grid_queries = nn.Parameter(
            torch.randn(1, grid_size[0] * grid_size[1], hidden_dim)  # (1, H*W, 256)
        )

        # 修复：直接注册位置嵌入，避免重复定义
        self.register_buffer('pos_emb', self._create_pos_emb())  # 关键修改

        # 交叉注意力层
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )

    def _create_pos_emb(self):
        """创建网格空间位置嵌入，文档3.3节"""
        H, W = self.grid_size
        pos_x = torch.arange(W, dtype=torch.float32).repeat(H, 1)  # (H, W)
        pos_y = torch.arange(H, dtype=torch.float32).unsqueeze(1).repeat(1, W)  # (H, W)
        pos = torch.stack([pos_x, pos_y], dim=-1)  # (H, W, 2)
        # 归一化到[-1,1]
        pos = pos / torch.tensor([W - 1, H - 1], dtype=torch.float32) * 2 - 1
        # 修复：使用无梯度的线性映射
        with torch.no_grad():
            pos_emb = nn.Linear(2, self.hidden_dim)(pos)  # (H, W, 256)
        return pos_emb.view(1, H * W, self.hidden_dim)  # (1, H*W, 256)

    def forward(self, agent_feat, map_feat, map_mask):
        # 1. 编码智能体和地图特征
        agent_feat = self.agent_encoder(agent_feat)  # (B, 256)
        map_feat = self.map_encoder(map_feat, map_mask)  # (B, N_m, 256)

        # 2. 拼接上下文特征（智能体+地图）
        B = agent_feat.shape[0]
        agent_feat_expand = agent_feat.unsqueeze(1)  # (B, 1, 256)
        context_feat = torch.cat([agent_feat_expand, map_feat], dim=1)  # (B, 1+N_m, 256)

        # 3. 初始化网格查询（添加位置嵌入）
        grid_queries = self.grid_queries.repeat(B, 1, 1)  # (B, H*W, 256)
        grid_queries = grid_queries + self.pos_emb  # (B, H*W, 256)

        # 4. 交叉注意力：上下文特征→网格查询
        grid_tokens, _ = self.cross_attn(
            query=grid_queries,
            key=context_feat,
            value=context_feat
        )  # (B, H*W, 256)

        # 5. 重塑为网格形状（适配后续意图推理）
        grid_tokens = grid_tokens.view(B, self.grid_size[0], self.grid_size[1], self.hidden_dim)  # (B, H, W, 256)
        return grid_tokens, agent_feat  # grid_tokens:网格特征，agent_feat:智能体全局特征