import torch
import torch.nn as nn
from context_encoder import ContextEncoder
from intention_reasoner import IntentionReasoner
from trajectory_decoder import TrajectoryDecoder


class FiMModel(nn.Module):
    """Foresight in Motion模型：文档2507.12083v1.pdf完整框架"""
    def __init__(self, context_enc_cfg, intention_reas_cfg, traj_dec_cfg):
        super().__init__()
        # 初始化核心模块
        self.context_encoder = ContextEncoder(**context_enc_cfg)
        self.intention_reasoner = IntentionReasoner(**intention_reas_cfg)
        self.trajectory_decoder = TrajectoryDecoder(**traj_dec_cfg)

        # 辅助OGM预测头（文档3.4节，增强特征融合）
        self.ogm_head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, agent_feat, map_feat, map_mask, target_traj=None):
        # 输入：均来自data_loader.py
        # agent_feat: (B, seq_len, 4)，map_feat: (B, N_m, max_len, 2)，map_mask: (B, N_m)
        # target_traj: (B, pred_len, 2)，训练时传入（QIRL监督），测试时为None

        # 1. 场景上下文编码（文档3.3节）
        grid_tokens, agent_feat_global = self.context_encoder(
            agent_feat=agent_feat,
            map_feat=map_feat,
            map_mask=map_mask
        )  # grid_tokens: (B, H, W, 256)，agent_feat_global: (B, 256)

        # 2. 意图推理（文档3.4节）
        if self.training and target_traj is not None:
            reward, grt, grt_feat = self.intention_reasoner(
                grid_tokens=grid_tokens,
                target_traj=target_traj
            )  # reward: (B, H, W)，grt: (B, L, 2)，grt_feat: (B, L, 256)
        else:
            # 测试时用随机目标轨迹占位（QIRL无监督）
            dummy_traj = torch.zeros_like(agent_feat[:, :self.trajectory_decoder.pred_len, :2])
            reward, grt, grt_feat = self.intention_reasoner(
                grid_tokens=grid_tokens,
                target_traj=dummy_traj
            )

        # 3. 辅助OGM预测（文档3.4节）
        grid_tokens_conv = grid_tokens.permute(0, 3, 1, 2)  # (B, 256, H, W)
        ogm_pred = self.ogm_head(grid_tokens_conv)  # (B, 1, H, W)

        # 4. 轨迹解码（文档3.5节）
        final_trajs, mode_probs = self.trajectory_decoder(
            grt_feat=grt_feat,
            agent_feat=agent_feat_global
        )  # final_trajs: (B, K, T, 2)，mode_probs: (B, K)

        if self.training:
            return final_trajs, mode_probs, reward, ogm_pred
        else:
            return final_trajs, mode_probs