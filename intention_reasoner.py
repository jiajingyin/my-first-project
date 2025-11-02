import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
from torch.distributions import Categorical


class QIRL(nn.Module):
    """Query-Centric IRL模块：文档3.4节，从网格特征生成奖励分布"""
    def __init__(self, input_dim=256, hidden_dim=128, grid_res=0.5, grid_range=50):
        super().__init__()
        self.grid_res = grid_res  # 网格分辨率（0.5m）
        self.grid_range = grid_range  # 网格范围（[-50,50]m，文档3.1节归一化坐标）
        # 1×1 CNN：从网格特征映射到奖励
        self.reward_head = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),  # 输出单通道奖励
            nn.Sigmoid()  # 奖励归一化到[0,1]
        )

    def forward(self, grid_tokens):
        # grid_tokens: (B, H, W, 256)，B=批量，H/W=网格维度
        grid_tokens = grid_tokens.permute(0, 3, 1, 2)  # 适配CNN输入：(B, 256, H, W)
        reward = self.reward_head(grid_tokens)  # (B, 1, H, W)
        return reward.squeeze(1)  # (B, H, W)，奖励分布


class PolicyNet(nn.Module):
    """策略网络：文档3.4节，基于奖励分布输出动作概率（网格内移动）"""
    def __init__(self, input_dim=1, hidden_dim=64, action_dim=5):
        super().__init__()
        # 动作空间：4个方向+停留（共5个动作，文档3.4节GRT定义）
        self.action_dim = action_dim
        # 卷积提取局部奖励特征
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # 输出动作概率
        self.fc = nn.Linear(hidden_dim, action_dim)

    def forward(self, reward):
        # reward: (B, H, W)，奖励分布
        reward = reward.unsqueeze(1)  # (B, 1, H, W)
        feat = self.conv(reward)  # (B, hidden_dim, H, W)
        # 为每个网格位置输出动作概率
        B, C, H, W = feat.shape
        # 关键修复：用reshape替代view，处理内存连续性问题
        feat = feat.permute(0, 2, 3, 1).reshape(B * H * W, C)  # (B*H*W, hidden_dim)
        action_logits = self.fc(feat).reshape(B, H, W, self.action_dim)  # (B, H, W, 5)
        return F.softmax(action_logits, dim=-1)  # (B, H, W, 5)，动作概率


class IntentionReasoner(nn.Module):
    """意图推理器：文档3.4节，生成奖励分布+采样GRT意图序列"""
    def __init__(self, qirl_cfg, policy_cfg, planning_horizon=10):
        super().__init__()
        self.qirl = QIRL(** qirl_cfg)
        self.policy_net = PolicyNet(**policy_cfg)
        self.planning_horizon = planning_horizon  # GRT长度（10步，文档3.4节）
        # 关键修复：直接注册动作映射，避免重复定义
        self.register_buffer(
            'action_map',
            torch.tensor([[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0]], dtype=torch.int32)
        )
    def _traj_to_grid(self, traj, B):
        """将轨迹量化到网格索引，文档3.4节（基于归一化坐标）"""
        H, W = self.qirl.reward_head[-2].weight.shape[-2:]  # 网格维度
        grid_range = self.qirl.grid_range
        grid_res = self.qirl.grid_res

        # 归一化坐标→网格索引（x:[-50,50]→[0,W-1]；y:[-50,50]→[0,H-1]）
        traj_clamped = torch.clamp(traj, -grid_range, grid_range - grid_res)
        grid_x = ((traj_clamped[..., 0] + grid_range) / grid_res).long()  # (B, T)
        grid_y = ((traj_clamped[..., 1] + grid_range) / grid_res).long()  # (B, T)

        # 确保索引在有效范围内
        grid_x = torch.clamp(grid_x, 0, W-1)
        grid_y = torch.clamp(grid_y, 0, H-1)
        return grid_x, grid_y

    def _policy_rollout(self, action_probs, start_x, start_y, B):
        """策略rollout：采样GRT意图序列，文档3.4节"""
        H, W = action_probs.shape[1:3]
        L = self.planning_horizon  # GRT长度
        action_dim = action_probs.shape[-1]

        # 初始化GRT序列（存储网格坐标）
        grt_x = torch.zeros(B, L, dtype=torch.long, device=action_probs.device)
        grt_y = torch.zeros(B, L, dtype=torch.long, device=action_probs.device)
        grt_x[:, 0] = start_x  # 起始位置：目标智能体当前帧（归一化后原点→网格中心）
        grt_y[:, 0] = start_y

        # 逐步采样动作
        for t in range(1, L):
            curr_x = grt_x[:, t - 1]
            curr_y = grt_y[:, t - 1]
            curr_action_probs = action_probs[torch.arange(B), curr_y, curr_x]

            # 关键修复：训练时使用重参数化采样，避免计算图追踪
            if self.training:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(curr_action_probs) + 1e-10) + 1e-10)
                actions = (curr_action_probs + gumbel_noise).argmax(dim=-1).detach()  # 截断动作选择的梯度
            else:
                # 验证时正常采样（无需梯度）
                action_dist = Categorical(probs=curr_action_probs)
                actions = action_dist.sample()  # (B,)

            dxdy = self.action_map[actions].to(action_probs.device)
            grt_x[:, t] = torch.clamp(curr_x + dxdy[:, 0], 0, W - 1)
            grt_y[:, t] = torch.clamp(curr_y + dxdy[:, 1], 0, H - 1)

        return torch.stack([grt_x, grt_y], dim=-1)

    def forward(self, grid_tokens, target_traj):
        # grid_tokens: (B, H, W, 256)，场景网格特征
        # target_traj: (B, pred_len, 2)，未来轨迹（用于QIRL监督，文档3.4节）
        B = grid_tokens.shape[0]

        # 1. QIRL生成奖励分布
        reward = self.qirl(grid_tokens)  # (B, H, W)

        # 2. 策略网络输出动作概率
        action_probs = self.policy_net(reward)  # (B, H, W, 5)

        # 3. 确定GRT起始位置（目标智能体当前帧→网格中心）
        H, W = reward.shape[1:]
        start_x = torch.tensor(W//2, dtype=torch.long, device=reward.device).repeat(B)
        start_y = torch.tensor(H//2, dtype=torch.long, device=reward.device).repeat(B)

        # 4. 策略rollout采样GRT意图序列
        grt = self._policy_rollout(action_probs, start_x, start_y, B)  # (B, L, 2)

        # 5. 提取GRT对应的网格特征（意图先验）
        L = self.planning_horizon
        grt_x = grt[..., 0].view(B*L)
        grt_y = grt[..., 1].view(B*L)
        # 批量索引提取特征：(B*L, 256)
        grt_feat = grid_tokens[torch.arange(B).repeat_interleave(L), grt_y, grt_x]
        grt_feat = grt_feat.view(B, L, 256)  # (B, L, 256)，意图先验特征

        return reward, grt, grt_feat  # 奖励分布、GRT序列、意图特征