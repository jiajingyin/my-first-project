import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from data_loader import MotionForecastingDataset
from model import FiMModel
import torch.nn.functional as F

# ------------------------------
# 1. 配置参数（文档4.1节实验设置）
# ------------------------------
CFG = {
    "dataset": "nuscenes",  # 切换为nuScenes
    "data_root": "D:/datasets/nuscenes/v1.0-trainval",  # 替换为你的Mini数据集路径
    "seq_len": 4,  # 论文4.1节nuScenes：历史4帧（2Hz采样）
    "pred_len": 12,  # 论文4.1节nuScenes：预测12帧
    "batch_size": 8,  # Mini数据集场景少，设小批量
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    # 模块配置（文档3.2~3.5节）
    "context_enc_cfg": {
        "agent_enc_cfg": {"input_dim":4, "hidden_dim":128, "output_dim":256},
        "map_enc_cfg": {"input_dim":2, "hidden_dim":128, "output_dim":256},
        "grid_size": (100, 100),  # 100×100网格，0.5m分辨率
        "hidden_dim": 256
    },
    "intention_reas_cfg": {
        "qirl_cfg": {"input_dim":256, "hidden_dim":128, "grid_res":0.5, "grid_range":50},
        "policy_cfg": {"input_dim":1, "hidden_dim":64, "action_dim":5},
        "planning_horizon": 10  # GRT长度
    },
    "traj_dec_cfg": {
        # 替换为双向LSTM参数（方案1）
        "seq_enc_cfg": {"d_model": 256, "hidden_dim": 256, "num_layers": 2},
        "pred_len": 30,  # 文档4.1节Argoverse 1配置
        "num_proposals": 100,
        "num_modes": 6,
        "d_model": 256
    },
    # 损失权重（文档3.6节）
    "loss_weights": {"alpha":0.5, "beta":1.0, "gamma":0.1}
}
# 适配nuScenes数据集
if CFG["dataset"] == "nuscenes":
    CFG["seq_len"] = 4
    CFG["pred_len"] = 12
    CFG["traj_dec_cfg"]["pred_len"] = 12
    CFG["data_root"] = "D:/datasets/nuscenes/v1.0-trainval"  # 替换为你的nuScenes根目录

# ------------------------------
# 2. 损失函数（文档3.6节）
# ------------------------------
class FiMLoss(nn.Module):
    def __init__(self, alpha, beta, gamma):
        super().__init__()
        self.alpha = alpha  # OGM损失权重
        self.beta = beta  # 轨迹回归损失权重
        self.gamma = gamma  # 模态分类损失权重

        # 1. 修正回归损失定义：使用reduction='none'保留原始维度
        self.reg_loss = nn.SmoothL1Loss(reduction='none')  # Huber损失
        self.ogm_loss = nn.BCELoss()  # OGM二分类损失
        self.cls_loss = nn.CrossEntropyLoss()  # 模态分类损失

    def forward(self, final_trajs, mode_probs, reward, ogm_pred, target_traj, ogm_gt):
        B, K, T, _ = final_trajs.shape  # 解析维度：批量B，模态数K，时间步T

        # 2. 目标轨迹扩展（确保与预测轨迹维度匹配）
        target_traj_expand = target_traj.unsqueeze(1).repeat(1, K, 1, 1)  # (B, K, T, 2)

        # 3. 计算回归损失并压缩维度至(B, K)
        traj_loss_per_mode = self.reg_loss(final_trajs, target_traj_expand)  # (B, K, T, 2)
        traj_loss_per_mode = traj_loss_per_mode.mean(dim=[2, 3])  # 对时间步和坐标维度求平均 → (B, K)

        # 4. 选择最优模态（每个样本损失最小的模态）
        min_mode_idx = traj_loss_per_mode.argmin(dim=1)  # (B,)

        # 5. 计算各部分损失
        reg_loss = traj_loss_per_mode[torch.arange(B), min_mode_idx].mean()  # 最优模态的平均损失
        ogm_loss = self.ogm_loss(ogm_pred, ogm_gt)
        cls_loss = self.cls_loss(mode_probs, min_mode_idx)  # 分类损失：预测最优模态

        # 总损失
        total_loss = self.beta * reg_loss + self.alpha * ogm_loss + self.gamma * cls_loss
        return total_loss, {
            "reg_loss": reg_loss,
            "ogm_loss": ogm_loss,
            "cls_loss": cls_loss
        }

# ------------------------------
# 3. 评估指标（文档4.1节）
# ------------------------------
def calculate_metrics(pred_trajs, pred_probs, target_traj, K=6):
    """计算minADE、minFDE、MR（文档4.1节）"""
    # pred_trajs: (B, K, T, 2)，pred_probs: (B, K)，target_traj: (B, T, 2)
    B, _, T, _ = pred_trajs.shape

    # 计算每个模态的ADE和FDE
    ade_per_mode = torch.norm(pred_trajs - target_traj.unsqueeze(1), dim=-1).mean(dim=2)  # (B, K)
    fde_per_mode = torch.norm(pred_trajs[:, :, -1] - target_traj[:, -1].unsqueeze(1), dim=-1)  # (B, K)

    # minADE_K：最优模态的ADE
    min_ade, _ = ade_per_mode.min(dim=1)
    min_ade = min_ade.mean().item()

    # minFDE_K：最优模态的FDE
    min_fde, min_idx = fde_per_mode.min(dim=1)
    min_fde = min_fde.mean().item()

    # MR_K：最优模态FDE>2.0m的比例（文档4.1节）
    mr = (fde_per_mode[torch.arange(B), min_idx] > 2.0).float().mean().item()

    # Brier-minFDE_K（文档4.1节）
    best_probs = pred_probs[torch.arange(B), min_idx]  # (B,)
    brier_min_fde = (fde_per_mode[torch.arange(B), min_idx] + (1 - best_probs)**2).mean().item()

    # Brier score（文档4.1节）
    brier_score = ((1 - best_probs)**2).mean().item()

    return {
        "minADE": round(min_ade, 4),
        "minFDE": round(min_fde, 4),
        "MR": round(mr, 4),
        "brier_minFDE": round(brier_min_fde, 4),
        "brier_score": round(brier_score, 4)
    }


# ------------------------------
# 4. 训练与评估流程
# ------------------------------
def main():
    # 初始化数据集（文档4.1节）
    train_dataset = MotionForecastingDataset(
        data_root=CFG["data_root"],
        dataset_type=CFG["dataset"],
        split="train",
        seq_len=CFG["seq_len"],
        pred_len=CFG["pred_len"]
    )
    val_dataset = MotionForecastingDataset(
        data_root=CFG["data_root"],
        dataset_type=CFG["dataset"],
        split="val",
        seq_len=CFG["seq_len"],
        pred_len=CFG["pred_len"]
    )
    train_loader = DataLoader(train_dataset, batch_size=CFG["batch_size"], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=CFG["batch_size"], shuffle=False, num_workers=4)
    print(f"Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}")

    # 初始化模型（文档3.2节）
    model = FiMModel(
        context_enc_cfg=CFG["context_enc_cfg"],
        intention_reas_cfg=CFG["intention_reas_cfg"],
        traj_dec_cfg=CFG["traj_dec_cfg"]
    ).to(CFG["device"])

    # 初始化损失和优化器
    criterion = FiMLoss(
        alpha=CFG["loss_weights"]["alpha"],
        beta=CFG["loss_weights"]["beta"],
        gamma=CFG["loss_weights"]["gamma"]
    ).to(CFG["device"])
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CFG["lr"],
        weight_decay=CFG["weight_decay"]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])

    # 训练循环
    # 训练循环
    best_val_minfde = float("inf")
    for epoch in range(CFG["epochs"]):
        model.train()
        train_loss = 0.0
        train_metrics = {"reg_loss":0.0, "ogm_loss":0.0, "cls_loss":0.0}

        # 训练批次
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CFG['epochs']} (Train)")
        # 训练批次循环
        for batch in pbar:
            # 清理缓存
            if CFG["device"] == "cuda":
                torch.cuda.empty_cache()

            # 加载数据并显式重置梯度跟踪
            agent_feat = batch["agent_feat"].to(CFG["device"]).requires_grad_(False)
            map_feat = batch["map_feat"].to(CFG["device"]).requires_grad_(False)
            map_mask = batch["map_mask"].to(CFG["device"]).requires_grad_(False)
            target_traj = batch["target_traj"].to(CFG["device"]).requires_grad_(False)

            # 生成OGM Ground Truth
            B, T, _ = target_traj.shape
            H, W = CFG["context_enc_cfg"]["grid_size"]
            ogm_gt = torch.zeros(B, 1, H, W, device=CFG["device"])

            optimizer.zero_grad(set_to_none=True)  # 彻底清零梯度

            # 前向传播
            with torch.enable_grad():  # 仅在此上下文内启用梯度
                final_trajs, mode_probs, reward, ogm_pred = model(
                    agent_feat=agent_feat,
                    map_feat=map_feat,
                    map_mask=map_mask,
                    target_traj=target_traj
                )
                # 计算损失
                loss, loss_dict = criterion(
                    final_trajs=final_trajs,
                    mode_probs=mode_probs,
                    reward=reward,
                    ogm_pred=ogm_pred,
                    target_traj=target_traj,
                    ogm_gt=ogm_gt
                )

            loss.backward(retain_graph=False)
            optimizer.step()

            # 累计损失
            train_loss += loss.item() * agent_feat.shape[0]
            for k, v in loss_dict.items():
                train_metrics[k] += v.item() * agent_feat.shape[0]

            # 进度条更新
            pbar.set_postfix({"loss": loss.item()})

        # 训练 epoch 统计
        train_loss /= len(train_dataset)
        for k in train_metrics:
            train_metrics[k] /= len(train_dataset)
        print(f"\nTrain Epoch {epoch+1}: Loss={train_loss:.4f}, RegLoss={train_metrics['reg_loss']:.4f}, OGM_Loss={train_metrics['ogm_loss']:.4f}")

        # 验证
        model.eval()
        val_metrics = {"minADE":0.0, "minFDE":0.0, "MR":0.0, "brier_minFDE":0.0, "brier_score":0.0}
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{CFG['epochs']} (Val)")
            for batch in pbar:
                # 所有输入张量显式detach()
                agent_feat = batch["agent_feat"].to(CFG["device"]).detach()
                map_feat = batch["map_feat"].to(CFG["device"]).detach()
                map_mask = batch["map_mask"].to(CFG["device"]).detach()
                target_traj = batch["target_traj"].to(CFG["device"]).detach()

                # 前向传播（测试模式）
                final_trajs, mode_probs = model(
                    agent_feat=agent_feat,
                    map_feat=map_feat,
                    map_mask=map_mask,
                    target_traj=None  # 测试时不传入目标轨迹
                )
                # 计算指标
                batch_metrics = calculate_metrics(
                    pred_trajs=final_trajs,
                    pred_probs=mode_probs,
                    target_traj=target_traj,
                    K=CFG["traj_dec_cfg"]["num_modes"]
                )

                # 累计指标
                batch_size = agent_feat.shape[0]
                for k, v in batch_metrics.items():
                    val_metrics[k] += v * batch_size

        # 验证 epoch 统计
        for k in val_metrics:
            val_metrics[k] /= len(val_dataset)
        print(f"Val Epoch {epoch+1}: {val_metrics}")

        # 保存最优模型（基于minFDE）
        if val_metrics["minFDE"] < best_val_minfde:
            best_val_minfde = val_metrics["minFDE"]
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/best_model_{CFG['dataset']}.pth")
            print(f"Best model saved (minFDE={best_val_minfde:.4f})")

        # 更新学习率
        scheduler.step()

    print("Training finished!")


if __name__ == "__main__":
    main()