import os
import numpy as np
import pandas as pd
import json
import torch
from torch.utils.data import Dataset
from nuscenes import NuScenes
#from nuscenes.forecasting.forecasting_helper import NuScenesForecastingHelper
from nuscenes.nuscenes import NuScenes
import json
import os
from nuscenes.map_expansion.map_api import NuScenesMap

class MotionForecastingDataset(Dataset):
    """
    数据集加载类：适配文档2507.12083v1.pdf的轨迹预测任务
    支持Argoverse 1和nuScenes（含Mini版本）数据集，按文档要求完成坐标归一化和向量化特征提取
    """

    def __init__(self, data_root, dataset_type, split, seq_len, pred_len):
        """
        参数说明（匹配文档4.1节实验设置）：
        - data_root: 数据集根目录（如Argoverse 1的"D:/datasets/argoverse1"）
        - dataset_type: 数据集类型，可选"argoverse1"或"nuscenes"
        - split: 数据拆分，可选"train"/"val"/"test"
        - seq_len: 历史观测帧数（Argoverse 1=20，nuScenes=4，文档3.1节 T_h）
        - pred_len: 未来预测帧数（Argoverse 1=30，nuScenes=12，文档3.1节 T_f）
        """
        self.data_root = data_root
        self.dataset_type = dataset_type
        self.split = split
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data = self._load_data()  # 加载原始数据（未归一化）

    def _load_data(self):
        """按数据集类型加载原始数据，匹配文档4.1节数据格式要求"""
        if self.dataset_type == "argoverse1":
            return self._load_argoverse1()
        elif self.dataset_type == "nuscenes":
            return self._load_nuscenes()
        else:
            raise ValueError(f"不支持的数据集类型：{self.dataset_type}，仅支持'argoverse1'/'nuscenes'")

    def _load_argoverse1(self):
        """加载Argoverse 1数据集（文档Tab.1/Tab.2实验数据）"""
        data_dir = os.path.join(self.data_root, self.split)
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Argoverse 1 {self.split}目录不存在：{data_dir}")

        scenes = []
        # 遍历所有场景文件夹（每个文件夹对应1个驾驶场景）
        for scene_folder in os.listdir(data_dir):
            scene_path = os.path.join(data_dir, scene_folder)
            traj_csv_path = os.path.join(scene_path, f"{scene_folder}.csv")
            map_json_path = os.path.join(scene_path, "hd_map.json")

            # 1. 读取智能体轨迹数据（文档3.3节向量化智能体特征来源）
            traj_df = pd.read_csv(traj_csv_path)
            # 提取目标智能体（取track_id=0的主车，符合文档"目标智能体"定义）
            target_traj_df = traj_df[traj_df["track_id"] == 0].sort_values("timestamp")
            if len(target_traj_df) < self.seq_len + self.pred_len:
                continue  # 跳过帧数不足的场景（避免数据不完整）

            # 2. 提取历史轨迹（含位置、速度，匹配文档3.3节 (x,y,vel_x,vel_y) 特征）
            history_pos = target_traj_df[["x", "y"]].iloc[:self.seq_len].values  # (seq_len, 2)
            # 计算速度（相邻帧差分，10Hz采样，文档4.1节Argoverse 1采样频率）
            history_vel = np.diff(history_pos, axis=0)  # (seq_len-1, 2)
            history_vel = np.pad(history_vel, ((1, 0), (0, 0)), mode="constant")  # 补全为(seq_len, 2)
            history_feat = np.concatenate([history_pos, history_vel], axis=1)  # (seq_len, 4)

            # 3. 提取未来轨迹（目标标注，文档3.1节预测目标）
            future_traj = target_traj_df[["x", "y"]].iloc[
                self.seq_len:self.seq_len + self.pred_len].values  # (pred_len, 2)

            # 4. 提取HD地图特征（车道线中心坐标，文档3.3节向量化地图特征）
            with open(map_json_path, "r") as f:
                hd_map = json.load(f)
            map_feat = []
            for lane in hd_map["lane_segments"]:
                # 取车道线中心坐标（x,y），忽略z轴（文档采用BEV视角，3.3节）
                lane_center = np.array(lane["centerline"])[:, :2]
                map_feat.append(lane_center)
            map_feat = np.array(map_feat, dtype=object)  # (N_m, N_s, 2)，N_m=车道数，N_s=车道段数

            scenes.append({
                "agent_feat": history_feat,
                "map_feat": map_feat,
                "target_traj": future_traj
            })
        return scenes


    # 完整修改后的代码段：
    def _load_nuscenes(self):
        """加载nuScenes数据集（完全适配Mini版本，无需forecasting目录）"""
        # 初始化nuScenes（自动动适配版本）
        if "mini" in self.data_root:
            nusc_version = "v1.0-mini"
        else:
            nusc_version = "v1.0-trainval"

        try:
            nusc = NuScenes(version=nusc_version, dataroot=self.data_root, verbose=False)
        except Exception as e:
            raise RuntimeError(f"nuScenes初始化失败：{e}，请检查数据集路径")

        # 手动划分训练/验证场景（按场景时间顺序）
        total_scenes = nusc.scene
        if self.split == "train":
            selected_scenes = total_scenes[:int(0.8 * len(total_scenes))]  # 80%训练
        else:
            selected_scenes = total_scenes[int(0.8 * len(total_scenes)):]  # 20%验证

        nusc_data = []
        for scene in selected_scenes:
            # 获取场景所有样本token（按时间顺序）
            sample_tokens = []
            current_sample_token = scene["first_sample_token"]
            while current_sample_token:
                sample_tokens.append(current_sample_token)
                current_sample = nusc.get("sample", current_sample_token)
                current_sample_token = current_sample["next"]

            # 筛选足够长度的场景（至少需要历史+预测帧数）
            if len(sample_tokens) < self.seq_len + self.pred_len:
                continue

            # 提取场景中所有车辆实例（优先选择汽车类）
            vehicle_instances = []
            first_sample = nusc.get("sample", sample_tokens[0])
            for ann_token in first_sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                if ann["category_name"].startswith("vehicle"):
                    vehicle_instances.append(ann["instance_token"])

            if not vehicle_instances:
                continue  # 跳过无车辆的场景

            # 选择第一个车辆实例作为目标智能体
            instance_token = vehicle_instances[0]

            # 提取目标智能体的轨迹
            history_pos = []
            future_pos = []
            for idx, sample_token in enumerate(sample_tokens):
                sample = nusc.get("sample", sample_token)
                # 查找目标智能体在当前样本中的标注
                ann_token = None
                for ann in sample["anns"]:
                    ann_record = nusc.get("sample_annotation", ann)
                    if ann_record["instance_token"] == instance_token:
                        ann_token = ann
                        break
                if not ann_token:
                    continue  # 跳过无目标的样本

                # 获取位置信息（x,y坐标）
                ann_record = nusc.get("sample_annotation", ann_token)
                pos = ann_record["translation"][:2]  # (x, y)

                # 区分历史和未来轨迹
                if idx < self.seq_len:
                    history_pos.append(pos)
                elif idx < self.seq_len + self.pred_len:
                    future_pos.append(pos)

            # 过滤帧数不足的轨迹
            if len(history_pos) < self.seq_len or len(future_pos) < self.pred_len:
                continue

            # 截断到固定长度
            history_pos = np.array(history_pos[:self.seq_len])  # (seq_len, 2)
            future_pos = np.array(future_pos[:self.pred_len])  # (pred_len, 2)

            # 计算历史速度（2Hz→10Hz：×5转换）
            history_vel = np.diff(history_pos, axis=0) * 5  # (seq_len-1, 2)
            history_vel = np.pad(history_vel, ((1, 0), (0, 0)), mode="constant")  # 补全为(seq_len, 2)
            history_feat = np.concatenate([history_pos, history_vel], axis=1)  # (seq_len, 4)

            # 提取HD地图特征（车道线）- 兼容多版本API的实现
            map_feat = []
            try:
                # 获取地图名称（location）
                log_record = nusc.get("log", scene["log_token"])
                map_name = log_record["location"]

                # 尝试从nuscenes.map_expansion加载地图
                try:
                    from nuscenes.map_expansion.map_api import NuScenesMap
                    nusc_map = NuScenesMap(dataroot=self.data_root, map_name=map_name)

                    # 方法1：通过lanes属性直接获取（适用于多数版本）
                    if hasattr(nusc_map, 'lanes'):
                        lanes = nusc_map.lanes
                    # 方法2：通过records获取（旧版本兼容）
                    elif hasattr(nusc_map, 'records') and 'lane' in nusc_map.records:
                        lanes = nusc_map.records['lane'].values()
                    # 方法3：通过get方法+lane_tokens获取（标准API）
                    elif hasattr(nusc_map, 'get') and hasattr(nusc_map, 'lane_tokens'):
                        lanes = [nusc_map.get('lane', token) for token in nusc_map.lane_tokens]
                    else:
                        raise AttributeError("未找到可用的车道线数据")

                    # 提取车道线多边形坐标
                    for lane in lanes:
                        if "polygon" in lane:
                            # 只保留x,y坐标，忽略z轴（BEV视角）
                            lane_poly = np.array(lane["polygon"])[:, :2]
                            map_feat.append(lane_poly)

                # 回退方案：从map_record获取（基础API兼容）
                except (ImportError, AttributeError):
                    map_record = nusc.get("map", log_record["map_token"])
                    # 处理不同版本map_record中车道线的字段差异
                    if "lane" in map_record:
                        lanes = map_record["lane"]  # 单数形式
                    elif "lanes" in map_record:
                        lanes = map_record["lanes"]  # 复数形式
                    else:
                        raise KeyError("map_record中未找到车道线数据")

                    for lane in lanes:
                        if "polygon" in lane:
                            lane_poly = np.array(lane["polygon"])[:, :2]
                            map_feat.append(lane_poly)

            except Exception as e:
                print(f"提取车道线失败：{e}，使用空地图特征")
                # 即使地图提取失败，也保留该样本（后续__getitem__会处理空地图）

            # 确保map_feat始终为数组类型（避免后续处理出错）
            map_feat = np.array(map_feat, dtype=object)

            nusc_data.append({
                "agent_feat": history_feat,
                "map_feat": map_feat,
                "target_traj": future_pos
            })

        if not nusc_data:
            raise ValueError(f"未找到符合条件的{self.split}场景，请检查数据集或调整seq_len/pred_len")

        return nusc_data

    def normalize_coords(self, history_feat, future_traj, map_feat):
        """
        坐标归一化：按文档3.1节"目标智能体中心坐标系"要求，将所有元素归一化到目标智能体最后一帧状态
        - 平移：以目标智能体最后一帧位置为原点
        - 旋转：以目标智能体航向角为x轴（通过最后两帧方向计算）
        """
        # 1. 计算原点（目标智能体最后一帧位置）
        origin = history_feat[-1, :2]  # (x0, y0)

        # 2. 计算航向角（通过最后两帧位置差计算，文档3.1节）
        delta_pos = history_feat[-1, :2] - history_feat[-2, :2]
        heading = np.arctan2(delta_pos[1], delta_pos[0])  # 航向角（弧度）

        # 3. 旋转矩阵（逆时针旋转-heading，使航向角对齐x轴）
        rot_mat = np.array([
            [np.cos(-heading), -np.sin(-heading)],
            [np.sin(-heading), np.cos(-heading)]
        ])

        # 4. 归一化智能体特征（位置部分，速度部分无需旋转，文档3.3节）
        history_feat[:, :2] = (history_feat[:, :2] - origin) @ rot_mat.T  # 位置归一化
        # 归一化未来轨迹
        future_traj = (future_traj - origin) @ rot_mat.T
        # 归一化地图特征
        normalized_map = []
        for lane in map_feat:
            normalized_lane = (lane - origin) @ rot_mat.T
            normalized_map.append(normalized_lane)
        normalized_map = np.array(normalized_map, dtype=object)

        return history_feat, future_traj, normalized_map

    def __getitem__(self, idx):
        """获取单条数据：执行坐标归一化，返回模型可直接使用的张量"""
        raw_data = self.data[idx]
        history_feat = raw_data["agent_feat"].copy()
        future_traj = raw_data["target_traj"].copy()
        map_feat = raw_data["map_feat"].copy()

        # 执行坐标归一化
        history_feat, future_traj, map_feat = self.normalize_coords(
            history_feat, future_traj, map_feat
        )

        # 处理地图特征（增加空地图判断）
        if len(map_feat) == 0:
            # 当没有地图特征时，创建一个空张量（避免堆叠失败）
            padded_map = torch.zeros(0, 0, 2, dtype=torch.float32)  # (0, 0, 2)
            map_mask = torch.zeros(0, dtype=torch.int32)
        else:
            # 正常处理有地图特征的情况
            max_lane_len = max([len(lane) for lane in map_feat])
            padded_map = []
            for lane in map_feat:
                pad_len = max_lane_len - len(lane)
                padded_lane = np.pad(lane, ((0, pad_len), (0, 0)), mode="constant", constant_values=0)
                padded_map.append(padded_lane)
            padded_map = np.stack(padded_map, axis=0)  # (N_m, max_lane_len, 2)
            padded_map = torch.tensor(padded_map, dtype=torch.float32)
            map_mask = torch.tensor([len(lane) for lane in map_feat], dtype=torch.int32)

        return {
            "agent_feat": torch.tensor(history_feat, dtype=torch.float32),  # (seq_len, 4)
            "map_feat": padded_map,
            "target_traj": torch.tensor(future_traj, dtype=torch.float32),  # (pred_len, 2)
            "map_mask": map_mask
        }

    def __len__(self):
        """返回数据集长度（匹配文档4.1节数据规模：Argoverse 1 train≈206k，val≈39k）"""
        return len(self.data)


# ------------------------------
# 测试代码（验证数据集加载与归一化效果，文档4.1节配置）
# ------------------------------
if __name__ == "__main__":
    # 1. 测试Argoverse 1加载（文档Tab.1实验配置）
    print("=" * 50)
    print("测试Argoverse 1数据集加载（文档4.1节配置）")
    argo_dataset = MotionForecastingDataset(
        data_root="D:/datasets/argoverse1",  # 替换为你的Argoverse 1根目录
        dataset_type="argoverse1",
        split="val",
        seq_len=20,  # T_h=20，文档4.1节
        pred_len=30  # T_f=30，文档4.1节
    )
    print(f"Argoverse 1 val集场景数：{len(argo_dataset)}")  # 预期≈39k
    argo_batch = argo_dataset[0]
    print(f"Argoverse 1 agent_feat形状：{argo_batch['agent_feat'].shape}")  # 预期(20,4)
    print(f"Argoverse 1 target_traj形状：{argo_batch['target_traj'].shape}")  # 预期(30,2)
    # 验证归一化：最后一帧位置是否为原点（文档3.1节要求）
    assert torch.allclose(argo_batch["agent_feat"][-1, :2], torch.tensor([0.0, 0.0])), \
        "Argoverse 1归一化失败：目标智能体最后一帧未对齐原点"

    # 2. 测试nuScenes Mini加载（文档Tab.3调试配置）
    print("\n" + "=" * 50)
    print("测试nuScenes Mini数据集加载（文档4.1节配置）")
    nusc_dataset = MotionForecastingDataset(
        data_root="D:/datasets/nuscenes/v1.0-trainval",  # 替换为你的nuScenes Mini根目录
        dataset_type="nuscenes",
        split="val",
        seq_len=4,  # T_h=4，文档4.1节
        pred_len=12  # T_f=12，文档4.1节
    )
    print(f"nuScenes Mini val集场景数：{len(nusc_dataset)}")  # 预期=5
    nusc_batch = nusc_dataset[0]
    print(f"nuScenes agent_feat形状：{nusc_batch['agent_feat'].shape}")  # 预期(4,4)
    print(f"nuScenes target_traj形状：{nusc_batch['target_traj'].shape}")  # 预期(12,2)
    # 验证归一化：最后一帧位置是否为原点（文档3.1节要求）
    assert torch.allclose(nusc_batch["agent_feat"][-1, :2], torch.tensor([0.0, 0.0])), \
        "nuScenes归一化失败：目标智能体最后一帧未对齐原点"

    print("\n" + "=" * 50)
    print("所有测试通过，data_loader.py符合文档2507.12083v1.pdf的数据集加载需求")