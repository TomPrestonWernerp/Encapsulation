#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
强化学习训练模块
使用PPO算法优化物理参数
包含LidarEnvironment环境、Fernald反演、奖励函数
"""
import os
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from datetime import datetime
from scipy.signal import savgol_filter

# 导入全局配置
from config import (
    OUTPUT_DIR, PROCESSED_DATA_FILE, PRETRAINED_MODEL_FILE,
    MODEL_A_FILE, MODEL_B_FILE, TRAINING_LOG_A_FILE, TRAINING_LOG_B_FILE,
    BATCH_SIZE, LEARNING_RATE, GAMMA, GAE_LAMBDA,
    CLIP_EPSILON, UPDATE_EPOCHS, MAX_GRAD_NORM, ENTROPY_COEF,
    MAX_EPISODES, EPISODE_LENGTH,
    S_MIN, S_MAX, K_PM25_MIN, K_PM25_MAX, K_PM10_MIN, K_PM10_MAX,
    STATION_FEATURE_DIM, DISTANCE_GATES, ANGLE_GATES,
    YAW_ANGLE, STATIONS, REGION_A, REGION_B,
    REWARD_WEIGHT_CONCENTRATION, REWARD_WEIGHT_SIGNAL, REWARD_WEIGHT_PHYSICAL,
    MOLECULAR_EXTINCTION_1550NM, MOLECULAR_LIDAR_RATIO,
    device, print_config
)


# ==================== 神经网络（从06_PretrainModel导入或重新定义） ====================

class SignalCNN(nn.Module):
    """雷达信号CNN特征提取器"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 10))
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 5 * 10, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class StationFeatureExtractor(nn.Module):
    """站点特征MLP提取器"""

    def __init__(self, input_dim=STATION_FEATURE_DIM, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        return self.net(x)


class CombinedActor(nn.Module):
    """Actor网络"""

    def __init__(self, station_dim=STATION_FEATURE_DIM):
        super().__init__()
        self.signal_cnn = SignalCNN()
        self.station_fc = nn.Sequential(
            nn.Linear(station_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.actor_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.mu_layer = nn.Linear(64, 3)
        self.log_std = nn.Parameter(torch.zeros(3))
        self.dropout_enabled = True

    def set_pretrain_mode(self, mode=True):
        self.dropout_enabled = not mode
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.3 if self.dropout_enabled else 0.0

    def forward(self, signal, station_features):
        signal_feat = self.signal_cnn(signal)
        station_feat = self.station_fc(station_features)
        combined = torch.cat([signal_feat, station_feat], dim=1)
        fused = self.fusion(combined)
        actor_out = self.actor_head(fused)
        mu = torch.tanh(self.mu_layer(actor_out))
        std = torch.exp(self.log_std.clamp(-2, 0.5))
        return mu, std


class CombinedCritic(nn.Module):
    """Critic网络"""

    def __init__(self, station_dim=STATION_FEATURE_DIM):
        super().__init__()
        self.signal_cnn = SignalCNN()
        self.station_fc = nn.Sequential(
            nn.Linear(station_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.critic_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, signal, station_features):
        signal_feat = self.signal_cnn(signal)
        station_feat = self.station_fc(station_features)
        combined = torch.cat([signal_feat, station_feat], dim=1)
        fused = self.fusion(combined)
        value = self.critic_head(fused)
        return value


# ==================== Fernald反演环境 ====================

class LidarEnvironment:
    """激光雷达环境模拟器"""

    def __init__(self, processed_data: List[Dict], deterministic: bool = True):
        """
        初始化环境

        Args:
            processed_data: 处理后的数据列表
            deterministic: 是否确定性模式
        """
        self.data = processed_data
        self.deterministic = deterministic
        self.current_idx = 0

        # 物理参数
        self.S_mol = MOLECULAR_LIDAR_RATIO
        self.alpha_mol = MOLECULAR_EXTINCTION_1550NM

        # 当前状态
        self.current_data = None
        self.station_features = None
        self.sector_signal = None
        self.distances = None

        # 统计信息
        self.normalization = {}

    def set_normalization(self, signal_mean: float, signal_std: float,
                          feature_mean: np.ndarray, feature_std: np.ndarray):
        """设置归一化参数"""
        self.normalization = {
            'signal_mean': signal_mean,
            'signal_std': max(signal_std, 1e-6),
            'feature_mean': feature_mean,
            'feature_std': np.maximum(feature_std, 1e-6)
        }

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """重置环境"""
        if self.deterministic:
            self.current_idx = (self.current_idx + 1) % len(self.data)
        else:
            self.current_idx = np.random.randint(0, len(self.data))

        self.current_data = self.data[self.current_idx]

        # 获取当前状态
        self.sector_signal = self.current_data['sector_signal']
        self.station_features = self.current_data['station_features']
        self.distances = self.current_data['distances']

        # 归一化
        signal_norm = (self.sector_signal - self.normalization['signal_mean']) / self.normalization['signal_std']
        features_norm = (self.station_features - self.normalization['feature_mean']) / self.normalization['feature_std']

        signal_tensor = torch.FloatTensor(signal_norm).unsqueeze(0).to(device)
        features_tensor = torch.FloatTensor(features_norm).unsqueeze(0).to(device)

        return signal_tensor, features_tensor

    def fernald_inversion(self, signal: np.ndarray, S: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fernald反演算法

        Args:
            signal: 距离校正信号
            S: 气溶胶lidar比

        Returns:
            (消光系数, 后向散射系数)
        """
        n_points = len(signal)
        r = self.distances * 1000  # 米

        alpha = np.zeros(n_points)
        beta = np.zeros(n_points)

        beta_mol = self.alpha_mol / self.S_mol

        # 选择参考点
        ref_idx = max(n_points - 20, n_points // 2)

        X_ref = max(signal[ref_idx], 1e-10)

        try:
            # 后向积分
            for i in range(ref_idx - 1, -1, -1):
                X_ratio = max(signal[i] / X_ref, 1e-10)
                dr = r[ref_idx] - r[i]

                exp_term = np.clip(np.exp(2 * (S - self.S_mol) * beta_mol * dr), -50, 50)
                G = X_ratio * exp_term

                # 简化积分
                integral = 0
                for j in range(i + 1, ref_idx):
                    dr_j = r[j] - r[j - 1]
                    X_ratio_j = max(signal[j - 1] / X_ref, 1e-10)
                    exp_term_j = np.clip(np.exp(2 * (S - self.S_mol) * beta_mol * (r[ref_idx] - r[j])), -50, 50)
                    integral += (X_ratio_j * exp_term_j + G) / 2 * dr_j

                beta_denom = 1 / beta_mol + 2 * S * integral
                beta_aer = max(G / beta_denom - beta_mol, 0)

                beta[i] = beta_aer + beta_mol
                alpha[i] = S * beta_aer + self.alpha_mol

            # 前向积分
            for i in range(ref_idx, n_points):
                beta[i] = beta[ref_idx - 1]
                alpha[i] = alpha[ref_idx - 1]

        except Exception:
            beta = np.full(n_points, beta_mol)
            alpha = np.full(n_points, self.alpha_mol)

        # 数值稳定
        alpha = np.clip(alpha, self.alpha_mol, 1.0)
        beta = np.clip(beta, beta_mol, 1.0)

        return alpha, beta

    def compute_reward(self, S: float, k_pm25: float, k_pm10: float) -> Tuple[float, Dict]:
        """
        计算奖励

        Args:
            S: 气溶胶lidar比
            k_pm25: PM2.5质量消光效率
            k_pm10: PM10质量消光效率

        Returns:
            (总奖励, 奖励分量)
        """
        # 执行反演
        alpha, beta = self.fernald_inversion(self.sector_signal, S)

        # 站点位置消光系数
        station_r = self.current_data['station_distance']
        station_idx = np.argmin(np.abs(self.distances - station_r))
        alpha_site = alpha[station_idx]

        # 预测PM浓度
        pm25_pred = alpha_site * 1000 / k_pm25
        pm10_pred = alpha_site * 1000 / k_pm10

        # 真实值
        true_pm25 = self.current_data['PM25']
        true_pm10 = self.current_data['PM10']

        # 浓度一致性奖励
        pm25_safe = max(true_pm25, 5.0)
        pm10_safe = max(true_pm10, 10.0)

        pm25_error = abs(pm25_pred - true_pm25) / pm25_safe
        pm10_error = abs(pm10_pred - true_pm10) / pm10_safe

        concentration_reward = -(
            0.6 * min(pm25_error, 1.0) +
            0.4 * min(pm10_error, 1.0)
        )

        # 信号重建奖励
        signal_mean = np.mean(self.sector_signal)
        signal_std = np.std(self.sector_signal)
        signal_recon_error = np.mean((alpha - signal_mean) ** 2) / max(signal_std ** 2, 1e-6)
        signal_reward = -min(signal_recon_error, 1.0)

        # 物理约束奖励
        physical_reward = 0.0

        # PM10 > PM2.5约束
        if pm10_pred < pm25_pred:
            physical_reward -= 0.5 * (pm25_pred - pm10_pred) / pm25_safe

        # 参数有效性约束
        if S < S_MIN or S > S_MAX:
            physical_reward -= 0.3
        if k_pm25 < K_PM25_MIN or k_pm25 > K_PM25_MAX:
            physical_reward -= 0.3
        if k_pm10 > k_pm25:
            physical_reward -= 0.3

        # 总奖励
        total_reward = (
            REWARD_WEIGHT_CONCENTRATION * concentration_reward +
            REWARD_WEIGHT_SIGNAL * signal_reward +
            REWARD_WEIGHT_PHYSICAL * physical_reward
        )

        reward_components = {
            'concentration_reward': concentration_reward,
            'signal_reward': signal_reward,
            'physical_reward': physical_reward,
            'pm25_pred': pm25_pred,
            'pm10_pred': pm10_pred,
            'pm25_error': pm25_error,
            'pm10_error': pm10_error
        }

        return total_reward, reward_components

    def step(self, action: np.ndarray) -> Tuple[Tuple, float, bool, Dict]:
        """
        执行动作

        Args:
            action: [S, k_pm25, k_pm10]

        Returns:
            (下一状态, 奖励, 是否结束, 信息)
        """
        S, k_pm25, k_pm10 = action

        # 参数范围约束
        S = np.clip(S, S_MIN + 0.1, S_MAX - 0.1)
        k_pm25 = np.clip(k_pm25, K_PM25_MIN + 0.01, K_PM25_MAX - 0.01)
        k_pm10 = np.clip(k_pm10, K_PM10_MIN + 0.01, min(k_pm25 * 0.95, K_PM10_MAX - 0.01))

        # 计算奖励
        reward, components = self.compute_reward(S, k_pm25, k_pm10)

        # 重置到下一个状态
        next_signal, next_features = self.reset()

        done = False  # RL训练不自动结束

        info = {
            'S': S,
            'k_pm25': k_pm25,
            'k_pm10': k_pm10,
            **components
        }

        return (next_signal, next_features), reward, done, info


# ==================== PPO算法 ====================

class PPO:
    """PPO算法实现"""

    def __init__(self, actor: CombinedActor, critic: CombinedCritic):
        """
        初始化PPO

        Args:
            actor: Actor网络
            critic: Critic网络
        """
        self.actor = actor.to(device)
        self.critic = critic.to(device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LEARNING_RATE, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LEARNING_RATE, eps=1e-5)

        # 经验缓冲
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

        # 训练统计
        self.episode_rewards = []
        self.episode_losses = []

    def select_action(self, signal: torch.Tensor, features: torch.Tensor) -> Tuple[np.ndarray, float, float]:
        """
        选择动作

        Args:
            signal: 信号张量
            features: 特征张量

        Returns:
            (动作, log_prob, 价值)
        """
        with torch.no_grad():
            mu, std = self.actor(signal, features)
            dist = Normal(mu, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
            value = self.critic(signal, features)

        # 转换为实际参数
        action_np = action.cpu().numpy()[0]
        S = action_np[0] * (S_MAX - S_MIN) / 2 + (S_MAX + S_MIN) / 2
        k_pm25 = action_np[1] * (K_PM25_MAX - K_PM25_MIN) / 2 + (K_PM25_MAX + K_PM25_MIN) / 2
        k_pm10 = action_np[2] * (K_PM10_MAX - K_PM10_MIN) / 2 + (K_PM10_MAX + K_PM10_MIN) / 2

        return np.array([S, k_pm25, k_pm10]), log_prob.item(), value.item()

    def store_transition(self, state, action, log_prob, value, reward, done):
        """存储经验"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def compute_advantages(self) -> torch.Tensor:
        """计算GAE优势"""
        rewards = torch.FloatTensor(self.rewards).to(device)
        values = torch.FloatTensor(self.values).to(device)
        dones = torch.FloatTensor(self.dones).to(device)

        advantages = []
        gae = 0

        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[i + 1]

            delta = rewards[i] + GAMMA * next_value * (1 - dones[i]) - values[i]
            gae = delta + GAMMA * GAE_LAMBDA * (1 - dones[i]) * gae
            advantages.insert(0, gae)

        advantages = torch.FloatTensor(advantages).to(device)
        returns = advantages + values

        # 归一化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def update(self):
        """更新策略"""
        if len(self.rewards) < BATCH_SIZE:
            return

        advantages, returns = self.compute_advantages()

        # 准备数据
        signals = torch.stack([s[0].squeeze(0) for s in self.states]).to(device)
        features = torch.stack([s[1].squeeze(0) for s in self.states]).to(device)

        # 转换动作为归一化形式
        actions_norm = []
        for action in self.actions:
            S_norm = (action[0] - (S_MAX + S_MIN) / 2) / ((S_MAX - S_MIN) / 2)
            k_pm25_norm = (action[1] - (K_PM25_MAX + K_PM25_MIN) / 2) / ((K_PM25_MAX - K_PM25_MIN) / 2)
            k_pm10_norm = (action[2] - (K_PM10_MAX + K_PM10_MIN) / 2) / ((K_PM10_MAX - K_PM10_MIN) / 2)
            actions_norm.append([S_norm, k_pm25_norm, k_pm10_norm])

        actions_tensor = torch.FloatTensor(actions_norm).to(device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(device)

        # PPO更新
        for epoch in range(UPDATE_EPOCHS):
            # 当前策略的log_prob
            mu, std = self.actor(signals, features)
            dist = Normal(mu, std)
            new_log_probs = dist.log_prob(actions_tensor).sum(-1)
            entropy = dist.entropy().sum(-1).mean()

            # 策略比率
            ratio = torch.exp(new_log_probs - old_log_probs)

            # PPO裁剪
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy

            # Critic损失
            values_pred = self.critic(signals, features).squeeze()
            critic_loss = (values_pred - returns).pow(2).mean()

            # 更新
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM)
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM)
            self.critic_optimizer.step()

        # 清空缓冲
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()


# ==================== RL训练器 ====================

class RLTrainer:
    """强化学习训练器"""

    def __init__(self, region: str = 'A'):
        """
        初始化训练器

        Args:
            region: 区域标识 ('A' 或 'B')
        """
        self.region = region

        self.actor = CombinedActor()
        self.critic = CombinedCritic()
        self.ppo = PPO(self.actor, self.critic)

        self.env = None
        self.processed_data = []
        self.normalization = {}

        # 输出文件
        if region == 'A':
            self.model_file = MODEL_A_FILE
            self.log_file = TRAINING_LOG_A_FILE
        else:
            self.model_file = MODEL_B_FILE
            self.log_file = TRAINING_LOG_B_FILE

        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self) -> bool:
        """加载处理后的数据"""
        if not os.path.exists(PROCESSED_DATA_FILE):
            print(f"错误: 处理数据不存在: {PROCESSED_DATA_FILE}")
            return False

        with open(PROCESSED_DATA_FILE, 'rb') as f:
            data_dict = pickle.load(f)

        all_data = data_dict.get('data', [])
        self.normalization = data_dict.get('normalization', {})

        # 按区域过滤数据
        station_name = STATIONS[REGION_A['station'] if self.region == 'A' else REGION_B['station']]['station_name'] if self.region in ['A', 'B'] else None

        if station_name:
            self.processed_data = [d for d in all_data if d.get('station_name') == station_name]
        else:
            self.processed_data = all_data

        print(f"加载 {len(self.processed_data)} 条数据（区域{self.region}）")
        return len(self.processed_data) > 0

    def load_pretrained_model(self) -> bool:
        """加载预训练模型"""
        if not os.path.exists(PRETRAINED_MODEL_FILE):
            print(f"警告: 预训练模型不存在: {PRETRAINED_MODEL_FILE}")
            return False

        self.actor.load_state_dict(torch.load(PRETRAINED_MODEL_FILE, map_location=device))
        print(f"加载预训练模型: {PRETRAINED_MODEL_FILE}")
        return True

    def train(self, num_episodes: int = MAX_EPISODES) -> Dict:
        """
        执行RL训练

        Args:
            num_episodes: 训练轮数

        Returns:
            训练日志
        """
        print("\n" + "=" * 60)
        print(f"强化学习训练 - 区域{self.region}")
        print("=" * 60)

        # 创建环境
        self.env = LidarEnvironment(self.processed_data, deterministic=True)
        self.env.set_normalization(
            self.normalization.get('signal_mean', 0),
            self.normalization.get('signal_std', 1),
            self.normalization.get('feature_mean', np.zeros(STATION_FEATURE_DIM)),
            self.normalization.get('feature_std', np.ones(STATION_FEATURE_DIM))
        )

        # 训练日志
        training_log = {
            'region': self.region,
            'num_episodes': num_episodes,
            'episode_rewards': [],
            'episode_lengths': [],
            'best_reward': float('-inf'),
            'param_history': []
        }

        best_reward = float('-inf')

        for episode in tqdm(range(num_episodes), desc=f"区域{self.region}训练"):
            state = self.env.reset()
            episode_reward = 0
            episode_length = 0

            for step in range(EPISODE_LENGTH):
                # 选择动作
                signal, features = state
                action, log_prob, value = self.ppo.select_action(signal, features)

                # 执行动作
                next_state, reward, done, info = self.env.step(action)

                # 存储经验
                self.ppo.store_transition(state, action, log_prob, value, reward, done)

                episode_reward += reward
                episode_length += 1

                state = next_state

                # 更新策略
                if len(self.ppo.rewards) >= BATCH_SIZE:
                    self.ppo.update()

                if done:
                    break

            # 记录日志
            training_log['episode_rewards'].append(episode_reward)
            training_log['episode_lengths'].append(episode_length)
            training_log['param_history'].append({
                'S': info['S'],
                'k_pm25': info['k_pm25'],
                'k_pm10': info['k_pm10']
            })

            # 保存最佳模型
            if episode_reward > best_reward:
                best_reward = episode_reward
                training_log['best_reward'] = best_reward
                torch.save(self.actor.state_dict(), self.model_file)

            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(training_log['episode_rewards'][-10:])
                print(f"  Episode {episode+1}: AvgReward={avg_reward:.4f}, Best={best_reward:.4f}")

        print("\n训练完成!")
        print(f"最佳奖励: {best_reward:.4f}")
        print(f"模型已保存到: {self.model_file}")

        # 保存训练日志
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(training_log, f, ensure_ascii=False, indent=2)

        return training_log

    def run_training(self, num_episodes: int = MAX_EPISODES) -> Dict:
        """
        运行完整的RL训练流程

        Args:
            num_episodes: 训练轮数

        Returns:
            训练日志
        """
        print("\n" + "=" * 60)
        print(f"强化学习训练流水线 - 区域{self.region}")
        print("=" * 60)
        print_config()

        # 1. 加载数据
        if not self.load_data():
            return {}

        # 2. 加载预训练模型
        self.load_pretrained_model()

        # 3. 训练
        log = self.train(num_episodes)

        return log


if __name__ == "__main__":
    print("\n选择训练区域:")
    print("  1. 区域A（东阳环保大楼）")
    print("  2. 区域B（广厦学院）")
    print("  3. 同时训练两个区域")

    choice = input("请输入模式编号（默认1）：").strip()

    if choice == '2':
        trainer = RLTrainer(region='B')
        trainer.run_training()
    elif choice == '3':
        trainer_a = RLTrainer(region='A')
        trainer_a.run_training()

        trainer_b = RLTrainer(region='B')
        trainer_b.run_training()
    else:
        trainer = RLTrainer(region='A')
        trainer.run_training()