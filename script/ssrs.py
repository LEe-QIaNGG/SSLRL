import numpy as np
import torch
import torch.nn.functional as F

from network import ResNet, FCNet
from data_augmentation import (
    shannon_augment, cutout_augment, gaussian_noise_augment,
    flip_augment, scale_augment, translate_augment, smooth_augment
)
from tianshou.algorithm.algorithm_base import (
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    TPolicy,
    TrainingStats,
    TrainingStatsWrapper,
)
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import (
    Batch,
    ReplayBuffer,
    to_numpy,
    to_torch,
)
from tianshou.data.batch import BatchProtocol
from tianshou.data.types import RolloutBatchProtocol
from tianshou.data import VectorReplayBuffer as BaseVectorReplayBuffer
from tianshou.data import PrioritizedVectorReplayBuffer as BasePrioritizedVectorReplayBuffer
from script.estimator import Reward_Estimator


def _preprocess_robotics_batch(
    batch: RolloutBatchProtocol,
) -> RolloutBatchProtocol:
    """复制 batch 并在必要时拼接 Robotics 观测."""
    new_batch = Batch()
    for key in batch.get_keys():
        new_batch.__dict__[key] = batch[key]
    batch = new_batch

    def _concat_obs(obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [
                obs_dict["observation"],
                obs_dict["desired_goal"],
                obs_dict["achieved_goal"],
            ],
            axis=-1,
        )

    if isinstance(batch.obs, dict) and all(
        key in batch.obs for key in ("observation", "desired_goal", "achieved_goal")
    ):
        batch.obs = _concat_obs(batch.obs)

    if hasattr(batch, "obs_next") and isinstance(batch.obs_next, dict) and all(
        key in batch.obs_next for key in ("observation", "desired_goal", "achieved_goal")
    ):
        batch.obs_next = _concat_obs(batch.obs_next)

    return batch


class CustomVectorReplayBuffer(BaseVectorReplayBuffer):
    """普通 VectorReplayBuffer 版本的观测拼接."""

    def add(
        self,
        batch: RolloutBatchProtocol,
        buffer_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = _preprocess_robotics_batch(batch)
        return super().add(batch, buffer_ids)


class CustomPrioritizedVectorReplayBuffer(BasePrioritizedVectorReplayBuffer):
    """优先级版本，保留 set_beta 等接口."""

    def add(
        self,
        batch: RolloutBatchProtocol,
        buffer_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = _preprocess_robotics_batch(batch)
        return super().add(batch, buffer_ids)

class SSRSTrainingStats(TrainingStatsWrapper):
    def __init__(
        self,
        wrapped_stats: TrainingStats,
        *,
        L_r_loss: float,
        L_s_loss: float,
        L_QV_loss: float,
    ) -> None:
        self.L_r_loss = L_r_loss
        self.L_s_loss = L_s_loss
        self.L_QV_loss = L_QV_loss
        super().__init__(wrapped_stats)

class _SSRSMixin:
    def __init__(
        self,
        *,
        model: Reward_Estimator,
        reward_scale: float,
        is_L2: bool = False,
    ) -> None:
        """
        :param model: the reward estimator.
        """
        self.model = model
        self.reward_scale = reward_scale
        self.is_L2 = is_L2

    def _ssrs_preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> None:
        """
        预处理 batch，计算新的 reward
        注意：obs 格式转换已在 CustomVectorReplayBuffer 中完成，这里直接使用数组格式
        """
        if self.model.start_shaping:
            confidence_scores, loss_QV = self.model.get_QVconfidence(
                batch.obs, batch.act, batch.obs_next, is_L2=self.is_L2
            )
            new_rew = self.model.forward(confidence_scores)
            mask_nonzero = batch.rew != 0
            new_rew[mask_nonzero]=0
            batch_size = len(batch.rew)
            loss_qv_vector = np.full(
                shape=(batch_size,),
                fill_value=float(loss_QV.detach().item() if torch.is_tensor(loss_QV) else loss_QV),
                dtype=np.float32,
            )
            batch.policy = Batch(orig_rew=np.copy(batch.rew), loss_QV=loss_qv_vector)
            batch.rew += to_numpy(new_rew * self.reward_scale)

    @staticmethod
    def _ssrs_postprocess_batch(batch: BatchProtocol) -> None:
        if hasattr(batch, 'policy') and hasattr(batch.policy, 'orig_rew'):
            batch.rew = batch.policy.orig_rew

    def _ssrs_update(
        self,
        batch: RolloutBatchProtocol,
        original_stats: TrainingStats,
    ) -> SSRSTrainingStats:
        """
        更新 SSRS 网络和 true reward list
        参考 training_functions.py 中的 update 方法
        """
        if not self.model.start_shaping:
            self.model.update_true_reward(batch.rew)
            return SSRSTrainingStats(
                original_stats,
                L_r_loss=0,
                L_s_loss=0,
                L_QV_loss=0,
            )

        else:
            obs = batch.obs
            obs_next = batch.obs_next
            act = batch.act
            original_rew = batch.policy.orig_rew
            mask_nonzero = original_rew != 0
            mask_zero = ~mask_nonzero

            loss_nonzero = self.model.compute_nonzero_loss(
                obs[mask_nonzero], act[mask_nonzero], obs_next[mask_nonzero], original_rew[mask_nonzero]
            )
            loss_zero = self.model.compute_zero_loss(obs[mask_zero], act[mask_zero], obs_next[mask_zero])

            alpha = 0.5
            loss_qv_tensor = torch.as_tensor(
                batch.policy.loss_QV, device=self.model.device, dtype=torch.float32
            )
            loss_qv_value = loss_qv_tensor.mean()
            total_loss = (1 - alpha) * loss_nonzero + alpha * loss_zero + loss_qv_value

            if total_loss.requires_grad and total_loss.detach().item() > 0:
                self.model.optim_Q.zero_grad()
                self.model.optim_V.zero_grad()
                total_loss.backward()
                self.model.optim_Q.step()
                self.model.optim_V.step()

            return SSRSTrainingStats(
                original_stats,
                L_r_loss=loss_nonzero.item() if torch.is_tensor(loss_nonzero) else float(loss_nonzero),
                L_s_loss=loss_zero.item() if torch.is_tensor(loss_zero) else float(loss_zero),
                L_QV_loss=loss_qv_value.item(),
            )

class SSRSOffPolicyWrapper(OffPolicyWrapperAlgorithm[TPolicy], _SSRSMixin):
    def __init__(
        self,
        *,
        wrapped_algorithm: OffPolicyAlgorithm[TPolicy],
        model: Reward_Estimator,
        reward_scale: float,
        is_L2: bool = False,
    ) -> None:
        """
        :param wrapped_algorithm: the base algorithm to which we want to add the SSRS.

        """
        OffPolicyWrapperAlgorithm.__init__(
            self,
            wrapped_algorithm=wrapped_algorithm,
        )
        _SSRSMixin.__init__(self,model=model, reward_scale=reward_scale, is_L2=is_L2)

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> RolloutBatchProtocol:
        self._ssrs_preprocess_batch(batch)
        return super()._preprocess_batch(batch, buffer, indices)

    def _postprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> None:
        super()._postprocess_batch(batch, buffer, indices)
        self._ssrs_postprocess_batch(batch)

    def _wrapper_update_with_batch(
        self,
        batch: RolloutBatchProtocol,
        original_stats: TrainingStats,
    ) -> SSRSTrainingStats:
        return self._ssrs_update(batch, original_stats)





