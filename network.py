
from collections.abc import Sequence,Callable
from typing import Any, TypeVar,Generic,no_type_check,TypeAlias
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn
from tianshou.data.types import TObs
from tianshou.utils.net.discrete import NoisyLinear
from tianshou.data import Batch
from tianshou.utils.net.discrete import NoisyLinear

ModuleType = type[nn.Module]
ArgsType = tuple[Any, ...] | dict[Any, Any] | Sequence[tuple[Any, ...]] | Sequence[dict[Any, Any]]
TLinearLayer: TypeAlias = Callable[[int, int], nn.Module]

T = TypeVar("T")
TRecurrentState = TypeVar("TRecurrentState", bound=Any)

class ResidualBlock(torch.nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.fc1 = torch.nn.Linear(in_features, in_features)
        self.fc2 = torch.nn.Linear(in_features, in_features)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        out += residual
        return self.relu(out)

class ResNet(torch.nn.Module):
    def __init__(self, input_dim, num_reward, num_blocks=3):
        super(ResNet, self).__init__()
        self.input_dim = input_dim
        self.fc_in = torch.nn.Linear(self.input_dim, 64)
        self.blocks = torch.nn.ModuleList([ResidualBlock(64) for _ in range(num_blocks)])
        self.fc_out = torch.nn.Linear(64, num_reward)
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.fc_in(x))
        for block in self.blocks:
            x = block(x)
        x = self.fc_out(x)
        x = self.softmax(x)
        return x

class FCNet(torch.nn.Module):
    def __init__(self, input_dim, num_reward):
        super(FCNet, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, 128)
        self.fc2 = torch.nn.Linear(128, 64)
        self.fc3 = torch.nn.Linear(64, 32)
        self.fc_out = torch.nn.Linear(32, num_reward)
        self.dropout = torch.nn.Dropout(0.2)
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc_out(x)
        x = self.softmax(x)
        return x

class NetBase(nn.Module, Generic[TRecurrentState], ABC):
    """Interface for NNs used in policies."""

    @abstractmethod
    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        state: TRecurrentState | None = None,
        info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, TRecurrentState | None]:
        pass

def miniblock(
    input_size: int,
    output_size: int = 0,
    norm_layer: ModuleType | None = None,
    norm_args: tuple[Any, ...] | dict[Any, Any] | None = None,
    activation: ModuleType | None = None,
    act_args: tuple[Any, ...] | dict[Any, Any] | None = None,
    linear_layer: TLinearLayer = nn.Linear,
) -> list[nn.Module]:
    """Construct a miniblock with given input/output-size, norm layer and activation."""
    layers: list[nn.Module] = [linear_layer(input_size, output_size)]
    if norm_layer is not None:
        if isinstance(norm_args, tuple):
            layers += [norm_layer(output_size, *norm_args)]
        elif isinstance(norm_args, dict):
            layers += [norm_layer(output_size, **norm_args)]
        else:
            layers += [norm_layer(output_size)]
    if activation is not None:
        if isinstance(act_args, tuple):
            layers += [activation(*act_args)]
        elif isinstance(act_args, dict):
            layers += [activation(**act_args)]
        else:
            layers += [activation()]
    return layers


class MLP(nn.Module):
    """Simple MLP backbone.

    Create a MLP of size input_dim * hidden_sizes[0] * hidden_sizes[1] * ...
    * hidden_sizes[-1] * output_dim

    :param input_dim: dimension of the input vector.
    :param output_dim: dimension of the output vector. If set to 0, there
        is no final linear layer.
    :param hidden_sizes: shape of MLP passed in as a list, not including
        input_dim and output_dim.
    :param norm_layer: use which normalization before activation, e.g.,
        ``nn.LayerNorm`` and ``nn.BatchNorm1d``. Default to no normalization.
        You can also pass a list of normalization modules with the same length
        of hidden_sizes, to use different normalization module in different
        layers. Default to no normalization.
    :param activation: which activation to use after each layer, can be both
        the same activation for all layers if passed in nn.Module, or different
        activation for different Modules if passed in a list. Default to
        nn.ReLU.
    :param device: which device to create this model on. Default to None.
    :param linear_layer: use this module as linear layer. Default to nn.Linear.
    :param flatten_input: whether to flatten input data. Default to True.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 0,
        hidden_sizes: Sequence[int] = (),
        norm_layer: ModuleType | Sequence[ModuleType] | None = None,
        norm_args: ArgsType | None = None,
        activation: ModuleType | Sequence[ModuleType] | None = nn.ReLU,
        act_args: ArgsType | None = None,
        device: str | int | torch.device | None = None,
        linear_layer: TLinearLayer = nn.Linear,
        flatten_input: bool = False,
    ) -> None:
        super().__init__()
        self.device = device
        if norm_layer:
            if isinstance(norm_layer, list):
                assert len(norm_layer) == len(hidden_sizes)
                norm_layer_list = norm_layer
                if isinstance(norm_args, list):
                    assert len(norm_args) == len(hidden_sizes)
                    norm_args_list = norm_args
                else:
                    norm_args_list = [norm_args for _ in range(len(hidden_sizes))]
            else:
                norm_layer_list = [norm_layer for _ in range(len(hidden_sizes))]
                norm_args_list = [norm_args for _ in range(len(hidden_sizes))]
        else:
            norm_layer_list = [None] * len(hidden_sizes)
            norm_args_list = [None] * len(hidden_sizes)
        if activation:
            if isinstance(activation, list):
                assert len(activation) == len(hidden_sizes)
                activation_list = activation
                if isinstance(act_args, list):
                    assert len(act_args) == len(hidden_sizes)
                    act_args_list = act_args
                else:
                    act_args_list = [act_args for _ in range(len(hidden_sizes))]
            else:
                activation_list = [activation for _ in range(len(hidden_sizes))]
                act_args_list = [act_args for _ in range(len(hidden_sizes))]
        else:
            activation_list = [None] * len(hidden_sizes)
            act_args_list = [None] * len(hidden_sizes)
        hidden_sizes = [input_dim, *list(hidden_sizes)]
        model = []
        for in_dim, out_dim, norm, norm_args, activ, act_args in zip(
            hidden_sizes[:-1],
            hidden_sizes[1:],
            norm_layer_list,
            norm_args_list,
            activation_list,
            act_args_list,
            strict=True,
        ):
            model += miniblock(in_dim, out_dim, norm, norm_args, activ, act_args, linear_layer)
        if output_dim > 0:
            model += [linear_layer(hidden_sizes[-1], output_dim)]
        self.output_dim = output_dim or hidden_sizes[-1]
        self.model = nn.Sequential(*model)
        self.flatten_input = flatten_input

    @no_type_check
    def forward(self, obs: np.ndarray | torch.Tensor) -> torch.Tensor:
        obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        if self.flatten_input:
            obs = obs.flatten(1)
        return self.model(obs)

class DQNet(NetBase[Any]):
    """Reference: Human-level control through deep reinforcement learning.

    For advanced usage (how to customize the network), please refer to
    :ref:`build_the_network`.
    """

    def __init__(
        self,
        input_dim: int,
        action_shape: Sequence[int] | int,
        device: str | int | torch.device = "cpu",
        features_only: bool = False,
        output_dim_added_layer: int = 128,
        layer_init: Callable[[nn.Module], nn.Module] = lambda x: x,
    ) -> None:
        # TODO: Add docstring
        if not features_only and output_dim_added_layer is not None:
            raise ValueError(
                "Should not provide explicit output dimension using `output_dim_added_layer` when `features_only` is true.",
            )
        super().__init__()
        self.device = device
        self.net = MLP(
            input_dim=input_dim,
            output_dim=64,
            hidden_sizes=[128, 128, 128],
            norm_layer=None,
            norm_args=None,
            activation=nn.ReLU,
            act_args=None,
            linear_layer= nn.Linear,
            flatten_input=False,
        )
        if not features_only:
            action_dim = int(np.prod(action_shape))
            self.net = nn.Sequential(
                self.net,
                layer_init(nn.Linear(64, action_dim)),
                nn.ReLU(inplace=True),
            )
            self.output_dim = action_dim
        elif output_dim_added_layer is not None:
            self.net = nn.Sequential(
                self.net,
                layer_init(nn.Linear(64, output_dim_added_layer)),
                nn.ReLU(inplace=True),
            )
            self.output_dim = output_dim_added_layer
        else:
            self.output_dim = 64
    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        state: Any | None = None,
        info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Any]:
        r"""Mapping: s -> Q(s, \*)."""
        obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        return self.net(obs), state

class C51Net(DQNet):
    """C51Net for ram"""

    def __init__(
        self,
        *,
        input_dim: int,
        action_shape: Sequence[int],
        num_atoms: int = 51,
        device: str | int | torch.device = "cpu",
    ) -> None:
        self.action_num = int(np.prod(action_shape))
        super().__init__(input_dim=input_dim, action_shape=[self.action_num * num_atoms], 
        device=device, features_only=False, output_dim_added_layer=None)
        self.num_atoms = num_atoms

    def forward(
        self,
        obs: TObs,
        state: T | None = None,
        info: dict[str, T] | None = None,
    ) -> tuple[torch.Tensor, T | None]:
        r"""Mapping: x -> Z(x, \*)."""
        obs, state = super().forward(obs)
        obs = obs.view(-1, self.num_atoms).softmax(dim=-1)
        obs = obs.view(-1, self.action_num, self.num_atoms)
        return obs, state


class RainbowRamNet(nn.Module):
    """RAM 版本的 Rainbow 网络，复刻官方 Q/V 头逻辑."""

    def __init__(
        self,
        *,
        state_shape: int | Sequence[int],
        action_shape: Sequence[int] | int,
        num_atoms: int = 51,
        noisy_std: float = 0.5,
        is_dueling: bool = True,
        is_noisy: bool = True,
        hidden_sizes: Sequence[int] = (512, 512),
    ) -> None:
        super().__init__()
        self.obs_dim = int(np.prod(state_shape))
        self.action_dim = int(np.prod(action_shape))
        self.num_atoms = num_atoms
        self.is_dueling = is_dueling

        def linear_layer(in_dim: int, out_dim: int) -> nn.Module:
            if is_noisy:
                return NoisyLinear(in_dim, out_dim, noisy_std)
            return nn.Linear(in_dim, out_dim)

        layers: list[nn.Module] = []
        last_dim = self.obs_dim
        for hidden in hidden_sizes:
            layers.append(linear_layer(last_dim, hidden))
            layers.append(nn.ReLU(inplace=True))
            last_dim = hidden
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()

        head_hidden = 512
        self.q_head = nn.Sequential(
            linear_layer(last_dim, head_hidden),
            nn.ReLU(inplace=True),
            linear_layer(head_hidden, self.action_dim * self.num_atoms),
        )

        if self.is_dueling:
            self.v_head = nn.Sequential(
                linear_layer(last_dim, head_hidden),
                nn.ReLU(inplace=True),
                linear_layer(head_hidden, self.num_atoms),
            )
        else:
            self.v_head = None

    def forward(self, obs, state=None, info=None):
        if isinstance(obs, tuple):
            obs = obs[0]
        device = next(self.parameters()).device

        expected_batch = None
        if isinstance(info, Batch) and hasattr(info, "expected_batch_size"):
            expected_batch = int(np.asarray(info.expected_batch_size).item())
        elif isinstance(info, dict) and "expected_batch_size" in info:
            expected_batch = int(np.asarray(info["expected_batch_size"]).item())

        if isinstance(obs, np.ndarray) and obs.dtype == object:
            obs_array = np.stack([np.asarray(o, dtype=np.float32) for o in obs], axis=0)
        elif isinstance(obs, (list, tuple)) and len(obs) > 0 and isinstance(
            obs[0], (np.ndarray, list, tuple, torch.Tensor)
        ):
            obs_array = np.stack(
                [np.asarray(o, dtype=np.float32) for o in obs],
                axis=0,
            )
        else:
            obs_array = np.asarray(obs, dtype=np.float32)
        if obs_array.ndim == 1:
            if obs_array.size % self.obs_dim != 0:
                raise RuntimeError(
                    f"Unexpected obs size {obs_array.size}, cannot reshape to (-1, {self.obs_dim})"
                )
            obs_array = obs_array.reshape(-1, self.obs_dim)
        elif obs_array.shape[-1] != self.obs_dim:
            obs_array = obs_array.reshape(obs_array.shape[0], -1)
            if obs_array.shape[-1] != self.obs_dim:
                raise RuntimeError(
                    f"Cannot reshape input to match obs_dim {self.obs_dim}, got {obs_array.shape}"
                )
        actual_batch = obs_array.shape[0]
        if expected_batch is not None and actual_batch != expected_batch:
            if actual_batch == 1:
                obs_array = np.repeat(obs_array, expected_batch, axis=0)
            else:
                raise RuntimeError(
                    f"Batch mismatch: got {actual_batch}, expected {expected_batch}"
                )

        obs_tensor = torch.as_tensor(obs_array, device=device, dtype=torch.float32)
        if obs_tensor.dim() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        obs_tensor = obs_tensor.view(obs_tensor.size(0), -1)

        features = self.backbone(obs_tensor)
        q = self.q_head(features).view(-1, self.action_dim, self.num_atoms)
        if self.is_dueling and self.v_head is not None:
            v = self.v_head(features).view(-1, 1, self.num_atoms)
            logits = q - q.mean(dim=1, keepdim=True) + v
        else:
            logits = q
        probs = logits.softmax(dim=2)
        if not torch.isfinite(probs).all():
            raise RuntimeError("RainbowRamNet produced non-finite probabilities.")
        return probs, state
