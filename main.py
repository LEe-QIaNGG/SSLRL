import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import argparse
import datetime
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
os.environ["CUDA_LAUNCH_BLOCKING"]="0"
os.environ["TORCH_USE_CUDA_DSA"]="1"
# os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"  # HTTP proxy
# os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"  # HTTPS proxy

import pprint
import sys
from ale_py import ALEInterface
ale = ALEInterface()
import gymnasium as gym
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic
# import gymnasium_robotics

import numpy as np
import torch
from tianshou.utils.net.common import Net
from tianshou.env import DummyVectorEnv
# from gymnasium.spaces import Box, Discrete, MultiBinary, MultiDiscrete
# from robotics_test import make_fetch_env
from tianshou.data import Collector, CollectStats
from script.ssrs import CustomVectorReplayBuffer,SSRSOffPolicyWrapper
from tianshou.utils.logger.tensorboard import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter
from tianshou.algorithm import DiscreteSAC
from tianshou.algorithm.modelfree.sac import AutoAlpha
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.trainer import OffPolicyTrainerParams
from script.estimator import Reward_Estimator
from tianshou.utils.space_info import ActionSpaceInfo
from tianshou.utils.logger.wandb import WandbLogger
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.algorithm import C51, RainbowDQN
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.algorithm.modelfree.c51 import C51Policy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import (
    Collector,
    CollectStats,
    PrioritizedVectorReplayBuffer,
    VectorReplayBuffer,
)
from tianshou.env.atari.atari_wrapper import make_atari_env
from tianshou.highlevel.logger import LoggerFactoryDefault
from tianshou.trainer import OffPolicyTrainerParams
from script.ssrs import (
    CustomVectorReplayBuffer,
    CustomPrioritizedVectorReplayBuffer,
    SSRSOffPolicyWrapper,
)
from network import RainbowRamNet
import yaml

def load_config(config_path: str):
    config_path='config/'+config_path
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main(config_path: str = 'config.yaml') -> None:
    args = argparse.Namespace(**load_config(config_path))
    if args.task=="FetchReach-v3":
        from robotics_test import make_fetch_env
        env, train_envs, test_envs = make_fetch_env(args.task, args.num_train_envs, args.test_num)
        args.state_shape = {
        "observation": env.observation_space["observation"].shape,
        "achieved_goal": env.observation_space["achieved_goal"].shape,
        "desired_goal": env.observation_space["desired_goal"].shape,
    }
        action_info = ActionSpaceInfo.from_space(env.action_space)
        args.action_shape = action_info.action_shape
        args.max_action = action_info.max_action       
    else:
        env = gym.make(args.task)
        train_envs = DummyVectorEnv([lambda: gym.make(args.task) for _ in range(args.num_train_envs)])
        test_envs = DummyVectorEnv([lambda: gym.make(args.task) for _ in range(args.num_test_envs)])

        args.state_shape = env.observation_space.shape or env.observation_space.n
        args.action_shape = env.action_space.shape or env.action_space.n
    # should be N_FRAMES x H x W
    print("Observations shape:", args.state_shape)
    print("Actions shape:", args.action_shape)
    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # define model (RAM-friendly Rainbow net)
    net = RainbowRamNet(
        state_shape=args.state_shape,
        action_shape=args.action_shape,
        num_atoms=args.num_atoms,
        noisy_std=args.noisy_std,
        is_dueling=not args.no_dueling,
        is_noisy=not args.no_noisy,
    ).to(args.device)

    # define policy and algorithm
    policy = C51Policy(
        model=net,
        action_space=env.action_space,
        num_atoms=args.num_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
        eps_training=args.eps_train,
        eps_inference=args.eps_test,
    )
    optim = AdamOptimizerFactory(lr=args.lr)
    algorithm: C51 = RainbowDQN(
        policy=policy,
        optim=optim,
        gamma=args.gamma,
        n_step_return_horizon=args.n_step,
        target_update_freq=args.target_update_freq,
    ).to(args.device)
    if args.reward_scale > 0:
        reward_estimator = Reward_Estimator(args)
        algorithm = SSRSOffPolicyWrapper(
            wrapped_algorithm=algorithm,
            model=reward_estimator,
            reward_scale=args.reward_scale,
            is_L2=args.is_L2,
        ).to(args.device)

    if args.resume_path:
        policy.load_state_dict(torch.load(args.resume_path, map_location=args.device))
        print("Loaded agent from: ", args.resume_path)

    if args.no_priority:
        buffer = CustomVectorReplayBuffer(
            args.buffer_size,
            buffer_num=len(train_envs),
            ignore_obs_next=True,
            save_only_last_obs=True,
            stack_num=args.frames_stack,
        )
    else:
        buffer = CustomPrioritizedVectorReplayBuffer(
            args.buffer_size,
            buffer_num=len(train_envs),
            ignore_obs_next=True,
            save_only_last_obs=True,
            alpha=args.alpha,
            beta=args.beta,
            weight_norm=not args.no_weight_norm,
        )
    # collector
    train_collector = Collector[CollectStats](algorithm, train_envs, buffer, exploration_noise=True)
    test_collector = Collector[CollectStats](algorithm, test_envs, exploration_noise=True)

    # log
    
    now = datetime.datetime.now().strftime("%y%m%d-%H%M%S")
    if args.reward_scale > 0:
        args.algo_name = "rainbow_ssrs"
        log_name = os.path.join(args.task, args.test_type,str(args.seed),args.data_augmentation+' L2 '+str(args.is_L2)+now)
    else:
        args.algo_name = "rainbow"
        log_name = os.path.join(args.task, args.algo_name,str(args.seed),now)
    log_path = os.path.join(args.logdir, log_name)
    if args.logger == "tensorboard":
        logger = TensorboardLogger(SummaryWriter(log_path),train_interval=args.train_interval,test_interval=args.test_interval,update_interval=args.update_interval,save_interval=args.save_interval)
    elif args.logger == "wandb":
        run_name = f"{args.task}-{args.seed}-{now}"
        logger = WandbLogger(project=args.wandb_project, name=run_name, 
                             train_interval=args.train_interval, test_interval=args.test_interval, 
                             update_interval=args.update_interval, save_interval=args.save_interval,\
                                config=args)
        logger.load(SummaryWriter(log_path))

    def save_best_fn(policy: Algorithm) -> None:
        os.makedirs(log_path, exist_ok=True)
        torch.save(policy.state_dict(), os.path.join(log_path, "policy.pth"))

    def stop_fn(mean_rewards: float) -> bool:
        if env.spec.reward_threshold:
            return mean_rewards >= env.spec.reward_threshold
        return False

    def train_fn(epoch: int, env_step: int) -> None:
        # nature DQN setting, linear decay in the first 1M steps
        if env_step <= 1e6:
            eps = args.eps_train - env_step / 1e6 * (args.eps_train - args.eps_train_final)
        else:
            eps = args.eps_train_final
        policy.set_eps_training(eps)
        if env_step % 1000 == 0:
            logger.write("train/env_step", env_step, {"train/eps": eps})
        if not args.no_priority:
            if env_step <= args.beta_anneal_step:
                beta = args.beta - env_step / args.beta_anneal_step * (args.beta - args.beta_final)
            else:
                beta = args.beta_final
            buffer.set_beta(beta)
            if env_step % 1000 == 0:
                logger.write("train/env_step", env_step, {"train/beta": beta})

        
    # def test_fn(epoch: int, env_step: int | None) -> None:
    #     policy.set_eps(args.eps_test)


    # watch agent's performance
    def watch() -> None:
        print("Setup test envs ...")
        # policy.set_eps(args.eps_test)
        test_envs.seed(args.seed)
        if args.save_buffer_name:
            print(f"Generate buffer with size {args.buffer_size}")
            buffer = CustomVectorReplayBuffer(
                args.buffer_size,
                buffer_num=len(test_envs),
                ignore_obs_next=True,
                save_only_last_obs=True,
                stack_num=args.frames_stack,
            )
            collector = Collector[CollectStats](policy, test_envs, buffer, exploration_noise=True)
            result = collector.collect(n_step=args.buffer_size)
            print(f"Save buffer into {args.save_buffer_name}")
            # Unfortunately, pickle will cause oom with 1M buffer size
            buffer.save_hdf5(args.save_buffer_name)
        else:
            print("Testing agent ...")
            test_collector.reset()
            result = test_collector.collect(n_episode=args.num_test_envs, render=args.render)
        result.pprint_asdict()

    if args.watch:
        watch()
        sys.exit(0)
    # test train_collector and start filling replay buffer
    train_collector.reset()
    train_collector.collect(n_step=args.batch_size * args.num_train_envs)

    # trainer
    result = algorithm.run_training(
        OffPolicyTrainerParams(
            train_collector=train_collector,
            test_collector=test_collector,
            max_epochs=args.epoch,
            epoch_num_steps=args.step_per_epoch,
            collection_step_num_env_steps=args.step_per_collect,
            test_step_num_episodes=args.num_test_envs,
            batch_size=args.batch_size,
            train_fn=train_fn,
            stop_fn=stop_fn,
            save_best_fn=save_best_fn,
            logger=logger,
            verbose=True,
            update_step_num_gradient_steps_per_sample=args.update_per_step,
            test_in_train=True,
            resume_from_log=args.resume_id is not None,
            # save_checkpoint_fn=save_checkpoint_fn,
        )
    )

    pprint.pprint(result)
    watch()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config", type=str, default='config/config.yaml')
    main(args.parse_args().config)