"""
train_red_fsm.py

Train a professional RED PPO agent against the BLUE FSM evasive pilot.

Outputs:
- models/ppo_red_fsm_v1_final.zip
- models/red_fsm_vecnormalize.pkl
- models/red_fsm_checkpoints/...
- logs/red_fsm_tensorboard/...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from dogfight_env_fsm import DogfightEnvFSM


class SuccessInfoCallback(BaseCallback):
    """Print useful dogfight metrics during training."""

    def __init__(self, print_freq: int = 20_000):
        super().__init__()
        self.print_freq = print_freq
        self.success_count = 0
        self.episode_count = 0
        self.lock_sum = 0.0
        self.distance_sum = 0.0
        self.info_count = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "success" in info:
                self.success_count += int(bool(info.get("success", False)))
                self.lock_sum += float(info.get("lock_percent", 0.0))
                self.distance_sum += float(info.get("distance", 0.0))
                self.info_count += 1
            if "episode" in info:
                self.episode_count += 1

        if self.n_calls % self.print_freq == 0 and self.info_count > 0:
            success_rate = 100.0 * self.success_count / max(1, self.episode_count)
            avg_lock = self.lock_sum / self.info_count
            avg_dist = self.distance_sum / self.info_count
            print(
                f"[RED-FSM] steps={self.num_timesteps:,} | "
                f"episodes={self.episode_count} | success≈{success_rate:.1f}% | "
                f"avg_lock={avg_lock:.1f}% | avg_dist={avg_dist:.1f}m"
            )
        return True


def make_env(blue_difficulty: float, rank: int, seed: int):
    def _init():
        env = DogfightEnvFSM(blue_difficulty=blue_difficulty)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def build_vec_env(n_envs: int, blue_difficulty: float, seed: int, use_subproc: bool):
    env_fns = [make_env(blue_difficulty, i, seed) for i in range(n_envs)]
    if use_subproc and n_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5_000_000, help="Total training timesteps")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel environments")
    parser.add_argument("--difficulty", type=float, default=1.0, help="BLUE FSM difficulty: 0.6 easy, 1.0 normal, 1.15 hard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--resume", type=str, default="", help="Path to a previous PPO zip to continue training")
    parser.add_argument("--resume-norm", type=str, default="", help="Path to previous VecNormalize pkl")
    parser.add_argument("--dummy", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv")
    args = parser.parse_args()

    models_dir = Path("models")
    checkpoints_dir = models_dir / "red_fsm_checkpoints"
    logs_dir = Path("logs") / "red_fsm_tensorboard"
    best_dir = models_dir / "red_fsm_best"

    models_dir.mkdir(exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    raw_env = build_vec_env(
        n_envs=args.n_envs,
        blue_difficulty=args.difficulty,
        seed=args.seed,
        use_subproc=not args.dummy,
    )

    if args.resume_norm:
        env = VecNormalize.load(args.resume_norm, raw_env)
        env.training = True
        env.norm_reward = True
    else:
        env = VecNormalize(
            raw_env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            gamma=0.995,
        )

    eval_raw_env = DummyVecEnv([make_env(args.difficulty, 10_000, args.seed)])
    eval_env = VecNormalize(
        eval_raw_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.995,
    )
    eval_env.training = False

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
    )

    if args.resume:
        model = PPO.load(args.resume, env=env, device=args.device)
        print(f"Resuming model: {args.resume}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=2.5e-4,
            n_steps=1024,
            batch_size=2048,
            n_epochs=8,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.18,
            ent_coef=0.012,
            vf_coef=0.55,
            max_grad_norm=0.5,
            target_kl=0.035,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=str(logs_dir),
            device=args.device,
            seed=args.seed,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(25_000 // max(args.n_envs, 1), 1),
        save_path=str(checkpoints_dir),
        name_prefix="ppo_red_fsm",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(best_dir),
        eval_freq=max(50_000 // max(args.n_envs, 1), 1),
        n_eval_episodes=8,
        deterministic=True,
        render=False,
    )

    info_cb = SuccessInfoCallback(print_freq=10_000)

    model.learn(
        total_timesteps=args.steps,
        callback=[checkpoint_cb, eval_cb, info_cb],
        tb_log_name="ppo_red_fsm_v1",
        progress_bar=True,
    )

    final_model = models_dir / "ppo_red_fsm_v1_final.zip"
    final_norm = models_dir / "red_fsm_vecnormalize.pkl"

    model.save(str(final_model))
    env.save(str(final_norm))

    env.close()
    eval_env.close()

    print("\nTraining finished.")
    print(f"Saved model: {final_model}")
    print(f"Saved VecNormalize: {final_norm}")
    print(f"Best eval model folder: {best_dir}")


if __name__ == "__main__":
    # Required for SubprocVecEnv on Linux when using spawn/forkserver-like contexts.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
