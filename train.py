from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

from env import HillClimbEnv


# ---------------- SINGLE ENV CHECK ----------------

check_env(HillClimbEnv())


# ---------------- VECTORIZED ENVS ----------------

NUM_ENVS = 8

env = DummyVecEnv([
    lambda: HillClimbEnv()
    for _ in range(NUM_ENVS)
])


# ---------------- CHECKPOINTS ----------------

checkpoint_callback = CheckpointCallback(
    save_freq=50_000,
    save_path="./checkpoints/",
    name_prefix="ppo_hill"
)


# ---------------- PPO MODEL ----------------

model = PPO(
    "MlpPolicy",
    env,

    verbose=1,

    learning_rate=1e-4,

    n_steps=1024,

    batch_size=256,

    gamma=0.995,

    gae_lambda=0.98,

    clip_range=0.2,

    ent_coef=0.01,

    tensorboard_log="./ppo_logs/"
)


# ---------------- TRAIN ----------------

try:

    model.learn(
        total_timesteps=1_000_000,
        callback=checkpoint_callback
    )

except KeyboardInterrupt:

    print("\nTraining interrupted.")

    print("Saving emergency checkpoint...")

    model.save("interrupted_model")

finally:

    print("Saving final model...")

    model.save("hill_climb_ppo")