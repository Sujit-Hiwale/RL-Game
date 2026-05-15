from stable_baselines3 import PPO
from env import HillClimbEnv

env = HillClimbEnv()

model = PPO.load("hill_climb_ppo")

obs, _ = env.reset()

while True:

    action, _ = model.predict(obs)

    obs, reward, done, truncated, info = env.step(action)

    print(
        f"dist={env.distance:.1f} "
        f"speed={env.speed:.2f} "
        f"action={action}"
    )

    if done or truncated:

        print("RESET")

        obs, _ = env.reset()