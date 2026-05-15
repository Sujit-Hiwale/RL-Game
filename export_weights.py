import json
import torch

from stable_baselines3 import PPO

model = PPO.load("hill_climb_ppo")

policy = model.policy


weights = {}

for name, param in policy.state_dict().items():

    weights[name] = param.detach().cpu().numpy().tolist()


with open("model_weights.json", "w") as f:

    json.dump(weights, f)

print("Exported model_weights.json")