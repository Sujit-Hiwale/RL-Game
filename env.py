import math
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class HillClimbEnv(gym.Env):

    def __init__(self):

        super().__init__()

        # actions:
        # 0 = nothing
        # 1 = gas
        # 2 = brake
        self.action_space = spaces.Discrete(3)

        # observation/state
        self.observation_space = spaces.Box(
            low=-10,
            high=10,
            shape=(8,),
            dtype=np.float32
        )

        self.max_steps = 1500

        self.reset()

    # ---------------- TERRAIN ----------------

    def hill(self, x):

        x = x + self.terrain_seed

        return (
            430
            + math.sin(x * 0.008) * 90
            + math.sin(x * 0.02) * 35
            + math.sin(x * 0.05) * 10
        )

    # ---------------- RESET ----------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.distance = 0
        self.speed = 0
        self.rotation = 0
        self.vy = 0
        self.terrain_seed = random.uniform(0, 10000)

        self.y = self.hill(0) - 30

        self.on_ground = True

        self.steps = 0

        obs = self.get_state()

        return obs, {}

    # ---------------- STATE ----------------

    def get_state(self):

        offset = self.distance * 10

        front = self.hill(offset + 120)
        current = self.hill(offset)
        back = self.hill(offset - 120)

        slope_front = (front - current) / 100
        slope_back = (current - back) / 100

        return np.array([
            self.speed / 6.5,
            self.rotation,
            self.vy / 10,
            slope_front,
            slope_back,
            self.y / 600,
            1.0 if self.on_ground else 0.0,
            self.distance / 5000
        ], dtype=np.float32)

    # ---------------- STEP ----------------

    def step(self, action):

        reward = 0

        # ACTIONS

        if action == 1:
            self.speed += 0.045

        elif action == 2:
            self.speed -= 0.08

        # friction
        self.speed *= 0.993

        self.speed = np.clip(self.speed, 0, 6.5)

        # move
        self.distance += self.speed

        offset = self.distance * 10

        # terrain
        front = self.hill(offset + 25)
        back = self.hill(offset - 25)

        ground = self.hill(offset)

        terrain_angle = math.atan2(front - back, 50)

        # gravity
        self.vy += 0.45

        if self.on_ground:
            self.vy += 0.15

        self.y += self.vy

        wheel_y = ground - 30

        # collision
        if self.y > wheel_y:

            if abs(self.vy) > 2.5:
                self.vy *= -0.22
            else:
                self.vy = 0

            self.y = wheel_y
            self.on_ground = True

        else:
            self.on_ground = False

        # slope launch
        slope_force = (back - front) * 0.012

        if self.on_ground:

            if abs(slope_force) > 0.7 and self.speed > 4.2:
                self.vy -= abs(slope_force) * 1.8

        # rotation
        if self.on_ground:
            self.rotation += (
                terrain_angle - self.rotation
            ) * 0.25

        else:
            self.rotation += 0.015

        # ---------------- REWARDS ----------------

        reward += self.speed * 0.15

        # staying alive
        reward += 0.02

        # smooth driving
        reward -= abs(self.rotation) * 0.01

        # flip penalty
        if abs(self.rotation) > 2.0:
            reward -= 100

        # finish reward
        terminated = False

        if self.distance > 4700:
            reward += 500
            terminated = True

        # crash
        if abs(self.rotation) > 1.8:
            reward -= 200
            terminated = True

        self.steps += 1

        truncated = self.steps >= self.max_steps

        obs = self.get_state()

        # punish stalling

        if self.steps > 200 and self.speed < 0.15:

            reward -= 25

            terminated = True

        return obs, reward, terminated, truncated, {}