# test/test_navigation.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stable_baselines3 import PPO
from envs.env_robot_nav import RobotNavLidarEnv


def evaluate_model(episodes=10):
    env = RobotNavLidarEnv()
    model = PPO.load("models\saved_model.zip")

    total_rewards = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, info = env.step(action)
            ep_reward += reward

        total_rewards.append(ep_reward)
        print(f"Episode {ep+1}: Reward = {ep_reward}")

    env.close()
    print("Average Reward:", sum(total_rewards) / len(total_rewards))


if __name__ == "__main__":
    evaluate_model()
