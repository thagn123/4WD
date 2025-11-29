import sys, os, csv
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from envs.env_robot_nav import RobotNavLidarEnv

# --- Callback lưu reward vào CSV ---
class RewardLoggingCallback(BaseCallback):
    def __init__(self, save_path, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path
        self.episode_rewards = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        ep_rewards = self.locals['infos']
        # infos chưa dùng reward trực tiếp, sẽ log khi kết thúc episode
        pass

    def _on_training_end(self):
        with open(self.save_path,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['episode','reward'])
            for i,r in enumerate(self.episode_rewards):
                writer.writerow([i,r])

def train_model(total_timesteps=200_000):
    env = RobotNavLidarEnv(render_mode=None)
    log_csv='models/reward_log.csv'
    callback = RewardLoggingCallback(save_path=log_csv)

    model = PPO('MlpPolicy', env, verbose=1, learning_rate=3e-4, batch_size=64, n_steps=1024)
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save('models/saved_model')
    env.close()
    print("Training finished. Rewards saved to:", log_csv)

if __name__=='__main__':
    train_model()
