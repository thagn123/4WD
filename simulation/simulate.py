import cv2, os, sys, argparse, numpy as np, matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stable_baselines3 import PPO
from envs.env_robot_nav import RobotNavLidarEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['opencv','pybullet','none'], default='opencv')
    parser.add_argument('--model', default='models/saved_model.zip')
    parser.add_argument('--episodes', type=int, default=5)
    args = parser.parse_args()

    render_mode = args.mode if args.mode in ['opencv','pybullet'] else None
    env = RobotNavLidarEnv(render_mode=render_mode)

    model = PPO.load(args.model) if os.path.exists(args.model) else None

    episode_rewards=[]
    episode_steps=[]

    try:
        for ep in range(args.episodes):
            obs = env.reset()
            done = False
            total_r = 0
            steps = 0

            while not done:
                action = model.predict(obs, deterministic=True)[0] if model else env.action_space.sample()
                obs,r,done,info = env.step(action)
                total_r += r
                steps +=1
                if render_mode: env.render()
                if args.mode=='opencv' and cv2.getWindowProperty('LIDAR Navigation', cv2.WND_PROP_VISIBLE)<1:
                    done=True

            print(f'Episode {ep+1}: steps={steps}, reward={total_r:.2f}, info={info}')
            episode_rewards.append(total_r)
            episode_steps.append(steps)

    finally:
        env.close()

    # --- Vẽ đồ thị reward ---
    plt.figure()
    plt.plot(range(1,len(episode_rewards)+1), episode_rewards, marker='o')
    plt.title("Episode Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.savefig("models/episode_rewards.png")
    plt.show()

if __name__=='__main__':
    main()
