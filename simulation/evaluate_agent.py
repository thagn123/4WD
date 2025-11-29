import matplotlib.pyplot as plt
import numpy as np
from env_robot_lidar import RobotNavLidarEnv
from stable_baselines3 import PPO

env = RobotNavLidarEnv(render_mode="opencv")
model = PPO.load("robot_policy.zip")

traj=[]

for ep in range(5):
    obs=env.reset()
    total=0
    for _ in range(500):
        action,_=model.predict(obs,deterministic=True)
        obs,r,done,info = env.step(action)
        total+=r

        pos = obs[-6:-4]         # x,y robot
        traj.append(pos)

        env.render()
        if done: break

    print(f"Episode {ep+1} Return={total:.2f}")

traj=np.array(traj)
plt.plot(traj[:,0],traj[:,1],'b-',label="Path")
plt.scatter(env.goal[0],env.goal[1],marker='*',c='r',s=100,label="Goal")
plt.title("Robot Navigation Path")
plt.legend()
plt.show()
