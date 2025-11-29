import gym
from gym import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time
import os


class FourWDEnv(gym.Env):
    def __init__(self, urdf_path=r"C:\Users\Admin\Documents\Solid\4WD\URDF\chasis\urdf\chasis.urdf", render=False):
        super(FourWDEnv, self).__init__()

        self.urdf_path = urdf_path
        self.render = render
        self.time_step = 1./240.
        self.max_steps = 1000

        # PyBullet init
        if render:
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.time_step)

        # Observation: [x, y, theta, goal_x, goal_y]
        high = np.array([10.0]*5, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high)

        # Action: [v_left, v_right]
        self.action_space = spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32)
        )

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf")

        # Spawn robot
        self.robot_id = p.loadURDF(self.urdf_path, [0, 0, 0.1])

        # Wheel indices (cần chỉnh nếu URDF khác)
        self.left_wheels = [0, 2]
        self.right_wheels = [1, 3]

        # Tọa độ A, B
        self.start = np.array([0, 0])
        self.goal = np.random.uniform(low=[1, 1], high=[2, 2])

        self.step_count = 0
        return self._get_obs()

    def _get_obs(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)
        x, y, theta = pos[0], pos[1], euler[2]
        obs = np.array([x, y, theta, self.goal[0], self.goal[1]], dtype=np.float32)
        return obs

    def step(self, action):
        v_left, v_right = action
        force = 20.0

        for j in self.left_wheels:
            p.setJointMotorControl2(self.robot_id, j, p.VELOCITY_CONTROL,
                                    targetVelocity=v_left, force=force)
        for j in self.right_wheels:
            p.setJointMotorControl2(self.robot_id, j, p.VELOCITY_CONTROL,
                                    targetVelocity=v_right, force=force)

        p.stepSimulation()
        time.sleep(self.time_step if self.render else 0)

        obs = self._get_obs()
        reward, done = self._compute_reward(obs)
        self.step_count += 1

        return obs, reward, done, {}

    def _compute_reward(self, obs):
        x, y, theta, gx, gy = obs
        pos = np.array([x, y])
        goal = np.array([gx, gy])
        distance = np.linalg.norm(pos - goal)

        # reward dựa theo tiến gần mục tiêu
        reward = -distance

        done = False
        if distance < 0.1:
            reward += 100
            done = True
        if self.step_count >= self.max_steps:
            done = True

        return reward, done

    def close(self):
        p.disconnect()
