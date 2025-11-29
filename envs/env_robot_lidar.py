import gym
import numpy as np
import pybullet as p
import pybullet_data
import math, random, cv2, time
from gym import spaces


class RobotNavLidarEnv(gym.Env):
    def __init__(self, render_mode="opencv", num_obstacles=15, num_lidar=32, arena_size=6.0):
        super().__init__()

        self.render_mode     = render_mode        # 'pybullet' / 'opencv'
        self.num_obstacles   = num_obstacles
        self.num_lidar       = num_lidar          # 16–128 tuỳ độ khó
        self.arena_size      = arena_size
        self.max_steps       = 500
        self.step_count      = 0
        self.time_step       = 1/240

        # PyBullet Init
        p.connect(p.GUI if render_mode=="pybullet" else p.DIRECT)
        p.setGravity(0,0,-9.8)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.plane  = p.loadURDF("plane.urdf")
        self.robot  = p.loadURDF("r2d2.urdf", [0,0,0.1])  # thay URDF thật vào đây

        # Action → điều khiển bánh
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

        # Observation = [lidar(n), robot_x, robot_y, yaw, goal_x, goal_y, distance]
        obs_dim = num_lidar + 6
        self.observation_space = spaces.Box(low=-10, high=10, shape=(obs_dim,), dtype=np.float32)

        self._create_obstacles()
        self._init_cv_render()
        self.reset()

    # ⭐ Tạo chướng ngại vật ngẫu nhiên
    def _create_obstacles(self):
        self.obstacles = []
        for _ in range(self.num_obstacles):
            x = random.uniform(-self.arena_size,self.arena_size)
            y = random.uniform(-self.arena_size,self.arena_size)
            obs = p.loadURDF("cube_small.urdf",[x,y,0.05])
            self.obstacles.append(obs)

    # ⭐ Hàm đo LIDAR 360° bằng Raycast
    def _lidar_scan(self, max_range=4.0):
        pos,orn = p.getBasePositionAndOrientation(self.robot)
        yaw = p.getEulerFromQuaternion(orn)[2]
        scans = []

        for i in range(self.num_lidar):
            angle = yaw + (2*math.pi * i / self.num_lidar)
            x_end = pos[0] + max_range*math.cos(angle)
            y_end = pos[1] + max_range*math.sin(angle)

            hit = p.rayTest(pos,[x_end,y_end,pos[2]])

            if hit[0][0] != -1:    # Gặp vật
                dist = max_range * hit[0][2]
            else:
                dist = max_range

            scans.append(dist/max_range)   # chuẩn hoá 0–1

        return np.array(scans,dtype=np.float32)

    # ⭐ Reset Episode
    def reset(self):
        self.step_count=0
        p.resetBasePositionAndOrientation(self.robot,[0,0,0.1],[0,0,0,1])
        self._create_obstacles()

        self.goal=np.random.uniform(-self.arena_size,self.arena_size,size=2)
        self.prev_dist=np.linalg.norm(self.goal-[0,0])

        return self._get_obs()

    # ⭐ Lấy trạng thái RL
    def _get_obs(self):
        lidar = self._lidar_scan()
        pos,orn = p.getBasePositionAndOrientation(self.robot)
        yaw = p.getEulerFromQuaternion(orn)[2]

        dx = self.goal[0]-pos[0]
        dy = self.goal[1]-pos[1]
        dist=math.hypot(dx,dy)

        return np.concatenate([lidar,[pos[0],pos[1],yaw,self.goal[0],self.goal[1],dist]]).astype(np.float32)

    # ⭐ Step RL
    def step(self,action):
        self.step_count+=1
        a=np.clip(action,-1,1)

        vL,vR = a*8
        p.setJointMotorControlArray(self.robot,[2,3],p.VELOCITY_CONTROL,targetVelocities=[vL,vR])

        p.stepSimulation()
        if self.render_mode=="pybullet": time.sleep(self.time_step)

        obs=self._get_obs()
        dist=obs[-1]
        reward = (self.prev_dist-dist)*8
        self.prev_dist=dist

        # Va chạm
        for o in self.obstacles:
            if p.getContactPoints(self.robot,o):
                reward-=10
                return obs,reward,True,{"collision":True}

        if dist<0.3:
            reward+=80
            return obs,reward,True,{"success":True}

        if self.step_count>=self.max_steps:
            return obs,reward,True,{}

        return obs,reward,False,{}

    # --- OpenCV visualization ---
    def _init_cv_render(self):
        self.size=600
        self.view= np.ones((600,600,3),dtype=np.uint8)*255
        self.scale=self.size/(2*self.arena_size)

    def render(self,mode="human"):
        if self.render_mode!="opencv": return

        img=np.ones_like(self.view)*255

        # Obstacles
        for o in self.obstacles:
            pos,_=p.getBasePositionAndOrientation(o)
            X=int((pos[0]+self.arena_size)*self.scale)
            Y=int((self.arena_size-pos[1])*self.scale)
            cv2.circle(img,(X,Y),6,(0,0,255),-1)

        pos,_=p.getBasePositionAndOrientation(self.robot)
        X=int((pos[0]+self.arena_size)*self.scale)
        Y=int((self.arena_size-pos[1])*self.scale)
        cv2.circle(img,(X,Y),8,(255,0,0),-1)

        Gx=int((self.goal[0]+self.arena_size)*self.scale)
        Gy=int((self.arena_size-self.goal[1])*self.scale)
        cv2.circle(img,(Gx,Gy),7,(0,255,0),-1)

        cv2.imshow("LIDAR Navigation",img)
        cv2.waitKey(1)

    def close(self):
        cv2.destroyAllWindows()
        p.disconnect()
