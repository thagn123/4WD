from stable_baselines3 import PPO
from env_4wd_basic import FourWDEnv

print("🚀 Bắt đầu khởi tạo môi trường 4WD...")
env = FourWDEnv(render=False)

print("✅ Môi trường đã sẵn sàng, khởi tạo mô hình PPO...")
model = PPO("MlpPolicy", env, verbose=1)

print("🏋️‍♂️ Bắt đầu quá trình huấn luyện (100.000 bước)...")
model.learn(total_timesteps=100000)

print("💾 Huấn luyện xong — đang lưu mô hình...")
model.save("ppo_4wd_basic")

print("✅ Hoàn tất — mô hình đã lưu thành công.")
env.close()
