import pybullet as p
import pybullet_data
import math
import time


# --- Cấu hình PyBullet ---
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())  # thêm đường dẫn có plane.urdf
p.resetDebugVisualizerCamera(cameraDistance=3, cameraYaw=50, cameraPitch=-30, cameraTargetPosition=[0, 0, 0])

# --- Tạo môi trường ---
plane_id = p.loadURDF("plane.urdf")
target_id = p.loadURDF("sphere2.urdf", [2, 8, 0.1], globalScaling=0.2)   # điểm đích B = (2,2)

# --- Load robot ---
robot_id = p.loadURDF(r"C:\Users\Admin\Documents\Solid\4WD\URDF\chasis\urdf\chasis.urdf", [0, 0, 0.1])
p.setGravity(0, 0, -9.81)

# --- In ra danh sách joint ---
num_joints = p.getNumJoints(robot_id)
print("Số lượng joints:", num_joints)
for j in range(num_joints):
    print(j, p.getJointInfo(robot_id, j)[1])

# --- Xác định ID bánh xe (ví dụ 0,1,2,3) ---
left_wheels  = [0, 2]
right_wheels = [1, 3]

# --- Tham số điều khiển ---
wheel_force = 20.0
base_speed = 10.0
kp_angular = 2.0   # hệ số điều khiển quay
threshold_dist = 0.1  # khoảng cách dừng


# --- Hàm lấy vị trí robot ---
def get_robot_position_yaw(robot_id):
    pos, orn = p.getBasePositionAndOrientation(robot_id)
    euler = p.getEulerFromQuaternion(orn)
    return pos, euler[2]


# --- Vòng lặp mô phỏng ---
for step in range(10000):
    # 1️⃣ Lấy vị trí robot và target
    robot_pos, robot_yaw = get_robot_position_yaw(robot_id)
    target_pos, _ = p.getBasePositionAndOrientation(target_id)

    dx = target_pos[0] - robot_pos[0]
    dy = target_pos[1] - robot_pos[1]
    distance = math.sqrt(dx**2 + dy**2)

    # 2️⃣ Tính góc hướng đến đích
    desired_yaw = math.atan2(dy, dx)
    yaw_error = desired_yaw - robot_yaw

    # Giữ yaw_error trong [-pi, pi]
    yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi

    # 3️⃣ Tính tốc độ bánh trái/phải
    if distance > threshold_dist:
        v_left = base_speed * (1 - kp_angular * yaw_error)
        v_right = base_speed * (1 + kp_angular * yaw_error)
    else:
        v_left, v_right = 0, 0

    # Giới hạn vận tốc bánh
    v_left = max(min(v_left, 15), -15)
    v_right = max(min(v_right, 15), -15)

    # 4️⃣ Gửi lệnh điều khiển
    for j in left_wheels:
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, targetVelocity=v_left, force=wheel_force)
    for j in right_wheels:
        p.setJointMotorControl2(robot_id, j, p.VELOCITY_CONTROL, targetVelocity=v_right, force=wheel_force)

    # 5️⃣ Cập nhật mô phỏng
    p.stepSimulation()
    time.sleep(1./240.)

    # 6️⃣ Kiểm tra dừng
    if distance < threshold_dist:
        print("✅ Robot đã đến đích!")
        break

p.disconnect()
