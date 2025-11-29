import pybullet as p
import pybullet_data
import cv2
import numpy as np
import time
import math

# ===== KẾT NỐI MÔ PHỎNG =====
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

plane = p.loadURDF("plane.urdf")
start_pos = [0, 0, 0.1]
start_ori = p.getQuaternionFromEuler([0, 0, 0])

robot = p.loadURDF(
    r"C:\Users\Admin\Documents\Solid\4WD\URDF\chasis\urdf\chasis.urdf",
    start_pos,
    start_ori,
    useFixedBase=False
)

# ===== LOAD QUẢ CẦU MỤC TIÊU =====
target_pos = [1.5, 0.0, 0.05]
sphere_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.08, rgbaColor=[1, 0, 0, 1])
target_id = p.createMultiBody(baseVisualShapeIndex=sphere_visual, basePosition=target_pos)

# ===== LẤY JOINT =====
def get_joint_by_name(body_id, name):
    for j in range(p.getNumJoints(body_id)):
        info = p.getJointInfo(body_id, j)
        if info[1].decode('utf-8') == name:
            return j
    raise ValueError(f"Không tìm thấy joint: {name}")

LEFT_WHEELS = ["banh_trai_1_joint", "banh_trai_2_joint"]
RIGHT_WHEELS = ["banh_phai_1_joint", "banh_phai_2_joint"]

left_joints = [get_joint_by_name(robot, n) for n in LEFT_WHEELS]
right_joints = [get_joint_by_name(robot, n) for n in RIGHT_WHEELS]

# ===== HÀM ĐIỀU KHIỂN BÁNH =====
def set_wheel_velocity(v_left, v_right, force=15.0):
    for j in left_joints:
        p.setJointMotorControl2(robot, j, p.VELOCITY_CONTROL, targetVelocity=v_left, force=force)
    for j in right_joints:
        p.setJointMotorControl2(robot, j, p.VELOCITY_CONTROL, targetVelocity=v_right, force=force)

# ===== VÒNG LẶP CHÍNH =====
width, height = 320, 240

while True:
    # --- Camera ảo gắn trên robot ---
    pos, orn = p.getBasePositionAndOrientation(robot)
    yaw = p.getEulerFromQuaternion(orn)[2]

    # Tính vị trí camera (phía trước robot)
    eye = [pos[0] + 0.0 * math.cos(yaw), pos[1] + 0.0 * math.sin(yaw), pos[2] + 0.3]
    target = [pos[0] + math.cos(yaw), pos[1] + math.sin(yaw), pos[2] + 0.3]
    up = [0, 0, 1]

    view_matrix = p.computeViewMatrix(eye, target, up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=width/height, nearVal=0.1, farVal=5.0)

    _, _, rgbImg, _, _ = p.getCameraImage(width, height, view_matrix, proj_matrix)

    # --- Xử lý ảnh bằng OpenCV ---
    frame = np.reshape(rgbImg, (height, width, 4))[:, :, :3]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # Mặt nạ màu đỏ
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    # Tìm contour vật thể đỏ
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    v_left, v_right = 0.0, 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        (x, y, w, h) = cv2.boundingRect(c)
        cx = x + w // 2
        area = w * h

        # --- Điều khiển quay theo vị trí ---
        err_x = (cx - width / 2) / (width / 2)  # -1 → trái, +1 → phải
        v_ang = -2.0 * err_x                   # quay về giữa
        v_fwd = 0.6 * (1 - min(area / 8000, 1))  # tiến tới khi xa

        # Tính tốc độ bánh
        v_left = v_fwd - v_ang
        v_right = v_fwd + v_ang

    set_wheel_velocity(v_left * 10, v_right * 10)

    # --- Mô phỏng ---
    p.stepSimulation()
    time.sleep(1.0 / 60.0)

    # --- Hiển thị ảnh ---
    cv2.imshow("Camera View", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()
p.disconnect()
