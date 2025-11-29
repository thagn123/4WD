# utils/reward_functions.py
import numpy as np


def reward_distance(prev_dist, current_dist):
    return (prev_dist - current_dist) * 0.5


def reward_angle(angle_error):
    return -abs(angle_error) * 0.1


def reward_collision(collision_flag):
    return -10 if collision_flag else 0


def total_reward(prev_dist, current_dist, angle_error, collision_flag):
    r1 = reward_distance(prev_dist, current_dist)
    r2 = reward_angle(angle_error)
    r3 = reward_collision(collision_flag)
    return r1 + r2 + r3
