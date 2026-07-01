import copy
import io
import json
import math
import threading
import time
from collections import deque
from enum import Enum

import numpy as np
import rclpy
import requests
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image as PIL_Image
from sensor_msgs.msg import Image

import cv2
from utils_tasks.visualization_utils import VisualizationManager

frame_data = {}
frame_idx = 0
from controllers import Mpc_controller, PID_controller
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from thread_utils import ReadWriteLock

class ControlMode(Enum):
    PID_Mode = 1
    MPC_Mode = 2

policy_init = True
mpc = None
pid = PID_controller(Kp_trans=2.0, Kd_trans=0.0, Kp_yaw=1.5, Kd_yaw=0.0, max_v=0.6, max_w=0.5)
http_idx = -1
first_running_time = 0.0
last_pixel_goal = None
last_s2_step = -1
manager = None
current_control_mode = ControlMode.MPC_Mode
trajs_in_world = None

desired_v, desired_w = 0.0, 0.0
rgb_depth_rw_lock = ReadWriteLock()
odom_rw_lock = ReadWriteLock()
mpc_rw_lock = ReadWriteLock()

vis_manager = VisualizationManager(history_size=5)

def init_navdp_server(url='http://116.172.84.76:8889'):
    print("[INFO] 初始化 NavDP 模型 | 探索模式: PointGoal (底盘锁定, 纯观察)")
    INTRINSIC_MATRIX = [
        [605.3, 0.0, 320.6],
        [0.0, 604.5, 246.0],
        [0.0, 0.0, 1.0]
    ]
    try:
        requests.post(f"{url}/navigator_reset", json={
            "intrinsic": INTRINSIC_MATRIX,
            "stop_threshold": -0.6,  
            "batch_size": 1
        }, timeout=60.0)
        print("[INFO] NavDP 服务端初始化成功！")
    except Exception as e:
        print(f"[ERROR] 初始化 NavDP 失败: {e}")

def navdp_pointgoal_eval(point_goals, image_bytes, depth_bytes, url='http://127.0.0.1:8888/pointgoal_step'):
    global http_idx, first_running_time
    
    files = {
        'image': ('image.jpg', image_bytes, 'image/jpeg'),
        'depth': ('depth.png', depth_bytes, 'image/png'),
    }
    
    data = {
        'goal_data': json.dumps({
            'goal_x': point_goals[:, 0].tolist(),
            'goal_y': point_goals[:, 1].tolist()
        }),
        'depth_time': time.time(),
        'rgb_time': time.time(),
    }
    
    start = time.time()
    try:
        response = requests.post(url, files=files, data=data, timeout=5.0)
        latency_ms = (time.time() - start) * 1000.0
        
        http_idx += 1
        if http_idx == 0:
            first_running_time = time.time()
            
        print(f"⚡ [PointGoal] idx: {http_idx} | 成功获取规划轨迹！总延迟: {latency_ms:.1f} ms")
        
        if response.status_code == 200:
            return json.loads(response.text)
        else:
            print(f"[ERROR] 服务端报错: {response.status_code}")
            return {}
    except requests.exceptions.Timeout:
        print("[WARNING] 🚨 推理超时 (>5.0s)！")
        return {}
    except Exception as e:
        print(f"[ERROR] 通讯异常: {e}")
        return {}

def control_thread():
    global desired_v, desired_w
    while True:
        global current_control_mode
        if current_control_mode == ControlMode.MPC_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            if mpc is not None and manager is not None and odom is not None:
                local_mpc = mpc
                opt_u_controls, opt_x_states = local_mpc.solve(np.array(odom))
                v, w = opt_u_controls[0, 0], opt_u_controls[0, 1]

                desired_v, desired_w = v, w
                # manager.move(v, 0.0, w)
        
        elif current_control_mode == ControlMode.PID_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            homo_odom = manager.homo_odom.copy() if manager.homo_odom is not None else None
            vel = manager.vel.copy() if manager.vel is not None else None
            homo_goal = manager.homo_goal.copy() if manager.homo_goal is not None else None

            if homo_odom is not None and vel is not None and homo_goal is not None:
                v, w, e_p, e_r = pid.solve(homo_odom, homo_goal, vel)
                if v < 0.0:
                    v = 0.0
                desired_v, desired_w = v, w
                # manager.move(v, 0.0, w)

        time.sleep(0.1)

def planning_thread():
    global trajs_in_world
    init_navdp_server()

    INTRINSIC_MATRIX_NP = np.array([
        [605.3, 0.0, 320.6],
        [0.0, 604.5, 246.0],
        [0.0, 0.0, 1.0]
    ])

    target_point = np.array([[3.5, 0.0]])
    CAMERA_PITCH_OFFSET = -8.0 

    while True:
        start_time = time.time()
        DESIRED_TIME = 0.3
        time.sleep(0.05)

        if not manager.new_image_arrived:
            time.sleep(0.01)
            continue
        manager.new_image_arrived = False
        rgb_depth_rw_lock.acquire_read()
        rgb_bytes = copy.deepcopy(manager.rgb_bytes)
        depth_bytes = copy.deepcopy(manager.depth_bytes)
        infer_rgb = copy.deepcopy(manager.rgb_image)
        infer_depth = copy.deepcopy(manager.depth_image)
        rgb_time = manager.rgb_time
        rgb_depth_rw_lock.release_read()
        odom_rw_lock.acquire_read()
        min_diff = 1e10
        
        odom_infer = None
        for odom in manager.odom_queue:
            diff = abs(odom[0] - rgb_time)
            if diff < min_diff:
                min_diff = diff
                odom_infer = copy.deepcopy(odom[1])
                
        odom_rw_lock.release_read()

        if odom_infer is not None and rgb_bytes is not None and depth_bytes is not None:
            global frame_data
            frame_data[http_idx] = {
                'infer_rgb': copy.deepcopy(infer_rgb),
                'infer_depth': copy.deepcopy(infer_depth),
                'infer_odom': copy.deepcopy(odom_infer),
            }
            if len(frame_data) > 100:
                del frame_data[min(frame_data.keys())]
            
            response = navdp_pointgoal_eval(target_point, rgb_bytes.getvalue(), depth_bytes.getvalue())

            global current_control_mode
            traj_len = 0.0
            
            if 'trajectory' in response:
                trajectory = response['trajectory'] 

                if len(trajectory) == 1 and isinstance(trajectory[0][0], list):
                    trajectory = trajectory[0]
                trajs_in_world = []
                odom = odom_infer
                traj_len = np.linalg.norm(trajectory[-1][:2])
                print(f"规划轨迹长度: {traj_len:.2f} 米 (目标: 3.5 米)")
                
                w_T_b = np.array([
                    [np.cos(odom[2]), -np.sin(odom[2]), 0, odom[0]],
                    [np.sin(odom[2]),  np.cos(odom[2]), 0, odom[1]],
                    [0.0, 0.0, 1.0, 0],
                    [0.0, 0.0, 0.0, 1.0],
                ])
                
                for traj in trajectory:
                    w_P = (w_T_b @ (np.array([traj[0], traj[1], 0.0, 1.0])).T)[:2]
                    trajs_in_world.append(w_P)
                trajs_in_world = np.array(trajs_in_world)

                # =========================================================
                # 🚀 剥除维度套娃，获取所有候选轨迹
                # =========================================================
                all_trajs_in_world = []
                
                # 强行把列表转成 numpy array 并探测维度
                all_traj_raw = np.array(response.get('all_trajectory', []))
                if all_traj_raw.ndim == 4:  # 如果是套娃维度 (1, K, H, 2)
                    all_traj_raw = all_traj_raw[0]
                
                all_values_raw = np.array(response.get('all_values', []))
                if all_values_raw.ndim >= 2: # 如果是套娃维度 (1, K)
                    all_values_raw = all_values_raw[0]
                
                # 安全解析每一条轨迹
                for traj_list in all_traj_raw:
                    temp_traj = []
                    for traj in traj_list:
                        w_P = (w_T_b @ (np.array([traj[0], traj[1], 0.0, 1.0])).T)[:2]
                        temp_traj.append(w_P)
                    all_trajs_in_world.append(np.array(temp_traj))
                
                all_values = all_values_raw.tolist()

                try:
                    display_rgb = cv2.cvtColor(infer_rgb, cv2.COLOR_RGB2BGR)
                    infer_depth_3d = np.expand_dims(infer_depth, axis=-1) 
                    
                    vis_img = vis_manager.visualize_trajectory(
                        rgb_image=display_rgb,
                        depth_image=infer_depth_3d,
                        intrinsic=INTRINSIC_MATRIX_NP,
                        trajectory_points=trajs_in_world,
                        robot_pose=odom_infer,
                        camera_roll=CAMERA_PITCH_OFFSET, 
                        all_trajectories_points=all_trajs_in_world,
                        all_trajectories_values=all_values
                    )
                    cv2.imshow("NavDP PointGoal 3.5m - Only Vision (No Movement)", vis_img)
                    cv2.waitKey(1)
                except Exception as e:
                    print(f"[WARNING] 实时可视化出错: {e}")
                
                manager.last_trajs_in_world = trajs_in_world
                mpc_rw_lock.acquire_write()
                global mpc
                if mpc is None:
                    mpc = Mpc_controller(np.array(trajs_in_world))
                else:
                    mpc.update_ref_traj(np.array(trajs_in_world))
                manager.request_cnt += 1
                mpc_rw_lock.release_write()
                current_control_mode = ControlMode.MPC_Mode
            elif 'discrete_action' in response:
                actions = response['discrete_action']
                if actions != [5] and actions != [9]:
                    manager.incremental_change_goal(actions)
                    current_control_mode = ControlMode.PID_Mode
        else:
            time.sleep(0.1)

        time.sleep(max(0, DESIRED_TIME - (time.time() - start_time)))

class Go2Manager(Node):
    def __init__(self):
        super().__init__('go2_manager')

        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        rgb_down_sub = Subscriber(self, Image, "/camera/color/image_raw", qos_profile=qos_profile)
        depth_down_sub = Subscriber(self, Image, "/camera/aligned_depth_to_color/image_raw", qos_profile=qos_profile)

        self.syncronizer = ApproximateTimeSynchronizer([rgb_down_sub, depth_down_sub], 10, 0.1)
        self.syncronizer.registerCallback(self.rgb_depth_down_callback)
        self.odom_sub = self.create_subscription(Odometry, "/odom_bridge", self.odom_callback, qos_profile)

        self.control_pub = self.create_publisher(Twist, '/cmd_vel_bridge', 5)

        self.cv_bridge = CvBridge()
        self.rgb_image = None
        self.rgb_bytes = None
        self.depth_image = None
        self.depth_bytes = None
        self.new_image_arrived = False
        self.rgb_time = 0.0

        self.odom = None
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.request_cnt = 0
        self.odom_cnt = 0
        self.odom_queue = deque(maxlen=50)
        self.odom_timestamp = 0.0

        self.homo_odom = None
        self.homo_goal = None
        self.vel = None

    def rgb_depth_down_callback(self, rgb_msg, depth_msg):
        raw_image = self.cv_bridge.imgmsg_to_cv2(rgb_msg, 'rgb8')[:, :, :]
        self.rgb_image = raw_image
        image = PIL_Image.fromarray(self.rgb_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)

        raw_depth = self.cv_bridge.imgmsg_to_cv2(depth_msg, '16UC1')
        raw_depth[np.isnan(raw_depth)] = 0
        raw_depth[np.isinf(raw_depth)] = 0
        
        self.depth_image = raw_depth / 1000.0
        self.depth_image -= 0.0
        self.depth_image[np.where(self.depth_image < 0)] = 0
        depth = (np.clip(self.depth_image * 10000.0, 0, 65535)).astype(np.uint16)
        depth = PIL_Image.fromarray(depth)
        depth_bytes = io.BytesIO()
        depth.save(depth_bytes, format='PNG')
        depth_bytes.seek(0)

        rgb_depth_rw_lock.acquire_write()
        self.rgb_bytes = image_bytes
        self.rgb_time = rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec / 1.0e9
        self.depth_bytes = depth_bytes
        self.depth_time = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec / 1.0e9
        rgb_depth_rw_lock.release_write()

        self.new_image_arrived = True

    def odom_callback(self, msg):
        self.odom_cnt += 1
        odom_rw_lock.acquire_write()
        zz = msg.pose.pose.orientation.z
        ww = msg.pose.pose.orientation.w
        yaw = math.atan2(2 * zz * ww, 1 - 2 * zz * zz)
        self.odom = [msg.pose.pose.position.x, msg.pose.pose.position.y, yaw]
        self.odom_queue.append((time.time(), copy.deepcopy(self.odom)))
        self.odom_timestamp = time.time()
        self.linear_vel = msg.twist.twist.linear.x
        self.angular_vel = msg.twist.twist.angular.z
        odom_rw_lock.release_write()

        R0 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.homo_odom = np.eye(4)
        self.homo_odom[:2, :2] = R0
        self.homo_odom[:2, 3] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.vel = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]

        if self.odom_cnt == 1:
            self.homo_goal = self.homo_odom.copy()

    def incremental_change_goal(self, actions):
        if self.homo_goal is None:
            raise ValueError("Please initialize homo_goal before change it!")
        homo_goal = self.homo_odom.copy()
        for each_action in actions:
            if each_action == 0: pass
            elif each_action == 1:
                yaw = math.atan2(homo_goal[1, 0], homo_goal[0, 0])
                homo_goal[0, 3] += 0.25 * np.cos(yaw)
                homo_goal[1, 3] += 0.25 * np.sin(yaw)
            elif each_action == 2:
                angle = math.radians(15)
                rotation_matrix = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
            elif each_action == 3:
                angle = -math.radians(15.0)
                rotation_matrix = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
        self.homo_goal = homo_goal

    def move(self, vx, vy, vyaw):
        request = Twist()
        request.linear.x = vx
        request.linear.y = 0.0
        request.angular.z = vyaw
        # self.control_pub.publish(request)

if __name__ == '__main__':
    control_thread_instance = threading.Thread(target=control_thread)
    planning_thread_instance = threading.Thread(target=planning_thread)
    control_thread_instance.daemon = True
    planning_thread_instance.daemon = True
    rclpy.init()

    try:
        manager = Go2Manager()
        control_thread_instance.start()
        planning_thread_instance.start()
        rclpy.spin(manager)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        manager.destroy_node()
        rclpy.shutdown()