import zmq
import cv2
import numpy as np
import time
import requests
import json
import io

# 导入宇树 Go2 SDK
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.sport.sport_client import SportClient

# ================= 配置参数 =================
ZMQ_PORT = "5555"
GO2_NETWORK_INTERFACE = "eth0"  # 桥接网卡
NAVDP_SERVER_URL = "http://127.0.0.1:8888"

# NavDP 环境重置参数 (请根据你相机的真实内参修改)
CAMERA_INTRINSIC = [
    [605.3, 0.0, 320.6],
    [0.0, 604.5, 246.0],
    [0.0, 0.0, 1.0]
]
STOP_THRESHOLD = [0.2]
BATCH_SIZE = 1

# 探索目标：假设我们以 PointGoal 为例，先让狗往前走 2 米，右偏 0 米
# 如果你要用 ImageGoal 或 PixelGoal，请修改下方对应的 API 路由
EXPLORE_GOAL_X = 2.0 
EXPLORE_GOAL_Y = 0.0 
# ============================================

def init_navdp_server():
    """向 Flask 服务端发送 Reset 请求，初始化模型"""
    print(f"[INFO] 正在连接 NavDP 服务端 {NAVDP_SERVER_URL} ...")
    payload = {
        "intrinsic": CAMERA_INTRINSIC,
        "stop_threshold": STOP_THRESHOLD,
        "batch_size": BATCH_SIZE
    }
    try:
        response = requests.post(f"{NAVDP_SERVER_URL}/navigator_reset", json=payload)
        response.raise_for_status()
        print("[INFO] NavDP 服务端初始化成功！")
    except Exception as e:
        print(f"[ERROR] 无法连接到 NavDP 服务端: {e}")
        print("请确认你的 Flask 服务已经启动并在 8888 端口监听。")
        exit(1)

def compute_velocity(trajectory):
    """
    轨迹跟踪控制器：将 NavDP 输出的局部轨迹转化为 Go2 的底盘控制指令
    (这里使用一个简单的 P 控制器，提取轨迹的第一个路点作为当前目标)
    """
    if not trajectory or len(trajectory[0]) == 0:
        return 0.0, 0.0, 0.0
        
    # 取出 batch[0] 的第一个路点 (假设输出格式为相对于机器狗局部坐标系的 x, y)
    next_waypoint = trajectory[0][0] 
    target_x = next_waypoint[0] # 前后方向
    target_y = next_waypoint[1] # 左右方向
    
    # PD 控制参数 (需要你在实机上微调)
    Kp_v = 0.5    # 线速度增益
    Kp_w = 1.0    # 角速度增益
    
    # 计算速度指令
    vx = Kp_v * target_x
    vy = 0.0 # 通常只控制前后和转向，不走横向平移，除非需要侧刷
    
    # 简单计算目标朝向角
    target_yaw = np.arctan2(target_y, target_x)
    omega = Kp_w * target_yaw
    
    # ⚠️ 必须做安全限幅，防止狗子在实验室暴走
    vx = np.clip(vx, -0.3, 0.3)
    omega = np.clip(omega, -0.4, 0.4)
    
    return float(vx), float(vy), float(omega)

def main():
    # 1. 唤醒 Flask 服务端
    init_navdp_server()

    # 2. 初始化 ZMQ 接收端 (接狗子的 D435)
    print("[INFO] 初始化 ZMQ 视觉接收端...")
    context = zmq.Context()
    receiver = context.socket(zmq.PULL)
    receiver.bind(f"tcp://0.0.0.0:{ZMQ_PORT}")

    # 3. 初始化 Go2 底盘控制
    print("[INFO] 初始化 Unitree Go2 控制通讯...")
    ChannelFactoryInitialize(0, GO2_NETWORK_INTERFACE)
    go2_client = SportClient()
    go2_client.SetTimeout(10.0)
    go2_client.Init()

    print("[INFO] === 闭环导航系统就绪，开始执行自主探索 ===")

    try:
        while True:
            # --- A. 接收视觉流 ---
            data = receiver.recv_pyobj()
            latency_zmq = time.time() - data['timestamp']
            
            # --- B. 格式转换 (配合 Flask 后端的 PIL Image.open) ---
            # 你的服务端使用的是 Image.open(request.files['image'].stream)
            # 所以我们必须把数据伪装成真实的文件流
            
            # RGB 已经在 Go2 端被压成了 JPG bytes，直接包装即可
            rgb_bytes = data['rgb'] 
            
            # Depth 在 Go2 端是原生的 16位 np array bytes，我们需要将其编码为 PNG 图片格式
            depth_array = np.frombuffer(data['depth'], dtype=np.uint16).reshape((480, 640))
            _, depth_png = cv2.imencode('.png', depth_array)
            depth_bytes = depth_png.tobytes()

            # --- C. 构造 HTTP POST 请求 ---
            files = {
                'image': ('rgb.jpg', io.BytesIO(rgb_bytes), 'image/jpeg'),
                'depth': ('depth.png', io.BytesIO(depth_bytes), 'image/png')
            }
            goal_data_payload = json.dumps({
                "goal_x": [EXPLORE_GOAL_X], 
                "goal_y": [EXPLORE_GOAL_Y]
            })
            form_data = {'goal_data': goal_data_payload}

            t_req_start = time.time()
            
            # 请求点目标导航接口
            response = requests.post(f"{NAVDP_SERVER_URL}/pointgoal_step", files=files, data=form_data)
            
            latency_navdp = time.time() - t_req_start

            if response.status_code == 200:
                result = response.json()
                execute_trajectory = result.get('trajectory', [])
                
                # --- D. 轨迹跟踪与运动执行 ---
                vx, vy, omega = compute_velocity(execute_trajectory)
                
                go2_client.Move(vx, vy, omega)
                
                print(f"延迟 [ZMQ:{latency_zmq*1000:.0f}ms | 推理:{latency_navdp*1000:.0f}ms] "
                      f"-> 动作: vx={vx:.2f}, w={omega:.2f}")
            else:
                print(f"[WARNING] 服务端返回异常: {response.status_code}")

    except KeyboardInterrupt:
        print("\n[INFO] 接收到中止信号，正在让机器人停下...")
    finally:
        # 紧急刹车！
        go2_client.Move(0.0, 0.0, 0.0)
        receiver.close()
        context.term()
        print("[INFO] 退出系统")

if __name__ == "__main__":
    main()