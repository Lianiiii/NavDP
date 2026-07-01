import zmq
import cv2
import numpy as np
import time

# ================= 配置参数 =================
ZMQ_PORT = "5555"               

def main():
    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    socket.bind(f"tcp://*:{ZMQ_PORT}")
    print(f"[INFO] 深度图 X光透视仪已启动 (按 'q' 退出)...")

    try:
        while True:
            # 接收数据
            payload = socket.recv_pyobj()
            depth_raw_bytes = payload['depth']
            rgb_jpg_bytes = payload['rgb']
            
            # RGB 还原 (用作对照)
            nparr = np.frombuffer(rgb_jpg_bytes, np.uint8)
            rgb_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # 1. 还原深度图张量
            depth_array = np.frombuffer(depth_raw_bytes, dtype=np.uint16).reshape((480, 640))
            
            # ==========================================
            # 📊 数据统计分析：揪出导致模型害怕的元凶
            # ==========================================
            total_pixels = 480 * 640
            
            # 统计数值为 0 的像素 (RealSense 的无效点)
            zero_pixels = np.sum(depth_array == 0)
            
            # 统计极近噪点 (0 ~ 200mm 之间的点，模型会以为要撞车了)
            close_pixels = np.sum((depth_array > 0) & (depth_array < 200))
            
            # 计算有效区域的平均距离 (排除掉 0 之后的平均值)
            valid_mean = depth_array[depth_array > 0].mean() if np.any(depth_array > 0) else 0

            # 打印到终端
            print(f"📸 画面分析 (总像素: {total_pixels}):")
            print(f"   ❌ [死穴] 测不出距离的黑洞 (0值) : {zero_pixels} 个")
            print(f"   ⚠️ [危险] 极近距离的噪点 (<20cm) : {close_pixels} 个")
            print(f"   ✅ [正常] 有效像素平均距离       : {valid_mean:.0f} mm")
            print("-" * 50)

            # ==========================================
            # 👁️ 视觉高亮分析：把 0 像素涂成大红色
            # ==========================================
            # 将 0-5000mm 映射到 0-255 的伪彩色空间
            depth_vis = cv2.convertScaleAbs(depth_array, alpha=255.0/5000.0)
            depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            
            # 🚨 核心：把所有 depth == 0 的地方，在彩色图上强制标为红色 (BGR格式: [0, 0, 255])
            depth_colormap[depth_array == 0] = [0, 0, 255]

            # 显示对照窗口
            cv2.imshow("Original RGB", rgb_img)
            cv2.imshow("Depth X-Ray (RED = 0 value)", depth_colormap)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[INFO] 停止透视。")
    finally:
        socket.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()