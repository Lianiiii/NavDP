import zmq
import cv2
import numpy as np

# ================= 配置参数 =================
ZMQ_PORT = "5555"               

def main():
    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    socket.bind(f"tcp://*:{ZMQ_PORT}")
    print(f"[INFO] 纯净版视觉流监听已启动 (按 'q' 退出)...")

    try:
        while True:
            # 接收数据
            payload = socket.recv_pyobj()
            rgb_jpg_bytes = payload['rgb']
            depth_raw_bytes = payload['depth']
            
            # RGB 解码
            nparr = np.frombuffer(rgb_jpg_bytes, np.uint8)
            rgb_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Depth 解码与伪彩色处理
            depth_img = np.frombuffer(depth_raw_bytes, dtype=np.uint16).reshape((480, 640))
            depth_vis = cv2.convertScaleAbs(depth_img, alpha=0.05) 
            depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

            # 计算中心点深度并显示
            center_depth = depth_img[200:280, 300:340].mean()
            cv2.putText(rgb_img, f"Center Dist: {center_depth:.0f} mm", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 实时显示，毫无延迟
            cv2.imshow("Go2 RGB Stream (Pure)", rgb_img)
            cv2.imshow("Go2 Depth Stream (Pure)", depth_colormap)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[INFO] 停止查看。")
    finally:
        socket.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()