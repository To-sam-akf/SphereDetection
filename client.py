# atlas_client.py (最终版，不接收图片，但请求高清分辨率)

import cv2
import asyncio
import websockets
import time
import json
import numpy as np # <-- 我们需要 numpy 来显示倒计时，所以重新导入它

# ========== 配置 ==========
# ... (配置部分不变) ...
SERVER_IP = "192.168.137.1" 
SERVER_PORT = 8765
VIDEO_DEVICE = 0
SEND_INTERVAL = 20

# ==================== 后台响应处理函数 (不变) ====================
async def handle_server_responses(websocket):
    try:
        async for response_str in websocket:
            response_data = json.loads(response_str)
            print("\n================== Atlas 端接收到结果 ==================")
            if response_data['status'] == 'success':
                stats, total_count, server_time = response_data['stats'], response_data['total_count'], float(response_data['processing_time'])
                print(f"合格球体总数: {total_count}"); [print(f"  - {diam_mm: >2}mm 直径: {count} 个") for diam_mm, count in sorted(stats.items(), key=lambda item: int(item[0]))] # 增加了按直径排序
                print(f"--- 服务器推理耗时: {server_time:.2f} 秒")
                print("--- (效果图已在服务器端保存)")
            else: 
                print(f"处理失败: {response_data.get('message', '未知错误')}")
            print("=========================================================="); print(f"\n预览已恢复，等待下一个 {SEND_INTERVAL} 秒周期...")
    except websockets.exceptions.ConnectionClosed: 
        print("与服务器的连接已关闭 (响应处理任务结束)。")

# ==================== 修改后的主函数 ====================
async def capture_and_process():
    uri = f"ws://{SERVER_IP}:{SERVER_PORT}"
    
    print(f"正在尝试打开摄像头设备: {VIDEO_DEVICE}...")
    # 优先使用 V4L2 后端，如果失败则回退到默认
    cap = cv2.VideoCapture(VIDEO_DEVICE, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("警告: V4L2 后端打开失败，尝试默认后端...")
        cap = cv2.VideoCapture(VIDEO_DEVICE)
    
    if not cap.isOpened():
        print(f"错误: 无法打开摄像头 {VIDEO_DEVICE}。请检查设备是否连接正确，或者是否有其他程序正在使用它。")
        return

    # ==================== 核心修改点：设置并验证高清分辨率 ====================
    # 1. 定义想要的分辨率 (1080p)
    REQUEST_WIDTH = 1920
    REQUEST_HEIGHT = 1080
    print(f"正在尝试将摄像头分辨率设置为: {REQUEST_WIDTH}x{REQUEST_HEIGHT} (1080p)...")

    # 2. 应用设置
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_HEIGHT)

    # 3. 验证实际生效的分辨率
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"摄像头实际分辨率为: {actual_width}x{actual_height}")
    if actual_width != REQUEST_WIDTH or actual_height != REQUEST_HEIGHT:
        print("警告: 摄像头可能不支持所请求的1080p分辨率，或已被系统自动调整。将使用当前分辨率继续。")
        # 即使分辨率设置失败，程序也会继续运行，只是使用的不是1080p
    # =======================================================================
    
    try:
        async with websockets.connect(uri, max_size=2**24) as websocket:
            print(f"成功连接到推理服务器: {uri}")
            receiver_task = asyncio.create_task(handle_server_responses(websocket))
            last_send_time = time.time()

            # 主循环
            while True:
                ret, frame = cap.read()
                if not ret: 
                    print("错误: 无法从摄像头读取帧，请检查连接。")
                    await asyncio.sleep(1) # 等待一下，避免CPU空转
                    continue
                
                current_time = time.time()
                elapsed = current_time - last_send_time
                if elapsed >= SEND_INTERVAL:
                    print(f"\n[{time.strftime('%Y%m%d_%H%M%S')}] 倒计时结束，发送当前帧进行分析 (分辨率: {frame.shape[1]}x{frame.shape[0]})...")
                    # 使用较高的JPEG质量来保证清晰度
                    success, encoded_image = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if success:
                        await websocket.send(encoded_image.tobytes())
                        last_send_time = current_time
                        print("图像已发送，后台正在等待结果。本地预览和倒计时继续...")
                    else: 
                        print("错误: 帧编码为 JPEG 失败。")

                countdown = max(0, SEND_INTERVAL - (time.time() - last_send_time))
                countdown_text = f"Sending in: {int(np.ceil(countdown))}s"
                
                # 为了在高清图像上显示清晰的文字，可以适当调整字体大小和位置
                preview_frame = frame.copy() # 复制一帧用于显示，避免在原始帧上画图
                font_scale = min(preview_frame.shape[0], preview_frame.shape[1]) / 500 # 动态调整字体大小
                font_thickness = max(1, int(font_scale * 2))
                
                (tw, th), _ = cv2.getTextSize(countdown_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
                cv2.putText(preview_frame, countdown_text, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness + 2)
                cv2.putText(preview_frame, countdown_text, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
                
                # 高清预览窗口可能会很大，可以考虑缩小预览
                display_h, display_w = preview_frame.shape[:2]
                max_display_w = 1280 # 设置预览窗口的最大宽度
                if display_w > max_display_w:
                    scale = max_display_w / display_w
                    display_h = int(display_h * scale)
                    display_w = max_display_w
                    preview_frame_resized = cv2.resize(preview_frame, (display_w, display_h))
                else:
                    preview_frame_resized = preview_frame

                cv2.imshow("Atlas Camera Feed (Press 'q' to quit)", preview_frame_resized)
                
                if cv2.waitKey(1) & 0xFF == ord('q'): 
                    print("用户请求退出。")
                    break
                await asyncio.sleep(0.01)

    except (websockets.exceptions.ConnectionClosed, ConnectionRefusedError) as e: 
        print(f"无法连接到服务器: {e}.")
    except KeyboardInterrupt: 
        print("\n客户端正在关闭。")
    finally:
        if 'receiver_task' in locals() and not receiver_task.done(): 
            receiver_task.cancel()
        cap.release()
        cv2.destroyAllWindows()
        print("摄像头已释放，窗口已关闭。")

if __name__ == "__main__":
    try: 
        asyncio.run(capture_and_process())
    except Exception as e: 
        print(f"发生未处理的错误: {e}")