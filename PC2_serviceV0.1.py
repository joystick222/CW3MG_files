##改进了加入frame_id的版本，改掉了帧堆积和跳帧
import asyncio
import traceback

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import msgpack
from ultralytics import YOLO

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("✅ GPU服务启动成功")

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model = YOLO(r"D:\ultralytics-main\CW3MG\best.engine")
print(f"📦 模型加载完成")

# 预热
dummy_img = np.random.randint(0, 255, (576, 1024, 3), dtype=np.uint16)
for _ in range(3):
    model(dummy_img, imgsz=(576, 1024), device=0, half=True, verbose=False)
print("🔥 模型预热完成")


@app.get("/status")
async def get_status():
    return {"status": "running"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🔌 GPU客户端已连接")
    running = True
    try:
        while running:
            try:
                data = await websocket.receive_bytes()
            except Exception as e:
                print(f"⚠️ 接收数据失败: {e}")
                running = False
                continue

            if data == b"STOP":
                print("🛑 收到 STOP 指令，准备停止推理")
                running = False
                try:
                    await websocket.send(b"STOPPED")
                except Exception as e:
                    print(f"⚠️ 发送 STOPPED 失败: {e}")
                continue
            elif data == b"END":
                print("🔚 收到 END 指令，结束视频处理")
                try:
                    await websocket.send_text("Video processing complete.")
                except Exception as e:
                    print(f"⚠️ 发送 END 回复失败: {e}")
                running = False
                continue

            # === 新增：解析 frame_id + JPEG 数据 ===
            if len(data) < 8:
                print("❌ 数据太短，无法解析 frame_id")
                continue

            frame_id = int.from_bytes(data[:8], byteorder='big')
            jpeg_data = data[8:]

            # 解码图像
            img_np = np.frombuffer(jpeg_data, dtype=np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            if img is None:
                print(f"⚠️ 帧 {frame_id} 解码失败")
                continue

            # 推理
            results = model(img, device=0, conf=0.6, iou=0.2, stream=True, imgsz=(576, 1024),
                            half=True, visualize=False, max_det=10, stream_buffer=False, verbose=False  # 减少日志干扰
                            )

            detections = []
            for result in results:
                for box in result.boxes:
                    cls = int(box.cls)
                    conf = float(box.conf)
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detections.append([cls, conf, x1, y1, x2, y2])

            # === 回传 frame_id + detections ===
            response = {
                "frame_id": frame_id,
                "detections": detections
            }
            try:
                await websocket.send_bytes(msgpack.packb(response, use_bin_type=True))
            except Exception as e:
                print(f"🔴 结果发送失败 (frame_id={frame_id}): {e}")
                running = False

    except Exception as e:
        print(f"❌ WebSocket 异常中断: {e}")
        traceback.print_exc()
    finally:
        if hasattr(websocket, 'client_state') and str(websocket.client_state) != "WebSocketState.CLOSED":
            try:
                await websocket.close()
                print("🔌 WebSocket 连接已安全关闭")
            except Exception as e:
                print(f"⚠️ 关闭 WebSocket 时出错: {e}")
        else:
            print("🔵 WebSocket 已关闭，无需再次操作")


if __name__ == "__main__":
    uvicorn.run(app, host='192.168.8.30', port=8100)
