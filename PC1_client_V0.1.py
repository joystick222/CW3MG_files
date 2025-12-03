import asyncio
import time
import traceback
import websockets
import numpy as np
import json
import msgpack
import cv2
import torch
import os
from collections import deque, Counter
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from starlette.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect

from CW3MG.项目文件.Event_log_file import AssemblySessionLogger

# 全局变量初始化
os.environ['TMP'] = r'D:\Temp'
os.environ['TEMP'] = r'D:\Temp'

websockets_frontend = []
video_sender_task = None
image_show = False

# ========== 状态相关全局变量 ==========
process_start_status = False
process_confirmed_status = False
plug_present_status_confirmed = 0  # (0是初始状态，1是还未拔走，2是已经拔走)
current_plug_present_status = 0
plug_present_status_history = deque(maxlen=15)

black_put_status_confirmed = False
current_put_black_status = False
black_put_status_history = deque(maxlen=6)

book_put_status_confirmed = False
book_put_status_history = deque(maxlen=6)
current_put_book_status = False

warming_flag = False
kg_in_cbbox = False

consecutive_missing_frames = 0
max_missing_tolerance = 15
box_area = [100, 280, 400, 500]

# 稳定性检查相关变量
last_detected_frame = 0  # 上次检测到cbbox在区域内的时刻
start_confirm_frame = 0  # 开始确认的时刻
stability_threshold_start = 20
stability_threshold_end = 30

# ========== 新增：帧ID管理（替换原来的 frame_count 和 frame_buffer） ==========
frame_id_counter = 0
frame_storage = {}  # frame_id -> frame
max_frame_storage = 100  # 防止内存爆炸

# 日志记录
event_logger = AssemblySessionLogger()

# 异步队列
frame_queue = asyncio.Queue(maxsize=10)
result_queue = asyncio.Queue(maxsize=10)

app = FastAPI()
print('✅ CW3MG外包装 检测服务启动')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    print(f"全局异常捕获: {exc}")
    return JSONResponse(status_code=500, content={"message": "内部服务器错误"})


service_status = {"status": "stopped"}


@app.get("/status")
async def get_status():
    return {"status": service_status["status"]}


@app.post("/start")
async def start_service():
    global image_show, video_sender_task, service_status
    if service_status["status"] == "running":
        return {"message": "服务已在运行"}
    service_status["status"] = "running"
    image_show = True
    video_sender_task = asyncio.create_task(run_video_sender())
    return {"message": "服务已启动"}


@app.post("/stop")
async def stop_service():
    global service_status, video_sender_task
    if service_status["status"] == "stopped":
        return {"message": "服务已停止"}
    service_status["status"] = "stopped"
    if video_sender_task and not video_sender_task.done():
        video_sender_task.cancel()
        try:
            await video_sender_task
        except asyncio.CancelledError:
            print("✅ 视频发送任务已取消")

    # 向 PC2 发送 STOP 指令
    try:
        async with websockets.connect("ws://192.168.8.30:8100/ws") as ws:
            await ws.send(b"STOP")
            response = await ws.recv()
            print("PC2 回应:", response)
    except Exception as e:
        print("⚠️ 无法连接到 PC2:", e)
    return {"message": "服务已停止"}


# ========== 工具函数 ==========
def select_bottom_obj(obj_list):
    if len(obj_list) == 1:
        return obj_list
    max_y_center = -1
    selected_obj = None
    for bbox in obj_list:
        x1, y1, x2, y2 = bbox
        y_center = (y1 + y2) // 2
        if y_center > max_y_center:
            max_y_center = y_center
            selected_obj = [bbox]
    return selected_obj


def is_plug_inside_kg(kg_bbox, plug_bbox):
    ## 判断plug是否完全包含在KG内部,前面是大东西，后面是小东西
    kg_x1, kg_y1, kg_x2, kg_y2 = kg_bbox
    plug_x1, plug_y1, plug_x2, plug_y2 = plug_bbox
    return (kg_x1 <= plug_x1 and kg_y1 <= plug_y1 and
            kg_x2 >= plug_x2 and kg_y2 >= plug_y2)


def is_object_inside_cbbox(cbbox_bbox, obj_bbox):
    cbbox_x1, cbbox_y1, cbbox_x2, cbbox_y2 = cbbox_bbox
    obj_x1, obj_y1, obj_x2, obj_y2 = obj_bbox
    return (cbbox_x1 <= obj_x1 and cbbox_y1 <= obj_y1 and
            cbbox_x2 >= obj_x2 and cbbox_y2 >= obj_y2)


def confirm_status(status_history, threshold):
    """
    状态确认函数
    规则：
    1. 默认状态永远是0
    2. 只有当连续出现threshold个1时，状态才变为1
    """
    if not status_history:
        return 0

    # 检查末尾是否有连续threshold个1
    if len(status_history) >= threshold:
        # 获取末尾threshold个元素
        last_elements = list(status_history)[-threshold:]

        # 如果末尾threshold个元素都是1，则返回1
        if all(element == 1 for element in last_elements):
            return 1

    # 否则返回默认状态0
    return 0


def confirm_status2(status_history, threshold):
    """
    状态确认函数
    规则：
    1. 默认状态0
    2. 如果里面有阈值个数的连续1或者2，就赋值为1或者2
    """
    if not status_history:
        return 0

    # 检查是否有足够的历史记录
    if len(status_history) >= threshold:
        # 获取末尾threshold个元素
        last_elements = list(status_history)[-threshold:]

        # 检查是否都是相同的元素
        if len(set(last_elements)) == 1:
            # 如果这个元素是1或2，返回对应值
            if last_elements[0] in [1, 2]:
                return last_elements[0]

    # 否则返回默认状态0
    return 0


def reset_all_states():
    global process_start_status, process_confirmed_status
    global plug_present_status_confirmed, black_put_status_confirmed, book_put_status_confirmed
    global plug_present_status_history, black_put_status_history, book_put_status_history
    global consecutive_missing_frames, start_confirm_frame, current_plug_present_status, kg_in_cbbox

    process_start_status = False
    process_confirmed_status = False
    plug_present_status_confirmed = 0
    black_put_status_confirmed = False
    book_put_status_confirmed = False
    kg_in_cbbox = False

    plug_present_status_history.clear()
    current_plug_present_status = 0
    black_put_status_history.clear()
    book_put_status_history.clear()

    consecutive_missing_frames = 0
    start_confirm_frame = 0

    print('结束  触发复位')


# ========== 数据解析 ==========
def parse_detections(data):
    try:
        unpacked = msgpack.unpackb(data, raw=False)
        frame_id = unpacked.get("frame_id")
        detections = unpacked.get("detections", [])
        return frame_id, [MockResult(detections)]
    except Exception as e:
        print("❌ 解析 msgpack 失败:", e)
        return None, []


class MockResult:
    def __init__(self, detections):
        self.boxes = [MockBox(det) for det in detections]


class MockBox:
    def __init__(self, det):
        self.cls = torch.tensor([det[0]])
        self.conf = torch.tensor(det[1])
        self.xyxy = [torch.tensor(det[2:])]


# ========== 主处理逻辑 ==========
def analyze_results(results, frame, frame_id):
    global process_start_status, process_confirmed_status, kg_in_cbbox
    global plug_present_status_confirmed, black_put_status_confirmed, book_put_status_confirmed
    global plug_present_status_history, black_put_status_history, book_put_status_history
    global consecutive_missing_frames, box_area, max_missing_tolerance, start_confirm_frame, current_plug_present_status, current_put_book_status, current_put_black_status, warming_flag

    current_frame = frame_id  # ← 使用真实 frame_id
    # print(f'处理帧ID: {current_frame}, 存储中剩余帧数: {len(frame_storage)}')

    kg = []
    cbbox = []
    hands = []
    plug_Present = []
    plug_Removed = []
    book = []
    black = []
    #  0: KG   1: cbbox   2: hands   3: plug_Present
    #  4: plug_Removed  5: book  6: black
    # 提取检测框
    for result in results:
        for box in result.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = f"{cls} {conf:.2f}"
            color = (0, 255, 0)  # 默认绿色框
            if cls == 0:  # 开关
                kg.append([x1, y1, x2, y2])
                color = (250, 206, 135)  ##淡蓝色
                label = f"KG {conf:.2f}"
            elif cls == 1:  # 纸箱
                cbbox.append([x1, y1, x2, y2])
                label = f"{'cbbox'} {conf:.2f}"
                color = (0, 255, 255)  # 黄色
            elif cls == 2:  # 手
                hands.append([x1, y1, x2, y2])
                label = f"{'hands'} {conf:.2f}"
                color = (200, 200, 200)  # 灰色
            elif cls == 3:
                plug_Present.append([x1, y1, x2, y2])
                label = f"{'Present'} {conf:.2f}"
                color = (0, 0, 255)  # 红色
            elif cls == 4:
                plug_Removed.append([x1, y1, x2, y2])
                label = f"{'Removed'} {conf:.2f}"
                color = (0, 255, 0)  # 绿色框
            elif cls == 5:
                book.append([x1, y1, x2, y2])
                label = f"{'book'} {conf:.2f}"
                color = (255, 192, 203)  #
            elif cls == 6:
                black.append([x1, y1, x2, y2])
                label = f"{'Black'} {conf:.2f}"
                color = (10, 10, 10)  # 黑色
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    ###判断端子是否插拔,
    # 选择最下方对象
    if len(kg) >= 1:
        kg = select_bottom_obj(kg)
    if len(kg) >= 1 and len(cbbox) >= 1:
        kg_x1, kg_y1, kg_x2, kg_y2 = kg[0]
        kg_center_x = (kg_x1 + kg_x2) // 2
        kg_center_y = (kg_y1 + kg_y2) // 2
        # 检查KG中心点是否在box_area内
        if (box_area[0] <= kg_center_x <= box_area[2] and
                box_area[1] <= kg_center_y <= box_area[3]):
            kg_in_cbbox = True  # 此时开关已经放入纸箱。用于判断流程可以结束

    if len(plug_Present) >= 1:
        plug_Present = select_bottom_obj(plug_Present)
    if len(plug_Removed) >= 1:
        plug_Removed = select_bottom_obj(plug_Removed)
    if plug_present_status_confirmed != 2:
        if len(kg) >= 1 and (len(plug_Present) >= 1 or len(plug_Removed) >= 1):
            if len(plug_Removed) >= 1:
                if is_plug_inside_kg(kg[0], plug_Removed[0]):
                    current_plug_present_status = 2  # 已拔走
                # print('已拔走')
            if len(plug_Present) >= 1:
                # if plug_present_status == 0 and len(plug_Present) >= 1:
                if is_plug_inside_kg(kg[0], plug_Present[0]):
                    ##只有在未确定已经拔走状态，才可以设置为没有拔走（如果已经拔走了就不能变成没有拔走）
                    current_plug_present_status = 1  # 未拔走
                    # print('未拔走')
        plug_present_status_history.append(current_plug_present_status)
        plug_present_status_confirmed = confirm_status2(plug_present_status_history, threshold=10)
        if plug_present_status_confirmed == 2:
            event_logger.log("端子 确认拔走")
            print('端子 确认拔走')
    ###判断黑色隔弧板放置
    if not black_put_status_confirmed:  # 只有在未确认放置时才继续检测
        if len(cbbox) >= 1 and len(black) >= 1:
            if is_object_inside_cbbox(cbbox[0], black[0]):
                current_put_black_status = True
                # print('检测到黑色隔弧板放置')
        else:
            current_put_black_status = False

        # 更新黑色隔弧板状态历史
        black_put_status_history.append(int(current_put_black_status))

        if confirm_status(black_put_status_history, threshold=4) == 1:
            black_put_status_confirmed = True
            print('黑色隔弧板放置状态已确认')
            event_logger.log("隔弧板 确认放置")

    ##判断说明书放置
    if not book_put_status_confirmed:  # 只有在未确认放置时才继续检测
        if len(cbbox) >= 1 and len(book) >= 1:
            if is_object_inside_cbbox(cbbox[0], book[0]):
                current_put_book_status = True
                # print('检测到说明书放置')
        else:
            current_put_book_status = False

        # 更新说明书状态历史
        book_put_status_history.append(int(current_put_book_status))
        if confirm_status(book_put_status_history, threshold=4) == 1:
            book_put_status_confirmed = True
            print('说明书放置状态已确认')
            event_logger.log("说明书 确认放置")

    # 纸箱区域检测 & 流程启停
    ##逻辑判断部分

    detected_in_area = False
    if len(cbbox) >= 1:
        for bbox in cbbox:
            x1, y1, x2, y2 = bbox
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            # 检查中心点是否在box_area内
            if (box_area[0] <= center_x <= box_area[2] and box_area[1] <= center_y <= box_area[3]):
                detected_in_area = True
                last_detected_time = current_frame  # 更新最后检测时间
                # print(f'检测到纸箱在区域内 at {current_frame:.2f}')
                break

        # 基于稳定性判断流程启停状态
    if detected_in_area:
        consecutive_missing_frames = 0  # 重置计数器
        if not process_start_status:
            process_start_status = True
            start_confirm_frame = current_frame
        elif current_frame - start_confirm_frame >= stability_threshold_start and not process_confirmed_status:
            process_confirmed_status = True
            print('纸箱放入，检测流程开始', current_frame)
            # 流程开始时
            warming_flag = False
            event_logger.start_session()
            event_logger.log("纸箱放入； 流程开始")
    else:
        consecutive_missing_frames += 1  # 累加丢失帧数
        if consecutive_missing_frames > max_missing_tolerance and process_confirmed_status and (
                current_frame - start_confirm_frame) > 200 and kg_in_cbbox:
            process_confirmed_status = False
            print('纸箱拿出，检测流程结束', current_frame)

            process_start_status = False
            ##判断有没有错误
            if plug_present_status_confirmed != 2 or black_put_status_confirmed != True or book_put_status_confirmed != True:
                print('经检查 有错误')
                warming_flag = True
                event_logger.log("安装步骤有错误")
            reset_all_states()
            # 流程结束时
            event_logger.log("纸箱拿出；流程结束")
            event_logger.log("重置所有状态")
            event_logger.end_session()

    # 绘制状态文本
    # cv2.rectangle(frame, (box_area[0], box_area[1]), (box_area[2], box_area[3]), (255, 255, 255), 1)
    # cv2.putText(frame, f'process: {process_confirmed_status}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1,
    #             (0, 255, 0) if process_confirmed_status else (0, 0, 255), 2)
    # cv2.putText(frame, f'plug: {plug_present_status_confirmed}', (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1,
    #             (0, 255, 0) if plug_present_status_confirmed == 2 else (0, 0, 255), 2)
    # cv2.putText(frame, f'black: {black_put_status_confirmed}', (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1,
    #             (0, 255, 0) if black_put_status_confirmed else (0, 0, 255), 2)
    # cv2.putText(frame, f'book: {book_put_status_confirmed}', (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 1,
    #             (0, 255, 0) if book_put_status_confirmed else (0, 0, 255), 2)

    # 发送前端显示
    if image_show and websockets_frontend:
        frame_display = cv2.resize(frame, (1000, 720), interpolation=cv2.INTER_AREA)
        _, buffer = cv2.imencode('.jpg', frame_display, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        img_bytes = buffer.tobytes()
        data = {
            "process_confirmed": process_confirmed_status,
            "plug_status": plug_present_status_confirmed,
            "black_put": black_put_status_confirmed,
            "book_put": book_put_status_confirmed,
            "warming_flag": warming_flag
        }
        data_json = json.dumps(data).encode('utf-8')
        full_message = img_bytes + b'::SEP::' + data_json
        for ws in websockets_frontend:
            asyncio.create_task(ws.send_bytes(full_message))


# ========== 协程任务 ==========
async def send_frames(websocket_to_pc2):
    while service_status["status"] == "running":
        try:
            frame_data = await frame_queue.get()
            await websocket_to_pc2.send(frame_data)
            frame_queue.task_done()
        except Exception as e:
            print(f"发送帧失败: {e}")
            break


async def receive_results(websocket_to_pc2):
    while service_status["status"] == "running":
        try:
            result_bytes = await websocket_to_pc2.recv()
            await result_queue.put(result_bytes)
        except Exception as e:
            print(f"接收结果失败: {e}")
            break


async def process_results():
    while service_status["status"] == "running":
        try:
            result_bytes = await asyncio.wait_for(result_queue.get(), timeout=0.1)
            frame_id, mock_results = parse_detections(result_bytes)

            if frame_id is None or not mock_results:
                result_queue.task_done()
                continue

            # 从存储中取出对应帧
            frame = frame_storage.pop(frame_id, None)
            if frame is None:
                print(f"⚠️ 帧 {frame_id} 已过期或不存在，丢弃结果")
                result_queue.task_done()
                continue

            analyze_results(mock_results, frame, frame_id)
            result_queue.task_done()

        except asyncio.TimeoutError:
            continue
        except Exception as e:
            print(f"处理结果失败: {e}")
            traceback.print_exc()


# ========== 视频发送主循环 ==========
async def run_video_sender():
    global frame_id_counter
    video_path = r"D:\HYX_1112文件\2025-11-11\2025-11-11\测试视频1.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 无法打开视频文件")
        return

    uri = "ws://192.168.8.30:8100/ws"
    try:
        async with websockets.connect(uri) as websocket_to_pc2:
            print("✅ 成功连接 PC2，开始发送视频帧")

            send_task = asyncio.create_task(send_frames(websocket_to_pc2))
            receive_task = asyncio.create_task(receive_results(websocket_to_pc2))
            process_task = asyncio.create_task(process_results())

            target_fps = 20
            frame_interval = 1.0 / target_fps
            last_frame_time = asyncio.get_event_loop().time()

            while service_status["status"] == "running":
                current_time = asyncio.get_event_loop().time()
                if current_time - last_frame_time < frame_interval:
                    await asyncio.sleep(frame_interval - (current_time - last_frame_time))

                success, raw_frame = cap.read()
                if not success:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                frame = raw_frame[0:2160, 200:3400]
                frame = cv2.resize(frame, (1024, 576), interpolation=cv2.INTER_AREA)

                # === 新增：生成 frame_id 并打包 ===
                frame_id_counter += 1
                current_frame_id = frame_id_counter

                _, jpeg_buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                jpeg_bytes = jpeg_buffer.tobytes()
                message_with_id = current_frame_id.to_bytes(8, byteorder='big') + jpeg_bytes

                try:
                    await asyncio.wait_for(frame_queue.put(message_with_id), timeout=0.1)
                    # 保存帧用于后续分析
                    frame_storage[current_frame_id] = frame.copy()
                    # 清理旧帧
                    if len(frame_storage) > max_frame_storage:
                        oldest_id = min(frame_storage.keys())
                        del frame_storage[oldest_id]
                except asyncio.TimeoutError:
                    pass

                last_frame_time = asyncio.get_event_loop().time()

            # 清理
            send_task.cancel()
            receive_task.cancel()
            process_task.cancel()
            cap.release()

            await websocket_to_pc2.send(b"END")
            print(await websocket_to_pc2.recv())

    except Exception as e:
        print(f"🔴 WebSocket 连接失败: {e}")
        traceback.print_exc()


# ========== 前端 WebSocket ==========
@app.websocket("/ws/video_feed")
async def video_feed(websocket: WebSocket):
    await websocket.accept()
    websockets_frontend.append(websocket)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                continue
    except WebSocketDisconnect:
        websockets_frontend.remove(websocket)
    except Exception as e:
        print(f"websocket错误:{type(e).__name__}:{e}")
        if websocket in websockets_frontend:
            websockets_frontend.remove(websocket)


# ========== 启动 ==========
if __name__ == "__main__":
    uvicorn.run(app, host="192.168.8.30", port=8101)
