from multiprocessing.pool import TERMINATE
from court_calib import CourtCalibrator

import supervision as sv
print("Supervision 版本：", sv.__version__)
print("Supervision 路徑：", sv.__file__)
import cv2
import time
import json
import socket
import threading
import numpy as np
from pynput import keyboard
from ndi.ndi_connect import startConnect, refreshFrame
from ScoreDetectionModule import ScoreDetectionModule, SOCK_IMG_SIZE


TERMINATE_BACKEND = False
CHANGE_MODE = False
MODE = 2

# connect to NDI and initialize model
startConnect()

if MODE == 0:
    ret, frame, timecode, rate = refreshFrame()

elif MODE == 1:
     cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

     # Request higher camera input resolution and FPS
     cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
     cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
     cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
     cam.set(cv2.CAP_PROP_FPS, 30)

     rate = 30
     time.sleep(1.0)


     for i in range(10):
        ret, frame = cam.read()


        if ret and frame is not None and frame.mean() > 5:
            print("[CAM] Warm-up success")

            # CHECK ACTUAL GOPRO LIVE RESOLUTION
            print("========== GOPRO LIVE RESOLUTION ==========")
            print("Requested width :", 1920)
            print("Requested height:", 1080)
            print("CAP_PROP width  :", int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)))
            print("CAP_PROP height :", int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            print("CAP_PROP fps    :", cam.get(cv2.CAP_PROP_FPS))
            print("Actual frame    :", frame.shape[1], "x", frame.shape[0])
            print("===========================================")

            break

        print("[CAM] Warming up...", i)
        time.sleep(0.1)
        
     else:
         print("[CAM ERROR] Camera opened but frame is black or missing.")
        

else:
   # cam = cv2.VideoCapture(r"E:\T1\T1228\Eating\2023-02-28_18_39_35.071.mp4")#can change
    cam = cv2.VideoCapture(r"C:\Users\evely\lepord_basketball\MS_2022_高鼎揚\demo\poster_new.mp4")
    rate = int(cam.get(cv2.CAP_PROP_FPS))
      # CHECK SAVED VIDEO RESOLUTION
    ret_check, frame_check = cam.read()
    if ret_check and frame_check is not None:
        print("Saved video resolution:", frame_check.shape[1], "x", frame_check.shape[0])
        print("Saved video FPS:", rate)
    else:
        print("[ERROR] Could not read saved video frame")

    # Reset video to beginning
    cam.set(cv2.CAP_PROP_POS_FRAMES, 0)

print("fps:", rate)


# ---------------------------------------------------------------
# CALIBRATION
# Use only SRC directly.
# These points must match the frame size/view that ScoreDetectionModule uses.
# Order: BL, BR, TR, TL
# ---------------------------------------------------------------

SRC = [
    [1552.0, 821.0],
    [1005.0, 768.0],
    [500.0, 810.0],
    [1159.0, 897.0],
]

calib = CourtCalibrator(SRC)
print("[CALIB] CourtCalibrator initialized with SRC directly.")


scoreDetectionMod = ScoreDetectionModule(rate-5, calib=calib)


data_ready = False
result = {}


# ===============================================================
# UPGRADED: REAL-TIME MULTI-PLAYER TRACKING & POSITION SMOOTHING
# ===============================================================
import supervision as sv
from collections import deque

# 初始化即時追蹤器 ByteTrack
byte_tracker = sv.ByteTrack(
    track_activation_threshold=0.35,  # 稍微提高，過濾雜訊
    lost_track_buffer=60,             # 增加緩衝幀數，避免遮擋太久換 ID
    minimum_matching_threshold=0.8,
    frame_rate=rate
)

locked_track_id = None
# 為每個 track_id 保存最近 5 幀的球場座標，用來平滑軌跡與防止跳投瞬移
player_pos_history = {}
MAX_COURT_STEP = 0.06  # 單幀最大合理移動距離（防止跳投雙腳離地時座標往後飛）


def reset_person_lock():
    global locked_track_id, player_pos_history
    locked_track_id = None
    player_pos_history.clear()
    byte_tracker.reset()
    print("[TRACKER] Reset! Next main player will be locked.")


def smooth_court_position(track_id, raw_x, raw_y):
    """過濾跳投瞬移並進行滑動窗口平滑化 (對應 PDF Step 14)"""
    new_pos = np.array([raw_x, raw_y], dtype=np.float32)

    if track_id not in player_pos_history:
        player_pos_history[track_id] = deque(maxlen=5)
        player_pos_history[track_id].append(new_pos)
        return float(new_pos[0]), float(new_pos[1])

    history = player_pos_history[track_id]
    last_pos = history[-1]
    dist = np.linalg.norm(new_pos - last_pos)

    # 若單幀位移過大（例如跳投離地），限制移動步伐
    if dist > MAX_COURT_STEP:
        direction = (new_pos - last_pos) / max(dist, 1e-6)
        new_pos = last_pos + direction * (MAX_COURT_STEP * 0.25)

    history.append(new_pos)
    smooth_pos = np.mean(history, axis=0)
    return float(smooth_pos[0]), float(smooth_pos[1])

# === 升級：投籃出手點綁定、歷史時光機與小地圖特效變數 ===
active_shot_info = None      # 紀錄當前出手瞬間的 {"shooter_id", "shot_pos", "shot_zone"}
last_completed_shot = None   # 紀錄剛結束的投籃結果（供小地圖顯示特效用）
shot_display_timer = 0       # 控制 SCORE! 文字在小地圖上停留的幀數
was_detecting_shot = False   # 追蹤上一幀是否正在偵測投籃

# 保存過去 45 幀 (約 1.5 秒) 的場上狀態，用來回推「真正出手瞬間」的人與位置
HISTORY_MAX_LEN = int(max(rate * 1.5, 45))
court_history_buffer = deque(maxlen=HISTORY_MAX_LEN)


def find_true_shooter_and_release_pos(history_buf, calib, fallback_id, fallback_pos):
    """
    從歷史緩衝區往回找：
    1. 在球飛到籃框前的 12 ~ 40 幀內，誰離籃球最近（球在人框的上半部附近）？
    2. 鎖定該名球員在「出手瞬間」的 2D 球場座標，徹底解決定位延遲與抓錯人的問題！
    """
    if len(history_buf) == 0:
        pos = fallback_pos or [0.5, 0.5]
        return fallback_id, pos, get_court_zone(pos[0], pos[1], calib)

    # 取得過去的歷史幀（排除最近 8 幀，因為最近 8 幀球已經在籃框旁了）
    hist_list = list(history_buf)
    search_end = max(len(hist_list) - 8, 1)
    search_start = max(len(hist_list) - 40, 0)
    search_window = hist_list[search_start:search_end]

    if len(search_window) == 0:
        search_window = hist_list

    best_candidate = None
    min_ball_player_dist = float("inf")

    # 在出手時間窗內，尋找「籃球」與「球員上半身/頭頂」最接近的那一瞬間
    for snap in search_window:
        balls = snap["balls"]
        players = snap["players"]
        if not balls or not players:
            continue

        for (bx, by), b_rad in balls:
            for p in players:
                px1, py1, px2, py2 = p["bbox"]
                pw = max(px2 - px1, 1.0)
                ph = max(py2 - py1, 1.0)

                # 球員出手點通常在頭頂附近：(中心點 X, 框頂部 Y)
                hand_x = (px1 + px2) / 2.0
                hand_y = py1 + 0.15 * ph

                # 計算球與球員出手點的像素距離（以球員身高正規化，避免遠近影響）
                dist_norm = np.hypot(bx - hand_x, by - hand_y) / ph

                # 條件：球必須在球員頭頂上方或上半身合理範圍內 (距離 < 1.2 倍身高)
                if dist_norm < 1.2 and dist_norm < min_ball_player_dist:
                    min_ball_player_dist = dist_norm
                    best_candidate = {
                        "shooter_id": p["track_id"],
                        "shot_pos": p["pos"],  # 這就是出手瞬間他踩在地板上的真實座標！
                    }

    # Case A: 成功在歷史幀中找到持球出手的球員與當下座標！
    if best_candidate is not None:
        sid = best_candidate["shooter_id"]
        spos = best_candidate["shot_pos"]
        return sid, spos, get_court_zone(spos[0], spos[1], calib)

    # Case B: 如果出手瞬間球剛好沒被 YOLO 偵測到（模糊），
    # 我們退一步抓取「約 20 幀前（約 0.7 秒前，球剛出手時）」場上主球員的位置，解決跑位延遲！
    release_snap = hist_list[max(len(hist_list) - 22, 0)]
    for p in release_snap["players"]:
        if p["track_id"] == fallback_id:
            spos = p["pos"]
            return fallback_id, spos, get_court_zone(spos[0], spos[1], calib)

    if len(release_snap["players"]) > 0:
        p0 = release_snap["players"][0]
        return p0["track_id"], p0["pos"], get_court_zone(p0["pos"][0], p0["pos"][1], calib)

    pos = fallback_pos or [0.5, 0.5]
    return fallback_id, pos, get_court_zone(pos[0], pos[1], calib)

def get_court_zone(x01, y01, calib):
    """
    配合新版 court_calib1027.py：
    (0,0) = 半場底線左角, (1,1) = 半場中線右角 (底線在 y01 = 0.0)
    """
    c = calib.cfg
    W, L = c["court_w"], c["court_l"]
    
    # 將 0~1 正規化座標轉回真實公尺 (x_m, y_m)
    x_m = x01 * W
    y_m = y01 * L

    # 1. 禁區判斷 (Paint)
    px0 = (W - c["paint_w"]) / 2.0
    px1 = px0 + c["paint_w"]
    if px0 <= x_m <= px1 and 0.0 <= y_m <= c["paint_l"]:
        return "level_1"  # 禁區

    # 2. 三分線判斷 (以籃框公尺座標為圓心)
    hoop_x_m = W / 2.0
    hoop_y_m = c["basket_from_baseline"]
    dist_m = np.hypot(x_m - hoop_x_m, y_m - hoop_y_m)

    if dist_m >= c["three_r"] or x_m <= c["three_corner"] or x_m >= (W - c["three_corner"]):
        return "level_3"  # 三分線外

    # 3. 其餘為中距離
    return "level_2"

def apply_person_lock_to_result(result_dict, calibrator):
    global locked_track_id

    if result_dict is None or "person_boxes" not in result_dict:
        return result_dict

    raw_boxes = result_dict["person_boxes"]
    
    # ===============================================================
    # 【新增】過濾場外閒雜人等：只保留腳底在「球場範圍內」的人
    # ===============================================================
    filtered_boxes = []
    for b in raw_boxes:
        x1, y1, x2, y2 = b[:4]
        h = float(y2 - y1)
        foot_x = (x1 + x2) / 2.0
        foot_y = float(y2) - 0.05 * h

        if calibrator is not None:
            cx, cy = calibrator.map_pixel_to_topdown(foot_x, foot_y, clamp=False)
            
            # 【雙重過濾機制】
            # 1. 空間座標過濾：因為鏡頭變形，左側邊線實際上偏移到了 cx ≒ 0.12 左右
            # 2. 像素座標過濾：隔壁球場的人都在畫面左半邊 (foot_x < 500) 且偏上方 (foot_y < 500)
            
            in_logical_court = (0.10 <= cx <= 1.05) and (-0.05 <= cy <= 1.05)
            in_other_court = (foot_x < 500) and (foot_y < 500)  # 針對隔壁場特調的遮罩

            if in_logical_court and not in_other_court:
                filtered_boxes.append(b)
        else:
            filtered_boxes.append(b)

    # 如果過濾完場上一個人都沒有，直接回傳空陣列
    if len(filtered_boxes) == 0:
        result_dict["players"] = []
        return result_dict

    # ===============================================================
    # 1. 轉成 Supervision 格式並更新 ByteTrack (改用 filtered_boxes)
    # ===============================================================
    xyxy = np.array([b[:4] for b in filtered_boxes], dtype=np.float32)
    confidence = np.array([b[4] if len(b) > 4 else 0.9 for b in filtered_boxes], dtype=np.float32)
    class_id = np.zeros(len(filtered_boxes), dtype=int)

    detections = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
    tracked = byte_tracker.update_with_detections(detections)

    if len(tracked) == 0:
        result_dict["players"] = []
        return result_dict

    # 2. 自動鎖定主球員（若尚未鎖定，選面積最大的人）
    if locked_track_id is None or locked_track_id not in tracked.tracker_id:
        areas = (tracked.xyxy[:, 2] - tracked.xyxy[:, 0]) * (tracked.xyxy[:, 3] - tracked.xyxy[:, 1])
        best_idx = int(np.argmax(areas))
        locked_track_id = int(tracked.tracker_id[best_idx])
        print(f"[TRACKER] Locked main player ID: {locked_track_id}")

    # 3. 整理場上所有球員的追蹤資料與平滑座標
    players_list = []
    for i in range(len(tracked)):
        t_id = int(tracked.tracker_id[i])
        x1, y1, x2, y2 = tracked.xyxy[i]
        h = float(y2 - y1)

        foot_x = (x1 + x2) / 2.0
        foot_y = float(y2) - 0.05 * h

        if calibrator is not None:
            # 這裡重新轉一次供畫面顯示用，可以安全使用 clamp=True
            rx, ry = calibrator.map_pixel_to_topdown(foot_x, foot_y, clamp=True)
            sx, sy = smooth_court_position(t_id, rx, ry)
        else:
            sx, sy = 0.5, 0.5

        player_info = {
            "track_id": t_id,
            "pos": [round(sx, 4), round(sy, 4)],
            "bbox": [int(x1), int(y1), int(x2), int(y2)]
        }
        players_list.append(player_info)

        if t_id == locked_track_id:
            result_dict["locked_person_bbox"] = [float(x1), float(y1), float(x2), float(y2)]
            result_dict["locked_person_pixel"] = [float(foot_x), float(foot_y)]
            result_dict["player_pos"] = [round(sx, 4), round(sy, 4)]

    result_dict["players"] = players_list
    return result_dict


'''--------------- create a socket thread ---------------'''
IP = "127.0.0.1"
PORT = 8888 #8080
address = (IP, PORT)

#modified 40~45
import struct

def send_with_length(sock, data_str):
   #@ encoded = data_str.encode('utf-8')
   #@ length = struct.pack('>I', len(encoded))  # 4-byte big-endian
   #@ sock.sendall(length + encoded)
    data_bytes = data_str.encode('utf-8')  # Convert JSON string to bytes
    length = len(data_bytes)

    # Send length first (4 bytes, little endian)
    sock.sendall(length.to_bytes(4, byteorder='little'))

    # Then send the actual data
    sock.sendall(data_bytes)


def data_transfer():
    global data_ready, result
    while True:
        if data_ready:
            data = json.dumps(result)
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect(address)
                send_with_length(sock, data)
                sock.close()
            except Exception as e:
                print(f"[Warning] Socket send failed: {e}")

        if TERMINATE_BACKEND:
            break

        data_ready = False
        time.sleep(0.01)

    print("Stopped sending data.")


# multi-thread for socket
t_sock = threading.Thread(target=data_transfer)
t_sock.start()
'''--------------- create a socket thread ---------------'''


'''--------------- create a keyboard detector thread ---------------'''

def on_release(key):
    global TERMINATE_BACKEND, CHANGE_MODE, MODE
    try:
        if key.char == "c":
            MODE += 1
            if MODE > 2:
                MODE = 0
            print('Change mode to: {0}'.format(MODE))
            CHANGE_MODE = True

        # ADDED: reset person lock manually
        if key.char == "r":
            reset_person_lock()

    except:
        pass

    if key == keyboard.Key.esc:
        TERMINATE_BACKEND = True
        return False


def keyboard_detector():
    with keyboard.Listener(on_release=on_release) as listener:
        listener.join()
        print("Stopped detecting keyboard.")


# multi-thread for keyboard
t_keyb = threading.Thread(target=keyboard_detector)
t_keyb.start()
'''--------------- create a keyboard detector thread ---------------'''


img_counter = 0
fps, st, frames_to_count, cnt = (0, 0, 20, 0)
start = time.time()

while True:
    if MODE == 0:
        ret, frame, timecode, _ = refreshFrame()

        # ADDED: prevent NDI frame crash
        if not ret or frame is None:
            print("[NDI ERROR] Failed to read NDI frame.")
            time.sleep(0.1)
            continue

    else:
        ret, frame = cam.read()

        if MODE == 2 and not ret:
            # cam = cv2.VideoCapture("poster.mp4")
            cam = cv2.VideoCapture(
                r"C:\Users\evely\lepord_basketball\MS_2022_高鼎揚\demo\poster_new.mp4")
            ret, frame = cam.read()

            if rate != int(cam.get(cv2.CAP_PROP_FPS)):
                rate = int(cam.get(cv2.CAP_PROP_FPS))
                scoreDetectionMod = ScoreDetectionModule(rate-5, calib=calib)

        # ADDED: GoPro / camera recovery
        if MODE == 1:
            if not ret or frame is None or frame.mean() < 5:
                print("[CAM WARNING] Bad/black frame. Reopening camera...")

                cam.release()
                time.sleep(0.5)

                cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

                cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                cam.set(cv2.CAP_PROP_FPS, 30)

                rate = 30
                time.sleep(1.0)

                continue

        # ADDED: general frame safety check
        if not ret or frame is None:
            print("[FRAME ERROR] Failed to read frame.")
            time.sleep(0.1)
            continue

    # shot analysis
    delay, result = scoreDetectionMod.predict(frame)

    # apply person lock after prediction
    result = apply_person_lock_to_result(result, calib)

# ===============================================================
# 【升級】紀錄每幀歷史快照 + 智慧回溯「真正出手球員 & 出手瞬間位置」
# ===============================================================
    # 0. 將當下這一幀的「所有球員位置」與「籃球位置」存入歷史時光機
    court_history_buffer.append({
        "frame_cnt": result.get("frame_cnt", 0),
        "players": [
            {"track_id": p["track_id"], "pos": list(p["pos"]), "bbox": list(p["bbox"])}
            for p in result.get("players", [])
        ],
        "balls": list(result.get("ball_list", []))
    })

    is_detecting = result.get("is_detecting_shot", False)

    # 1. 當球剛飛進籃框區域 (Rising Edge)，立刻啟動時光機回溯 0.5~1.2 秒前的出手瞬間！
    if is_detecting and not was_detecting_shot:
        shooter_id, shooter_pos, zone = find_true_shooter_and_release_pos(
            court_history_buffer,
            calib,
            fallback_id=locked_track_id,
            fallback_pos=result.get("player_pos")
        )

        active_shot_info = {
            "shooter_id": shooter_id,
            "shot_pos": shooter_pos,
            "shot_zone": zone
        }
        print(f"[SHOT TRIGGER] 回溯鎖定出手！球員 ID:{shooter_id} | 出手瞬間位置:{shooter_pos} | 區域:{zone}")

    was_detecting_shot = is_detecting

    # ===============================================================
    # 2. 當投籃結果出爐時 (shot_type != "idle")，把出手快照綁進 result 並觸發特效！
    # ===============================================================
    if result["shot_type"] != "idle":
        if active_shot_info is not None:
            result["shooter_id"] = active_shot_info["shooter_id"]
            result["shot_pos"] = active_shot_info["shot_pos"]
            result["shot_zone"] = active_shot_info["shot_zone"]
        else:
            # 備案：若沒抓到觸發瞬間，直接從歷史時光機回溯出手球員與位置
            sid, spos, szone = find_true_shooter_and_release_pos(
                court_history_buffer,
                calib,
                fallback_id=locked_track_id,
                fallback_pos=result.get("player_pos")
            )
            result["shooter_id"] = sid
            result["shot_pos"] = spos
            result["shot_zone"] = szone

        # 儲存結果供 2D 小地圖顯示特效 (顯示 45 幀，約 1.5 秒)
        last_completed_shot = {
            "result": result["shot_result"],   # 'score' 或 'miss'
            "type": result["shot_type"],
            "pos": result["shot_pos"],
            "zone": result["shot_zone"],
            "id": result["shooter_id"]
        }
        shot_display_timer = 45
        active_shot_info = None  # 重置等待下一球
    else:
        # 平時非投籃結算幀，給予預設空值以固定 JSON 格式
        result["shooter_id"] = None
        result["shot_pos"] = None
        result["shot_zone"] = "idle"

# === 升級版：符合新版坐標系（底線在下方）的 2D 小地圖 ===
    vis_frame = frame.copy()
    minimap = np.zeros((340, 340, 3), dtype=np.uint8)
    
    margin = 30
    map_size = 280
    cv2.rectangle(minimap, (margin, margin), (margin + map_size, margin + map_size), (100, 100, 100), 2)

    # 1. 標示四個角點方位 (對應新版: TL, TR 在上方靠近中線，BL, BR 在下方靠近底線)
    cv2.putText(minimap, "TL (FT-Left)", (margin, margin - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(minimap, "TR (FT-Right)", (margin + map_size - 95, margin - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(minimap, "BL (Base-Left)", (margin, margin + map_size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(minimap, "BR (Base-Right)", (margin + map_size - 110, margin + map_size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # 2. 畫出禁區外框在小地圖上的位置 (底線在下方 y01 = 0，往上延伸到罰球線)
    c = calib.cfg
    px0_01 = ((c["court_w"] - c["paint_w"]) / 2.0) / c["court_w"]
    px1_01 = px0_01 + (c["paint_w"] / c["court_w"])
    py_top_01 = c["paint_l"] / c["court_l"]  # 罰球線高度比例

    p_tl_x = int(px0_01 * map_size) + margin
    p_tl_y = int((1.0 - py_top_01) * map_size) + margin  # 罰球線在上方
    p_br_x = int(px1_01 * map_size) + margin
    p_br_y = margin + map_size                          # 底線在最下方
    cv2.rectangle(minimap, (p_tl_x, p_tl_y), (p_br_x, p_br_y), (60, 200, 60), 1)

    # 3. 畫出 HOOP 位置 (位於小地圖下方底線中央)
    hoop_x01 = 0.5
    hoop_y01 = c["basket_from_baseline"] / c["court_l"]  # 距離底線約 1.575m
    hoop_mx = int(hoop_x01 * map_size) + margin
    hoop_my = int((1.0 - hoop_y01) * map_size) + margin  # 讓 y 靠近下方

    cv2.circle(minimap, (hoop_mx, hoop_my), 8, (0, 100, 255), -1)
    cv2.putText(minimap, "HOOP", (hoop_mx - 22, hoop_my + 22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

    # 4. 畫出所有追蹤到的球員 (y 越接近 0 在下方，越接近 1 在上方)
    for p in result.get("players", []):
        bx1, by1, bx2, by2 = p["bbox"]
        t_id = p["track_id"]
        px, py = p["pos"]  # py: 0=底線(下), 1=中線(上)

        color = (0, 255, 0) if t_id == locked_track_id else (255, 150, 0)
        cv2.rectangle(vis_frame, (bx1, by1), (bx2, by2), color, 2)
        cv2.putText(vis_frame, f"ID:{t_id} ({px:.2f},{py:.2f})", (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        map_x = int(px * map_size) + margin
        map_y = int((1.0 - py) * map_size) + margin  # 正確對應：py越大(越靠近中線)畫在越上方
        cv2.circle(minimap, (map_x, map_y), 8, color, -1)
        cv2.putText(minimap, f"ID:{t_id}", (map_x + 10, map_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 5. 畫出當前正在投籃的出手點 (若有)
    if active_shot_info is not None:
        spx, spy = active_shot_info["shot_pos"]
        smx = int(spx * map_size) + margin
        smy = int((1.0 - spy) * map_size) + margin
        cv2.circle(minimap, (smx, smy), 6, (0, 255, 255), -1)
        cv2.line(minimap, (smx, smy), (hoop_mx, hoop_my), (0, 200, 200), 1)
        cv2.putText(minimap, "SHOOTING...", (margin + 5, margin + map_size - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 6. 投籃結果出爐後的特效
    if shot_display_timer > 0 and last_completed_shot is not None:
        shot_display_timer -= 1
        spx, spy = last_completed_shot["pos"]
        smx = int(spx * map_size) + margin
        smy = int((1.0 - spy) * map_size) + margin

        if last_completed_shot["result"] == "score":
            res_color = (0, 255, 0)
            res_text = f"SCORE! ({last_completed_shot['zone']})"
        else:
            res_color = (0, 0, 255)
            res_text = f"MISS ({last_completed_shot['zone']})"

        cv2.circle(minimap, (smx, smy), 7, (0, 165, 255), -1)
        cv2.circle(minimap, (smx, smy), 9, res_color, 2)
        cv2.line(minimap, (smx, smy), (hoop_mx, hoop_my), res_color, 2)
        cv2.putText(minimap, res_text, (hoop_mx - 65, hoop_my - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, res_color, 2)

    cv2.imshow("Tracking Verification", cv2.resize(vis_frame, (960, 540)))
    cv2.imshow("2D Court Minimap", minimap)
    cv2.waitKey(1)
    

    if result['shot_type'] != "idle":
         print(delay, result)

    # send result to unity
    print(f"[SEND DEBUG] Frame: {result['frame_cnt']} | Shot Type: {result['shot_type']} | Result: {result['shot_result']}")

    small_frame = cv2.resize(frame, SOCK_IMG_SIZE)

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 40]
    success, encoded_img = cv2.imencode('.jpg', small_frame, encode_param)

    if success:
        result['image'] = encoded_img.ravel().tolist()
    else:
        result['image'] = []

    data_ready = True

    img_counter += 1

    # change mode triggered
    if CHANGE_MODE:
        if MODE == 1:
            cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            ret, frame = cam.read()
            if rate != 30:
                rate = 30
                # scoreDetectionMod = ScoreDetectionModule(rate-5)

        elif MODE == 2:
            cam = cv2.VideoCapture(
               r"C:\Users\evely\lepord_basketball\MS_2022_高鼎揚\demo\poster_new.mp4")
            ret, frame = cam.read()

            if rate != int(cam.get(cv2.CAP_PROP_FPS)):
                rate = int(cam.get(cv2.CAP_PROP_FPS))
                # scoreDetectionMod = ScoreDetectionModule(rate-5)

        CHANGE_MODE = False

    # break from the loop
    if TERMINATE_BACKEND:
        print("Terminate backend.")
        break


t_sock.join()
t_keyb.join()

print(img_counter//(time.time()-start))

if MODE != 0:
    cam.release()