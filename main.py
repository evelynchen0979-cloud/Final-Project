#----------------------------------------
# update notes
# 出手位置不再用「最後持球那一幀」的位置，改成取這個人在觸發前 15 幀（約 0.5 秒）的位置。
#----------------------------------------
from multiprocessing.pool import TERMINATE
from court_calib import (CourtCalibrator, select_source_ui, pick_video_file,
                               get_src_for_frame, load_saved_src, capture_from_open_camera)
from highlight_clip import make_highlight_reel, save_events, FrameRecorder

# ---------------------------------------------------------------
# 程式一啟動就先跳出 UI，選擇輸入來源 (在載入模型之前，所以會很快出現)
# ---------------------------------------------------------------
_SELECTION = select_source_ui(default_mode=2, allow_ndi=True)
if _SELECTION is None:
    print("[UI] Cancelled. Exit.")
    raise SystemExit

import supervision as sv
print("Supervision 版本：", sv.__version__)
print("Supervision 路徑：", sv.__file__)
import cv2
import os
import time
import json
import socket
import threading
import numpy as np
from pynput import keyboard
from ndi.ndi_connect import startConnect, refreshFrame
from ScoreDetectionModule1112 import ScoreDetectionModule, SOCK_IMG_SIZE


TERMINATE_BACKEND = False
CHANGE_MODE = False

# 由啟動 UI 決定：0 = NDI, 1 = 即時攝影機/GoPro, 2 = 影片檔
MODE = _SELECTION["mode"]
VIDEO_PATH = _SELECTION["video_path"]
CAMERA_INDEX = _SELECTION["camera_index"]
print(f"[UI] MODE={MODE} | VIDEO_PATH={VIDEO_PATH} | CAMERA_INDEX={CAMERA_INDEX}")

# connect to NDI and initialize model
startConnect()

if MODE == 0:
    ret, frame, timecode, rate = refreshFrame()

elif MODE == 1:
     cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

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
    cam = cv2.VideoCapture(VIDEO_PATH)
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
# 啟動時先在「實際要處理的第一張畫面」上點禁區四個角，SRC 會自動更新並存到 src_points.json。
# 順序：BL, BR, TR, TL（左右 = 站在中線面向籃框看過去的左右）
# 啟動選單取消勾選「先校正球場」，就會直接使用上次存的 SRC。
# ---------------------------------------------------------------
_calib_frame = frame_check if MODE == 2 else frame

if MODE == 1:
    # 即時攝影機：先顯示相機畫面 (可以調整相機角度)，按 S 擷取當下畫面並進入校正。
    # 如果啟動選單取消勾選「先校正球場」且已有可用的 SRC，就跳過這一步直接使用舊的 SRC。
    _need_calib = _SELECTION.get("recalibrate", True) or \
        load_saved_src(None if frame is None else frame.shape) is None
    if _need_calib:
        _captured = capture_from_open_camera(cam)
        if _captured is None:
            print("[CAM] Cancelled. Exit.")
            cam.release()
            raise SystemExit
        _calib_frame = _captured

SRC = get_src_for_frame(_calib_frame, recalibrate=_SELECTION.get("recalibrate", True))
if SRC is None:
    print("[CALIB] No SRC available (cancelled). Exit.")
    raise SystemExit

calib = CourtCalibrator(SRC)
print("[CALIB] CourtCalibrator initialized.")


scoreDetectionMod = ScoreDetectionModule(rate-5, calib=calib)

# 視窗改成可以用滑鼠拖曳調整大小 (WINDOW_NORMAL)，畫面會跟著縮放
# "draw" 是 ScoreDetectionModule 內 imshow 的視窗；先在這裡建立，就算模組檔案沒更新也能調整大小
cv2.namedWindow("draw", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("draw", 960, 540)
cv2.namedWindow("Tracking Verification", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("Tracking Verification", 960, 540)
cv2.namedWindow("2D Court Minimap", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow("2D Court Minimap", 420, 380)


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

# ===============================================================
# 自動深淺球衣身分判定 (大人 = 黑/深藍等深色，小孩 = 任何較淺色)
# ===============================================================
player_role_history = {}
player_darkness_Now = {}  # 紀錄當下場上每個人的上衣「感知亮度分數」

def get_torso_lightness_score(frame_bgr, bbox, scene_median_v=128.0):
    """
    計算上衣正中央的「感知亮度分數 (Lightness Score)」：
    數值越低代表越深色 (黑/深藍 -> adult)，數值越高代表越淺色 (白/灰/綠/黃/紅/淺藍 -> kid)。
    """
    if frame_bgr is None:
        return 50.0

    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1

    # 取上衣胸腹正中央 (寬 32%~68%, 高 20%~46%)，避開頭臉、手臂與下半身球褲
    tx1 = int(np.clip(x1 + 0.32 * w, 0, fw - 1))
    tx2 = int(np.clip(x1 + 0.68 * w, 0, fw - 1))
    ty1 = int(np.clip(y1 + 0.20 * h, 0, fh - 1))
    ty2 = int(np.clip(y1 + 0.46 * h, 0, fh - 1))

    if tx2 <= tx1 + 2 or ty2 <= ty1 + 2:
        return 50.0

    torso_bgr = frame_bgr[ty1:ty2, tx1:tx2]
    torso_hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
    torso_lab = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2LAB)

    # 1. 取 LAB 空間的 L 通道 (人眼感知亮度 0~255) 與 HSV 的 V 通道中位數
    med_L = float(np.median(torso_lab[:, :, 0]))
    med_V = float(np.median(torso_hsv[:, :, 2]))
    base_lightness = 0.6 * med_L + 0.4 * med_V

    # 2. 深藍色 (Navy Blue) 特徵識別：若色相落在藍色區間 (H: 95~135) 且非高明度淺藍，壓低亮度分數使其歸為深色
    h_ch, s_ch, v_ch = torso_hsv[:, :, 0], torso_hsv[:, :, 1], torso_hsv[:, :, 2]
    navy_mask = (h_ch >= 95) & (h_ch <= 135) & (s_ch >= 45) & (v_ch <= 145)
    navy_ratio = float(np.count_nonzero(navy_mask)) / float(h_ch.size)

    if navy_ratio > 0.30:
        base_lightness -= 28.0  # 深藍色球衣直接視為深色系 (adult)

    # 3. 根據當下畫面環境光 (scene_median_v) 進行正規化補償，抗陽光/陰影變化
    norm_lightness = base_lightness * (128.0 / max(scene_median_v, 40.0))
    return float(norm_lightness)


def classify_all_players_roles(frame_bgr, tracked_xyxy, tracked_ids):
    """
    一次評估場上所有球員的深淺：
    - 若場上有深有淺 (高低差 > 18)，自動取場上最大與最小的「中間值」切開大人與小孩！
    - 若場上只有同色系或單人，則使用環境光校正後的通用分界線 (78.0)。
    """
    if frame_bgr is None or len(tracked_ids) == 0:
        return {}

    # 快速抽樣環境光亮度 (每 8 像素取樣一次，不耗效能)
    small_gray = cv2.cvtColor(frame_bgr[::8, ::8], cv2.COLOR_BGR2GRAY)
    scene_v = float(np.median(small_gray))

    scores = {}
    for i, t_id in enumerate(tracked_ids):
        tid = int(t_id)
        bbox = [int(v) for v in tracked_xyxy[i]]
        scores[tid] = get_torso_lightness_score(frame_bgr, bbox, scene_median_v=scene_v)

    # 決定分界門檻：若場上同時有深衣人與淺衣人，自動以兩者中點切分！
    vals = list(scores.values())
    min_s, max_s = min(vals), max(vals)
    if len(vals) >= 2 and (max_s - min_s) >= 18.0:
        threshold = (min_s + max_s) / 2.0
    else:
        threshold = 78.0  # 單人或同色系時的自動環境光基準線

    roles_out = {}
    for tid, s_val in scores.items():
        raw_role = "adult" if s_val < threshold else "kid"

        # 15 幀滑動投票平滑化，防止轉身時跳動
        if tid not in player_role_history:
            player_role_history[tid] = deque(maxlen=15)
        player_role_history[tid].append(raw_role)
        votes = player_role_history[tid]
        roles_out[tid] = "kid" if votes.count("kid") > (len(votes) / 2.0) else "adult"

    return roles_out


# === 升級版 V3：超穩定「持球快取」與「0.5秒飛行屏蔽」演算法 ===
active_shot_info = None      
highlight_events = []        # 記錄的得分事件，分析結束後用來剪特輯
last_completed_shot = None   
shot_display_timer = 0       
was_detecting_shot = False   

history_buffer = deque(maxlen=90)
ball_owners = deque(maxlen=90)

# ---- 出手者 / 出手位置的回溯設定 ----
SHOT_POS_LOOKBACK = 15       # 出手位置 = 觸發前這麼多幀的位置 (約 0.5 秒，小朋友近距離投籃可再調小)
OWNER_MAX_AGE = 45           # 最後持球紀錄離觸發超過這麼多幀 (約 1.5 秒)，視為球被遮擋太久
HIGHLIGHT_PRE_SEC = 2.5      # 精彩特輯：出手前幾秒
HIGHLIGHT_POST_SEC = 2.5     # 精彩特輯：出手後幾秒
HIGHLIGHT_DIR = "highlights" # 特輯與事件檔的輸出資料夾
KEEP_RECORDING = True        # NDI / 攝影機模式的錄影檔，特輯剪完後是否保留 (保留才能之後換秒數重剪；很佔硬碟)
FALLBACK_POS_LOOKBACK = 25   # 完全沒有持球紀錄時，改用主球員並倒轉這麼多幀

# NDI / 攝影機模式沒有原始影片檔，分析時同時錄影 (背景執行緒)，結束後從錄影檔剪特輯
recorder = FrameRecorder(os.path.join(HIGHLIGHT_DIR, f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4"),
                         fps=rate if rate else 30)


def get_player_pos_at(pid, target_frame):
    """
    取得 pid 在 target_frame 當時的 (位置, 身分, 實際取到的幀)。
    優先取 <= target_frame 的最近一筆；歷史裡沒有那麼早的紀錄，就取最早出現的那一筆。
    找不到這個人則回傳 (None, None, None)。
    """
    if pid is None:
        return None, None, None
    for snap in reversed(history_buffer):
        if snap["frame"] <= target_frame and pid in snap["players"]:
            p = snap["players"][pid]
            return list(p["pos"]), p["role"], snap["frame"]
    for snap in history_buffer:  # 由舊到新：取最早的一筆
        if pid in snap["players"]:
            p = snap["players"][pid]
            return list(p["pos"]), p["role"], snap["frame"]
    return None, None, None

SPOT_SHORT_LABEL = {
    "left_corner": "L-Corner",   # 左底
    "left_wing": "L-45",         # 左 45 度
    "center": "Center",          # 中間
    "right_wing": "R-45",        # 右 45 度
    "right_corner": "R-Corner"   # 右底
}

def build_20_court_spots(calib):
    """
    建立場上固定的 18 個投籃點座標 (單位：公尺與 0~1 正規化座標)
    回傳結構: {"kid": [8個點...], "adult": [10個點...]}
    小朋友 L1 (籃下) 只有 3 個點：左底、中間、右底 (沒有兩個 45 度角)
    """
    c = calib.cfg
    W, L = c["court_w"], c["court_l"]
    hoop_x, hoop_y = W / 2.0, c["basket_from_baseline"]  # (7.5m, 1.575m)

    # 5 個方位對應的角度 (以籃框往中線方向為 0 度，左負右正)
    angles_deg = [
        ("left_corner", -82.0),   # 左底
        ("left_wing",   -45.0),   # 左 45 度
        ("center",        0.0),   # 中間
        ("right_wing",   45.0),   # 右 45 度
        ("right_corner", 82.0),   # 右底
    ]

    # 定義 4 種距離半徑 (公尺) — 若現場貼點位置不同，可直接微調這 4 個數字！
    radii_config = {
        "kid": {
            "level_1": 1.50,   # 小朋友 L1：籃下 (離框 1.5m)
            "level_2": 3.20,   # 小朋友 L2：罰球線內一步 (離框 3.2m)
        },
        "adult": {
            "level_1": 4.225,  # 成人 L1：罰球線距離 (離框 4.225m)
            "level_2": c["three_r"],  # 成人 L2：三分線 (6.75m)
        }
    }

    spots_db = {"kid": [], "adult": []}

    # 不使用的點位：小朋友 L1 (籃下) 刪除左右 45 度角，只留 左底 / 中間 / 右底
    skip_spots = {("kid", "level_1"): {"left_wing", "right_wing"}}

    for role, levels_dict in radii_config.items():
        for level_name, r_m in levels_dict.items():
            for spot_name, deg in angles_deg:
                if spot_name in skip_spots.get((role, level_name), ()):
                    continue
                rad = np.radians(deg)
                x_m = hoop_x + r_m * np.sin(rad)
                y_m = hoop_y + r_m * np.cos(rad)

                # 特例處理：成人三分線的「左底 / 右底」不能超出球場邊線，對齊底角三分線
                if role == "adult" and level_name == "level_2" and "corner" in spot_name:
                    x_m = c["three_corner"] if "left" in spot_name else (W - c["three_corner"])
                    y_m = hoop_y  # 與籃框同高的底角位置

                # 確保點位在球場合理範圍內
                x_m = float(np.clip(x_m, 0.5, W - 0.5))
                y_m = float(np.clip(y_m, 0.5, L - 0.5))

                spots_db[role].append({
                    "role": role,
                    "level": level_name,
                    "spot": spot_name,
                    "x_m": x_m,
                    "y_m": y_m,
                    "pos_01": [round(x_m / W, 4), round(y_m / L, 4)]
                })

    return spots_db

# 初始化建立 18 個固定點位資料庫 (變數名稱沿用 COURT_20_SPOTS)
COURT_20_SPOTS = build_20_court_spots(calib)


def get_court_zone(x01, y01, calib, role="adult"):
    """
    計算球員座標 (x01, y01) 距離該身分 (kid 或 adult) 10 個固定點中的哪一個點最近！
    回傳: (level_str, spot_str)
    """
    c = calib.cfg
    x_m = x01 * c["court_w"]
    y_m = y01 * c["court_l"]

    role_key = "kid" if role == "kid" else "adult"
    candidate_spots = COURT_20_SPOTS[role_key]

    # 找出歐氏距離最短的點位
    best_spot = min(
        candidate_spots,
        key=lambda s: np.hypot(x_m - s["x_m"], y_m - s["y_m"])
    )

    return best_spot["level"], best_spot["spot"]

def apply_person_lock_to_result(result_dict, calibrator, frame=None):
    global locked_track_id

    if result_dict is None or "person_boxes" not in result_dict:
        return result_dict

    raw_boxes = result_dict["person_boxes"]
    
    # ===============================================================
    # 過濾場外閒雜人等：只保留腳底在「球場範圍內」的人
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
            # 1. 空間座標過濾：因為鏡頭變形，靠近鏡頭的那條邊線實際上偏移到了 cx ≒ 0.88 左右
            #    (左右改成「從中線看」之後 x 方向反過來：原本 0.10~1.05 -> 現在 -0.05~0.90)
            # 2. 像素座標過濾：隔壁球場的人都在畫面左半邊 (foot_x < 500) 且偏上方 (foot_y < 500)
            
            in_logical_court = (-0.05 <= cx <= 0.90) and (-0.05 <= cy <= 1.05)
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

    # 3. 整理場上所有球員的追蹤資料、平滑座標與「自動深淺球衣身分 (kid / adult)」
    players_list = []
    result_dict["player_role"] = "adult"  # 預設主球員身分

    # 一次算出場上所有人的深淺球衣身分 (深色=adult, 淺色=kid)
    roles_map = classify_all_players_roles(frame, tracked.xyxy, tracked.tracker_id)

    for i in range(len(tracked)):
        t_id = int(tracked.tracker_id[i])
        x1, y1, x2, y2 = tracked.xyxy[i]
        h = float(y2 - y1)

        foot_x = (x1 + x2) / 2.0
        foot_y = float(y2) - 0.05 * h

        if calibrator is not None:
            rx, ry = calibrator.map_pixel_to_topdown(foot_x, foot_y, clamp=True)
            sx, sy = smooth_court_position(t_id, rx, ry)
        else:
            sx, sy = 0.5, 0.5

        bbox_int = [int(x1), int(y1), int(x2), int(y2)]
        role = roles_map.get(t_id, "adult")

        # 每一幀即時算出該名球員當下最接近 20 點中的哪個 Level 與 5 大方位
        if calibrator is not None:
            curr_level, curr_spot = get_court_zone(sx, sy, calibrator, role=role)
        else:
            curr_level, curr_spot = "level_1", "center"

        player_info = {
            "track_id": t_id,
            "role": role,          # 'kid' (淺色) 或 'adult' (深色)
            "level": curr_level,   # 'level_1' 或 'level_2'
            "spot": curr_spot,     # 'left_corner', 'left_wing', 'center', 'right_wing', 'right_corner'
            "pos": [round(sx, 4), round(sy, 4)],
            "bbox": bbox_int
        }
        players_list.append(player_info)

        # 同步更新主球員（當下出發/投籃者）的座標與身分
        if t_id == locked_track_id:
            result_dict["locked_person_bbox"] = [float(x1), float(y1), float(x2), float(y2)]
            result_dict["locked_person_pixel"] = [float(foot_x), float(foot_y)]
            result_dict["player_pos"] = [round(sx, 4), round(sy, 4)]
            result_dict["player_role"] = role  # 直接提供主球員的身分給 Unity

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


_keyboard_listener = None


def keyboard_detector():
    global _keyboard_listener
    with keyboard.Listener(on_release=on_release) as listener:
        _keyboard_listener = listener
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
            # 影片播完：這一次分析結束 (不再重播)，接著剪精彩特輯
            print("[VIDEO] 影片播放完畢，分析結束。")
            TERMINATE_BACKEND = True
            break

        # ADDED: GoPro / camera recovery
        if MODE == 1:
            if not ret or frame is None or frame.mean() < 5:
                print("[CAM WARNING] Bad/black frame. Reopening camera...")

                cam.release()
                time.sleep(0.5)

                cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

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

    # 目前這一幀的編號 (0 起算)，用來記錄得分事件：
    #   影片模式 -> 原始影片中的幀編號；NDI / 攝影機 -> 錄影檔中的幀編號 (同時把這一幀錄下來)
    if MODE == 2:
        cur_frame_idx = int(cam.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        cur_source = "video"
    else:
        cur_frame_idx = recorder.push(frame)
        cur_source = "recording"

    # shot analysis
    delay, result = scoreDetectionMod.predict(frame)

# apply person lock & jersey color classification after prediction
    result = apply_person_lock_to_result(result, calib, frame)

    # ===============================================================
    # 【升級 V3 + 球衣身分】每幀紀錄歷史位置、身分與「持球狀態」
    # ===============================================================
    current_players_dict = {
        p["track_id"]: {"pos": list(p["pos"]), "role": p["role"]}
        for p in result.get("players", [])
    }
    history_buffer.append({
        "frame": img_counter,
        "players": current_players_dict
    })

    # 嚴格判斷當下誰拿著球
    for (bx, by), brad in result.get("ball_list", []):
        for p in result.get("players", []):
            px1, py1, px2, py2 = p["bbox"]
            if (px1 - 20) <= bx <= (px2 + 20) and (py1 - 40) <= by <= py2:
                ball_owners.append({
                    "frame": img_counter,
                    "id": p["track_id"],
                    "role": p["role"],
                    "pos": list(p["pos"])
                })
                break

    is_detecting = result.get("is_detecting_shot", False)

    # 1. 當球剛飛進籃框區域 (Rising Edge)，啟動回溯！
    if is_detecting and not was_detecting_shot:
        shooter_id = None
        shooter_pos = None
        shooter_role = result.get("player_role", "adult")

        # 出手者 (ID)：找 15~90 幀前最後一個真正持球的人
        valid_owners = [o for o in ball_owners if (img_counter - 90) <= o["frame"] <= (img_counter - 15)]

        if valid_owners:
            best_owner = valid_owners[-1]
            shooter_id = best_owner["id"]
            shooter_role = best_owner["role"]
            age = img_counter - best_owner["frame"]
            age_sec = age / rate if rate else 0.0

            # 出手位置：不用「最後持球那一幀」的位置 (球被擋住時那筆可能是好幾秒前)，
            # 而是取這個人在「觸發前 SHOT_POS_LOOKBACK 幀」的位置
            pos, role, used = get_player_pos_at(shooter_id, img_counter - SHOT_POS_LOOKBACK)
            if pos is not None:
                shooter_pos, shooter_role = pos, role
                pos_src = f"歷史位置@F{used}"
            else:
                shooter_pos = best_owner["pos"]
                pos_src = "最後持球位置(歷史中找不到此人)"

            tag = "⚠️ 球被遮擋太久" if age > OWNER_MAX_AGE else "🏀"
            print(f"[SHOT TRIGGER] {tag} 持球紀錄鎖定 ID:{shooter_id} ({shooter_role}) | "
                  f"最後持球 {age} 幀前 (≈{age_sec:.1f}s) | 位置取自 {pos_src}")
        else:
            # 備案：以當下鎖定的主球員為準，倒轉 FALLBACK_POS_LOOKBACK 幀抓取位置與身分
            shooter_id = locked_track_id
            pos, role, used = get_player_pos_at(shooter_id, img_counter - FALLBACK_POS_LOOKBACK)
            if pos is not None:
                shooter_pos, shooter_role = pos, role
            print(f"[SHOT TRIGGER] ⚠️ 主球員備案 ID:{shooter_id} ({shooter_role}) | "
                  f"倒轉 {FALLBACK_POS_LOOKBACK} 幀抓取位置!")

        if shooter_pos is None:
            shooter_pos = result.get("player_pos") or [0.5, 0.5]

        zone, spot = get_court_zone(shooter_pos[0], shooter_pos[1], calib, role=shooter_role)
        active_shot_info = {
            "shooter_id": shooter_id,
            "shooter_role": shooter_role,
            "shot_pos": shooter_pos,
            "shot_zone": zone,   # "level_1" 或 "level_2"
            "shot_spot": spot,   # 5個方位: left_corner, left_wing, center, right_wing, right_corner
            "trigger_frame": cur_frame_idx,   # 球進入籃框區域的幀編號
            "trigger_source": cur_source      # "video" 或 "recording"
        }
        print(f"[SHOT TRIGGER] 鎖定 ID:{shooter_id} ({shooter_role}) | 點位: {spot} x {zone}")

    was_detecting_shot = is_detecting

    # ===============================================================
    # 2. 當投籃結果出爐時 (shot_type != "idle")，把出手快照與身分綁進 result！
    # ===============================================================
    # shot_type == "others"：模型判不出是哪一種投籃（傳球經過籃框時常出現），當作沒有投籃
    if result["shot_type"] == "others":
        print(f"[FILTER] frame {result['frame_cnt']}: shot_type='others' -> 視為非投籃 (pred={result.get('pred')})")
        result["shot_type"] = "idle"
        result["shot_result"] = "idle"
        result["ball_status"] = "idle"

    if result["shot_type"] != "idle":
        if active_shot_info is not None:
            result["shooter_id"] = active_shot_info["shooter_id"]
            result["shooter_role"] = active_shot_info["shooter_role"]
            result["shot_pos"] = active_shot_info["shot_pos"]
            result["shot_zone"] = active_shot_info["shot_zone"]
            result["shot_spot"] = active_shot_info["shot_spot"]
        else:
            role_now = result.get("player_role", "adult")
            curr_pos = result.get("player_pos") or [0.5, 0.5]
            zone_now, spot_now = get_court_zone(curr_pos[0], curr_pos[1], calib, role=role_now)
            result["shooter_id"] = locked_track_id
            result["shooter_role"] = role_now
            result["shot_pos"] = curr_pos
            result["shot_zone"] = zone_now
            result["shot_spot"] = spot_now

        last_completed_shot = {
            "result": result["shot_result"],
            "type": result["shot_type"],
            "pos": result["shot_pos"],
            "zone": f"{result['shot_spot']}/{result['shot_zone']}",
            "id": result["shooter_id"],
            "role": result["shooter_role"]
        }
        shot_display_timer = 45

        # ---- 得分事件記錄 (分析結束後剪成精彩特輯) ----
        if cur_frame_idx is not None and result["shot_result"] == "score":
            trig = None
            if active_shot_info is not None and active_shot_info.get("trigger_source") == cur_source:
                trig = active_shot_info.get("trigger_frame")
            if trig is not None:
                release_frame = max(0, trig - SHOT_POS_LOOKBACK)          # 估計的出手幀
            else:
                release_frame = max(0, cur_frame_idx - int(2 * rate))      # 沒有觸發紀錄時的備案
            highlight_events.append({
                "source": cur_source,
                "release_frame": int(release_frame),
                "trigger_frame": None if trig is None else int(trig),
                "score_frame": int(cur_frame_idx),
                "release_time_sec": round(release_frame / rate, 2) if rate else None,
                "shooter_id": result["shooter_id"],
                "shooter_role": result["shooter_role"],
                "spot": result["shot_spot"],
                "zone": result["shot_zone"],
            })
            print(f"[HIGHLIGHT] 記錄得分事件 #{len(highlight_events)} ({cur_source}): 出手約 F{release_frame} "
                  f"| {result['shot_spot']} x {result['shot_zone']}")
        active_shot_info = None  
    else:
        result["shooter_id"] = None
        result["shooter_role"] = result.get("player_role", "adult")
        result["shot_pos"] = None
        result["shot_zone"] = "idle"
        result["shot_spot"] = "idle"

    # 偵測結束 (Falling Edge) 卻沒有真正的投籃結果（例如傳球被判成 idle / others）：
    # 清掉出手者，避免小地圖一直停在 SHOOTING
    if not is_detecting and active_shot_info is not None:
        print("[SHOT] 偵測結束但沒有投籃結果，清除 SHOOTING 標示")
        active_shot_info = None

# === 升級版：顯示 5 大方位分界線、KID/ADULT 身分與 Level 1/2 的 2D 小地圖 ===
    vis_frame = frame.copy()
    # 稍微加寬小地圖畫布 (420x380)，讓球員旁邊的文字不會超出邊界
    minimap = np.zeros((380, 420, 3), dtype=np.uint8)
    # 小地圖視角：底線在上、中線在下 = 站在中線面向籃框看過去（左手邊=左、右手邊=右）
    
    margin_x = 70
    margin_y = 40
    map_size = 280
    cv2.rectangle(minimap, (margin_x, margin_y), (margin_x + map_size, margin_y + map_size), (100, 100, 100), 2)

    c = calib.cfg
    W, L = c["court_w"], c["court_l"]

    # 1. 計算籃框在小地圖上的像素座標 (位於下方底線中央)
    hoop_x01 = 0.5
    hoop_y01 = c["basket_from_baseline"] / L
    hoop_mx = int(hoop_x01 * map_size) + margin_x
    hoop_my = int(hoop_y01 * map_size) + margin_y

    # 2. 【更新】在小地圖上畫出固定的 20 個投籃點位 (Kids 10點 = 粉紫圈 / Adults 10點 = 暗青圈)
    for r_key, s_list in COURT_20_SPOTS.items():
        dot_color = (110, 70, 160) if r_key == "kid" else (140, 110, 40)
        for s in s_list:
            sx01, sy01 = s["pos_01"]
            smx = int(sx01 * map_size) + margin_x
            smy = int(sy01 * map_size) + margin_y
            # 畫出空心小圓點代表場上的 20 個定點膠帶位置
            cv2.circle(minimap, (smx, smy), 4, dot_color, 1)

    # 在小地圖邊緣標示 5 個方位名稱
    cv2.putText(minimap, "L-Corner", (margin_x - 62, margin_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
    cv2.putText(minimap, "L-45", (margin_x - 40, margin_y + map_size - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(minimap, "Center", (hoop_mx - 22, margin_y + map_size + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)
    cv2.putText(minimap, "R-45", (margin_x + map_size + 6, margin_y + map_size - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(minimap, "R-Corner", (margin_x + map_size + 5, margin_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
    # 3. 畫出禁區外框與 HOOP
    px0_01 = ((W - c["paint_w"]) / 2.0) / W
    px1_01 = px0_01 + (c["paint_w"] / W)
    py_top_01 = c["paint_l"] / L

    p_tl_x = int(px0_01 * map_size) + margin_x
    p_tl_y = margin_y
    p_br_x = int(px1_01 * map_size) + margin_x
    p_br_y = int(py_top_01 * map_size) + margin_y
    cv2.rectangle(minimap, (p_tl_x, p_tl_y), (p_br_x, p_br_y), (50, 160, 50), 1)

    cv2.circle(minimap, (hoop_mx, hoop_my), 7, (0, 100, 255), -1)
    cv2.putText(minimap, "HOOP", (hoop_mx - 18, hoop_my + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1)

    # 4. 畫出所有追蹤到的球員：同時顯示 [KID/ADULT]、[L1/L2] 與 [5大位置]
    for p in result.get("players", []):
        bx1, by1, bx2, by2 = p["bbox"]
        t_id = p["track_id"]
        role_str = p.get("role", "adult").upper()               # KID 或 ADULT
        lvl_str = "L1" if p.get("level") == "level_1" else "L2" # L1 或 L2
        spot_str = SPOT_SHORT_LABEL.get(p.get("spot"), "Center")
        px, py = p["pos"]

        # 顏色區分：主球員亮綠色；其他球員 KID 用粉紅色、ADULT 用橘藍色
        if t_id == locked_track_id:
            color = (0, 255, 0)
        else:
            color = (140, 100, 255) if role_str == "KID" else (255, 160, 0)

        # 在原圖畫框並標示：ID:1 [KID] L1 | L-45
        label_vis = f"ID:{t_id} [{role_str}] {lvl_str} | {spot_str}"
        cv2.rectangle(vis_frame, (bx1, by1), (bx2, by2), color, 2)
        cv2.putText(vis_frame, label_vis, (bx1, max(by1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 在 2D 小地圖畫點並標示兩行資訊：
        # 第一行：ID:1(KID)
        # 第二行：L-45 / L1
        map_x = int(px * map_size) + margin_x
        map_y = int(py * map_size) + margin_y
        cv2.circle(minimap, (map_x, map_y), 7, color, -1)
        cv2.putText(minimap, f"ID:{t_id}({role_str})", (map_x + 9, map_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(minimap, f"{spot_str}/{lvl_str}", (map_x + 9, map_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 180), 1)

    # 5. 畫出當前正在投籃的鎖定出手點 (SHOOTING...)
    if active_shot_info is not None:
        spx, spy = active_shot_info["shot_pos"]
        smx = int(spx * map_size) + margin_x
        smy = int(spy * map_size) + margin_y
        s_role = active_shot_info.get("shooter_role", "adult").upper()
        s_lvl = "L1" if active_shot_info.get("shot_zone") == "level_1" else "L2"
        s_spot = SPOT_SHORT_LABEL.get(active_shot_info.get("shot_spot"), "Center")

        cv2.circle(minimap, (smx, smy), 6, (0, 255, 255), -1)
        cv2.line(minimap, (smx, smy), (hoop_mx, hoop_my), (0, 200, 200), 1)
        cv2.putText(minimap, f"SHOOTING: {s_role} | {s_spot} ({s_lvl})", (15, margin_y + map_size + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)

    # 6. 投籃結果出爐後的特效 (顯示 SCORE! / MISS + 人物身分 + 位置 + Level)
    if shot_display_timer > 0 and last_completed_shot is not None:
        shot_display_timer -= 1
        spx, spy = last_completed_shot["pos"]
        smx = int(spx * map_size) + margin_x
        smy = int(spy * map_size) + margin_y

        c_role = last_completed_shot.get("role", "adult").upper()
        # 解析剛剛存的 zone 資訊
        raw_z = last_completed_shot.get("zone", "center/level_1")
        if "/" in raw_z:
            sp_key, lv_key = raw_z.split("/", 1)
        else:
            sp_key, lv_key = "center", raw_z
        c_spot = SPOT_SHORT_LABEL.get(sp_key, sp_key)
        c_lvl = "L1" if lv_key == "level_1" else "L2"

        if last_completed_shot["result"] == "score":
            res_color = (0, 255, 0)
            res_title = f"SCORE! [{c_role}]"
        else:
            res_color = (0, 0, 255)
            res_title = f"MISS [{c_role}]"

        res_sub = f"Spot: {c_spot} | {c_lvl}"

        # 畫出手點與連線
        cv2.circle(minimap, (smx, smy), 7, (0, 165, 255), -1)
        cv2.circle(minimap, (smx, smy), 10, res_color, 2)
        cv2.line(minimap, (smx, smy), (hoop_mx, hoop_my), res_color, 2)

        # 在小地圖上方與底部清楚印出結算資訊
        cv2.putText(minimap, res_title, (hoop_mx - 65, hoop_my - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, res_color, 2)
        cv2.putText(minimap, res_sub, (85, margin_y + map_size + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, res_color, 2)

    cv2.imshow("Tracking Verification", vis_frame)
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
        # 切換前先釋放舊的來源
        if "cam" in globals() and cam is not None:
            cam.release()

        if MODE == 1:
            cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            ret, frame = cam.read()
            if rate != 30:
                rate = 30
                # scoreDetectionMod = ScoreDetectionModule(rate-5)

        elif MODE == 2:
            # 按 c 切到影片模式時，如果還沒選過影片，就跳出檔案選擇視窗
            if VIDEO_PATH is None or not os.path.isfile(VIDEO_PATH):
                VIDEO_PATH = pick_video_file()
            if VIDEO_PATH is None:
                print("[UI] 沒有選擇影片，改回 NDI 模式 (Mode 0).")
                MODE = 0
                CHANGE_MODE = False
                continue
            cam = cv2.VideoCapture(VIDEO_PATH)
            ret, frame = cam.read()

            if rate != int(cam.get(cv2.CAP_PROP_FPS)):
                rate = int(cam.get(cv2.CAP_PROP_FPS))
                # scoreDetectionMod = ScoreDetectionModule(rate-5)

        CHANGE_MODE = False

    # break from the loop
    if TERMINATE_BACKEND:
        print("Terminate backend.")
        break


# 影片自己播完時，鍵盤監聽還在等 Esc，這裡主動停掉它
if _keyboard_listener is not None:
    _keyboard_listener.stop()

t_sock.join()
t_keyb.join()

print(img_counter//(time.time()-start))

if MODE != 0:
    cam.release()


# ===============================================================
# 分析結束：把得分事件剪成精彩特輯
#   影片檔模式：從原始影片剪；NDI / 攝影機模式：從分析時錄下的錄影檔剪
# ===============================================================
rec_times = recorder.close()   # 停止錄影 (沒錄過會回傳空 list)

video_events = [e for e in highlight_events if e["source"] == "video"]
rec_events = [e for e in highlight_events if e["source"] == "recording"]

if video_events and VIDEO_PATH:
    events_path = save_events(video_events, VIDEO_PATH, HIGHLIGHT_DIR)
    print(f"[HIGHLIGHT] 事件已存到 {events_path}")
    print("[HIGHLIGHT] 之後想換秒數，不用重跑分析：python highlight_clip.py <事件檔> --pre 3 --post 2")
    make_highlight_reel(VIDEO_PATH, video_events,
                        pre_sec=HIGHLIGHT_PRE_SEC, post_sec=HIGHLIGHT_POST_SEC,
                        out_dir=HIGHLIGHT_DIR)

if rec_events and rec_times:
    events_path = save_events(rec_events, recorder.path, HIGHLIGHT_DIR, frame_times=rec_times)
    print(f"[HIGHLIGHT] 事件已存到 {events_path}")
    make_highlight_reel(recorder.path, rec_events,
                        pre_sec=HIGHLIGHT_PRE_SEC, post_sec=HIGHLIGHT_POST_SEC,
                        out_dir=HIGHLIGHT_DIR, frame_times=rec_times)

if not highlight_events:
    print("[HIGHLIGHT] 這次分析沒有偵測到得分，不產生特輯。")

# 錄影檔：沒有得分事件，或設定不保留時刪除
if rec_times and (not rec_events or not KEEP_RECORDING):
    try:
        os.remove(recorder.path)
        print(f"[REC] 已刪除錄影檔：{recorder.path}")
    except OSError as e:
        print(f"[REC] 無法刪除錄影檔：{e}")
elif rec_times:
    print(f"[REC] 保留錄影檔：{recorder.path}")


#----------------------------
# 新增 mode 0 和 mode 1 highlight剪輯
#---------------------------