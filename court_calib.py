import cv2
import json
import numpy as np
import os
from datetime import datetime


# ======================================================================
# 球場尺寸（單位：公尺）。半場 = 底線到中線。
# 如果你的場地不是標準尺寸，請用捲尺量實際的「禁區寬、禁區長、半場寬、半場長」，
# 改成 "CUSTOM" 的數值，結果會準很多。
# ======================================================================
COURT_PRESETS = {
    "FIBA": dict(court_w=15.00, court_l=14.00, paint_w=4.90, paint_l=5.80,
                 ft_radius=1.80, basket_from_baseline=1.575,
                 three_r=6.75, three_corner=0.90),
    "NBA":  dict(court_w=15.24, court_l=14.33, paint_w=4.88, paint_l=5.79,
                 ft_radius=1.83, basket_from_baseline=1.60,
                 three_r=7.24, three_corner=0.91),
    "CUSTOM": dict(court_w=15.00, court_l=14.00, paint_w=4.90, paint_l=5.80,
                   ft_radius=1.80, basket_from_baseline=1.575,
                   three_r=6.75, three_corner=0.90),
}


# ----------------------------------------------------------------------
# 左右方向的定義：
#   "midcourt": 站在中線面向籃框/底線看過去，右手邊 = 右。
#               x01 越大越靠右；俯視圖是「底線在上、中線在下」。
#   "baseline": 站在底線後面（籃框背後）面向中線，右手邊 = 右（舊版）。
# ----------------------------------------------------------------------
VIEW_FROM = "midcourt"


class CourtCalibrator:
    """
    Provide SRC points in PIXELS on the camera frame (the PAINT / 禁區 corners),
    in THIS ORDER:
        BL = 底線這一側的「左」角
        BR = 底線這一側的「右」角
        TR = 罰球線這一側的「右」角
        TL = 罰球線這一側的「左」角
    「左 / 右」依 VIEW_FROM 而定：
        "midcourt" (預設)：站在中線面向籃框，你的左手邊 = 左、右手邊 = 右
        "baseline"：站在底線後面面向中線，左手邊 = 左、右手邊 = 右

    Then call:
        x01, y01 = calib.map_pixel_to_topdown(cx, cy, clamp=False)

    Output (整個半場，正規化到 [0..1])：
        x01：0 = 最左邊、1 = 最右邊（左右依 VIEW_FROM）
        y01：0 = 底線、1 = 中線（與 VIEW_FROM 無關）
    禁區四個點之外的地方是由 homography 外推出來的，離禁區越遠誤差越大。
    """

    def __init__(self, src_pts, court="FIBA", px_per_m=60, debug=False, view_from=None):
        if src_pts is None or len(src_pts) != 4:
            raise ValueError("src_pts must be 4 points: [BL, BR, TR, TL]")

        cfg = COURT_PRESETS[court] if isinstance(court, str) else dict(court)
        self.cfg = cfg
        self.ppm = float(px_per_m)
        self.debug = bool(debug)

        view_from = VIEW_FROM if view_from is None else view_from
        if view_from not in ("midcourt", "baseline"):
            raise ValueError('view_from must be "midcourt" or "baseline"')
        self.view_from = view_from
        # midcourt：俯視圖底線在上（畫布 Y = 離底線距離）；baseline：底線在下
        self.baseline_on_top = (view_from == "midcourt")

        self.src = np.array(src_pts, dtype=np.float32)

        # 俯視圖畫布 = 整個半場
        self.canvas_w = int(round(cfg["court_w"] * self.ppm))
        self.canvas_h = int(round(cfg["court_l"] * self.ppm))

        # 禁區放在半場底線正中央
        x0 = (cfg["court_w"] - cfg["paint_w"]) / 2.0
        x1 = x0 + cfg["paint_w"]
        y0 = 0.0                      # 底線
        y1 = cfg["paint_l"]           # 罰球線

        # 公尺 -> 畫布像素（y 向上為正，所以要翻轉）
        self.dst = np.array([
            self._m2px(x0, y0),  # BL
            self._m2px(x1, y0),  # BR
            self._m2px(x1, y1),  # TR
            self._m2px(x0, y1),  # TL
        ], dtype=np.float32)

        self.H_mat = cv2.getPerspectiveTransform(self.src, self.dst)
        self.H = self.H_mat  # 保留舊名稱(矩陣)，相容原本的後端程式

        if self.debug:
            print("[CALIB] src (BL,BR,TR,TL) =")
            for i, p in enumerate(self.src.tolist(), 1):
                print(f"  {i}: {p}")
            print(f"[CALIB] court={court} canvas = {self.canvas_w} x {self.canvas_h}px ({self.ppm} px/m)")
            print("[CALIB] dst =\n", self.dst)
            print("[CALIB] H =\n", self.H_mat)

    def _m2px(self, xm, ym):
        """xm：從左邊算起的公尺數（左右依 view_from）；ym：離底線的公尺數。"""
        if self.baseline_on_top:
            return [xm * self.ppm, ym * self.ppm]
        return [xm * self.ppm, self.canvas_h - ym * self.ppm]

    def _canvas_to_norm(self, X, Y):
        x01 = X / self.canvas_w
        y01 = (Y / self.canvas_h) if self.baseline_on_top else 1.0 - (Y / self.canvas_h)
        return x01, y01

    # ------------------------------------------------------------------
    def _warp_point(self, x, y):
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        w = cv2.perspectiveTransform(pt, self.H_mat)
        return float(w[0, 0, 0]), float(w[0, 0, 1])

    def map_pixel_to_meters(self, x, y):
        """回傳 (x_m, y_m)：離底線左角的橫向 / 縱向距離（公尺）。"""
        X, Y = self._warp_point(x, y)
        if self.baseline_on_top:
            return X / self.ppm, Y / self.ppm
        return X / self.ppm, (self.canvas_h - Y) / self.ppm

    def map_pixel_to_topdown(self, x, y, clamp=True):
        X, Y = self._warp_point(x, y)

        x01, y01 = self._canvas_to_norm(X, Y)

        if clamp:
            x01 = float(np.clip(x01, 0.0, 1.0))
            y01 = float(np.clip(y01, 0.0, 1.0))
        return float(x01), float(y01)

    def map_pixel_to_topdown_debug(self, x, y, clamp=True, tag=""):
        X, Y = self._warp_point(x, y)
        x01, y01 = self._canvas_to_norm(X, Y)

        if clamp:
            x01c = float(np.clip(x01, 0.0, 1.0))
            y01c = float(np.clip(y01, 0.0, 1.0))
        else:
            x01c, y01c = float(x01), float(y01)

        tag_str = f" {tag}" if tag else ""
        print(
            f"[CALIB]{tag_str} in_px=({x:.1f},{y:.1f}) "
            f"-> warped=({X:.1f},{Y:.1f}) "
            f"-> norm=({x01:.4f},{y01:.4f}) "
            f"-> clamp=({x01c:.4f},{y01c:.4f})"
        )
        return x01c, y01c

    # ------------------------------------------------------------------
    def warp_frame_topdown(self, frame):
        return cv2.warpPerspective(frame, self.H_mat, (self.canvas_w, self.canvas_h))

    def court_lines_m(self):
        """
        回傳所有球場線條，單位公尺：{名稱: (Nx2 點陣列, BGR顏色)}
        原點 = 底線左角，x 向右、y 朝中線。
        """
        c = self.cfg
        W, L = c["court_w"], c["court_l"]
        cx = W / 2.0
        px0 = (W - c["paint_w"]) / 2.0
        px1 = px0 + c["paint_w"]
        pl = c["paint_l"]
        n = 80

        lines = {}
        lines["baseline"] = ([(0, 0), (W, 0)], (255, 255, 0))
        lines["left_sideline"] = ([(0, 0), (0, L)], (255, 255, 0))
        lines["right_sideline"] = ([(W, 0), (W, L)], (255, 255, 0))
        lines["halfcourt"] = ([(0, L), (W, L)], (255, 0, 255))

        # 禁區 + 罰球圈上半圓
        lines["paint"] = ([(px0, 0), (px0, pl), (px1, pl), (px1, 0)], (0, 0, 255))
        t = np.linspace(0, np.pi, n)
        r = c["ft_radius"]
        lines["ft_circle"] = (np.c_[cx + r * np.cos(t), pl + r * np.sin(t)], (0, 0, 255))

        # 中圈（半場這一側的半圓）
        lines["center_circle"] = (np.c_[cx + r * np.cos(t), L - r * np.sin(t)], (255, 0, 255))

        # 三分線：兩側直線 + 圓弧
        R = c["three_r"]
        by = c["basket_from_baseline"]
        xl = c["three_corner"]
        xr = W - c["three_corner"]
        dx = cx - xl
        if R > dx:
            dy = np.sqrt(R ** 2 - dx ** 2)
            yj = by + dy
            t1 = np.arctan2(dy, dx)
            ta = np.linspace(np.pi - t1, t1, n)  # 左 -> 右
            arc = np.c_[cx + R * np.cos(ta), by + R * np.sin(ta)]
            pts = np.vstack([[(xl, 0), (xl, yj)], arc, [(xr, yj), (xr, 0)]])
            lines["three_point"] = (pts, (0, 255, 0))

        # 籃框
        tb = np.linspace(0, 2 * np.pi, 40)
        rb = 0.225
        lines["basket"] = (np.c_[cx + rb * np.cos(tb), by + rb * np.sin(tb)], (0, 165, 255))
        return lines

    def draw_court_overlay(self, topdown, thickness=2):
        """在俯視圖上畫出理論球場線：邊線/底線、半場線、中圈、禁區、罰球圈、三分線、籃框。"""
        img = topdown.copy()
        for name, (pts, color) in self.court_lines_m().items():
            px = np.array([self._m2px(x, y) for x, y in pts], dtype=np.float32)
            cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)],
                          False, color, thickness, cv2.LINE_AA)
        return img

    def draw_court_on_frame(self, frame, thickness=2):
        """
        把球場線用反向 homography 投回「原始攝影機畫面」。
        用來檢查：畫出來的線有沒有和畫面中真實的線對上。

        相機離球場很近時，半場線、邊線的後半段會落在「相機後方」(看不到的地方)。
        那些點用 homography 算出來會翻到畫面的另一邊，把線連成一個大 X。
        所以這裡把每條線切成很多小點，只畫「在相機前方」的部分。
        """
        img = frame.copy()
        Hinv = np.linalg.inv(self.H_mat)

        # 以禁區中心為基準，判斷哪一側是「相機前方」(齊次座標 w 的正負號)
        center = self.dst.mean(axis=0)
        ref_w = (Hinv @ np.array([center[0], center[1], 1.0]))[2]
        ref_sign = 1.0 if ref_w >= 0 else -1.0

        for name, (pts, color) in self.court_lines_m().items():
            canvas = np.array([self._m2px(x, y) for x, y in pts], dtype=np.float64)

            # 沿著線每約 4 個俯視圖像素取一個點
            dense = [canvas[0]]
            for p0, p1 in zip(canvas[:-1], canvas[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / 4.0)))
                for t in np.linspace(0.0, 1.0, n + 1)[1:]:
                    dense.append(p0 + (p1 - p0) * t)
            dense = np.array(dense)

            hom = np.c_[dense, np.ones(len(dense))] @ Hinv.T      # N x 3
            w = hom[:, 2] * ref_sign
            ok = w > 1e-6                                          # 只留相機前方的點
            xy = hom[:, :2] / np.where(ok, hom[:, 2], 1.0)[:, None]
            ok &= np.all(np.abs(xy) < 20000, axis=1)

            # 把連續的「可見」點切成一段一段來畫
            i, n_pts = 0, len(ok)
            while i < n_pts:
                if not ok[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n_pts and ok[j + 1]:
                    j += 1
                if j > i:
                    cv2.polylines(img, [np.round(xy[i:j + 1]).astype(np.int32).reshape(-1, 1, 2)],
                                  False, color, thickness, cv2.LINE_AA)
                i = j + 1
        return img

    # ------------------------------------------------------------------
    @staticmethod
    def _xy_from_processed_to_original(x, y, orig_shape, proc_shape, keep_aspect=True):
        oh, ow = int(orig_shape[0]), int(orig_shape[1])
        ph, pw = int(proc_shape[0]), int(proc_shape[1])

        x = float(x)
        y = float(y)

        if (oh == ph) and (ow == pw):
            return x, y

        if not keep_aspect:
            return x * (ow / pw), y * (oh / ph)

        r = min(pw / ow, ph / oh)
        new_w = ow * r
        new_h = oh * r
        pad_x = (pw - new_w) / 2.0
        pad_y = (ph - new_h) / 2.0

        return (x - pad_x) / r, (y - pad_y) / r

    def map_pixel_from_processed(self, x, y, orig_shape, proc_shape,
                                 keep_aspect=True, clamp=True, debug=True, tag=""):
        xo, yo = self._xy_from_processed_to_original(
            x, y, orig_shape=orig_shape, proc_shape=proc_shape, keep_aspect=keep_aspect
        )

        if debug:
            tag_str = f" {tag}" if tag else ""
            print(
                f"[CALIB]{tag_str} proc_px=({x:.1f},{y:.1f}) "
                f"proc_shape={proc_shape} "
                f"-> orig_px=({xo:.1f},{yo:.1f}) "
                f"orig_shape={orig_shape} keep_aspect={keep_aspect}"
            )
            return self.map_pixel_to_topdown_debug(xo, yo, clamp=clamp, tag="(orig-mapped)")

        return self.map_pixel_to_topdown(xo, yo, clamp=clamp)


def crop_resize_to_1920x1080(frame):
    """
    Converts GoPro 4:3 photo/frame into 1920x1080.
    """
    h, w = frame.shape[:2]
    target_h = int(w * 9 / 16)

    if target_h > h:
        target_w = int(h * 16 / 9)
        start_x = (w - target_w) // 2
        cropped = frame[:, start_x:start_x + target_w]
    else:
        start_y = (h - target_h) // 2
        cropped = frame[start_y:start_y + target_h, :]

    resized = cv2.resize(cropped, (1920, 1080))

    print("Original resolution:", w, "x", h)
    print("Cropped resolution:", cropped.shape[1], "x", cropped.shape[0])
    print("Resized resolution:", resized.shape[1], "x", resized.shape[0])

    return resized


def click_src_points(frame):
    """
    Click the 4 corners of the PAINT (禁區) in order:
        1. BL = 底線側左角
        2. BR = 底線側右角
        3. TR = 罰球線側右角
        4. TL = 罰球線側左角
    左 / 右依 VIEW_FROM：預設是「站在中線面向籃框看過去」的左右。

    Press R to reset.  Press Q or ESC to quit.
    Returns list of 4 [x,y] or None.
    """
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
            print(f"[CLICK] {len(pts)}/4: ({x}, {y})")

    cv2.namedWindow("CALIB", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("CALIB", on_mouse)

    labels = ["BL (baseline-L)", "BR (baseline-R)", "TR (FT line-R)", "TL (FT line-L)"]
    if VIEW_FROM == "midcourt":
        view_txt = "L/R = as seen from MIDCOURT, facing the basket"
    else:
        view_txt = "L/R = as seen from BEHIND the baseline, facing midcourt"

    while True:
        vis = frame.copy()

        for i, (px, py) in enumerate(pts):
            cv2.circle(vis, (px, py), 8, (0, 255, 0), -1)
            cv2.putText(vis, f"{i + 1}:{labels[i]}", (px + 10, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if len(pts) > 1:
            cv2.polylines(vis, [np.array(pts, dtype=np.int32)],
                          len(pts) == 4, (0, 255, 0), 2)

        cv2.putText(vis, "Click the 4 PAINT corners: BL, BR, TR, TL",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(vis, "R = reset | Q / ESC = quit",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(vis, view_txt,
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow("CALIB", vis)
        key = cv2.waitKey(16) & 0xFF

        if key == ord("r"):
            pts.clear()
            print("[CALIB] Reset.")
        elif key == ord("q") or key == 27:
            cv2.destroyWindow("CALIB")
            return None
        elif len(pts) == 4:
            cv2.destroyWindow("CALIB")
            return [list(p) for p in pts]


def capture_frame_from_live_camera(
    camera_index=1,
    width=1920,
    height=1080,
    fps=30,
    backend=cv2.CAP_DSHOW,
    warmup_frames=10
):
    cap = cv2.VideoCapture(camera_index, backend)

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    if not cap.isOpened():
        print(f"[CAM ERROR] Could not open live camera index {camera_index}.")
        return None

    print(f"[CAM] Opened live camera index {camera_index}.")
    print(f"[CAM] Skipping first {warmup_frames} warmup frames...")
    print("[CAM] Press S to capture calibration frame.")
    print("[CAM] Press Q or ESC to quit.")

    cv2.namedWindow("LIVE CAMERA", cv2.WINDOW_NORMAL)
    warmup_count = 0

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            placeholder = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Waiting for camera feed...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(placeholder, "Press Q / ESC to quit", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
            cv2.imshow("LIVE CAMERA", placeholder)

            key = cv2.waitKey(100) & 0xFF
            if key == ord("q") or key == 27:
                print("[CAM] Cancelled.")
                cap.release()
                cv2.destroyWindow("LIVE CAMERA")
                return None
            continue

        if warmup_count < warmup_frames:
            warmup_count += 1
            continue

        vis = frame.copy()
        cv2.putText(vis, "Live Calibration Camera", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(vis, "Press S to capture | Q / ESC to quit", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("LIVE CAMERA", vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            captured = frame.copy()
            os.makedirs("calibration_images", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join("calibration_images",
                                     f"live_court_calibration_{timestamp}.jpg")
            cv2.imwrite(save_path, captured)
            print(f"[CAM] Saved calibration frame: {save_path}")
            cap.release()
            cv2.destroyWindow("LIVE CAMERA")
            return captured

        elif key == ord("q") or key == 27:
            print("[CAM] Cancelled.")
            cap.release()
            cv2.destroyWindow("LIVE CAMERA")
            return None


def capture_from_open_camera(cam, window="LIVE CAMERA", save_dir="calibration_images"):
    """
    用「已經開好的」cv2.VideoCapture 顯示即時畫面，讓你調整相機角度：
        S = 擷取當下畫面並回傳 (同時存到 calibration_images/)
        Q / ESC = 取消，回傳 None
    cam 不會被關閉，main 之後可以繼續使用同一個相機。
    """
    print("[CAM] Live preview: press S to capture the calibration frame, Q / ESC to quit.")
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 960, 540)

    while True:
        ret, frame = cam.read()

        if not ret or frame is None:
            placeholder = np.zeros((540, 960, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Waiting for camera feed...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(placeholder, "Press Q / ESC to quit", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
            cv2.imshow(window, placeholder)
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q") or key == 27:
                cv2.destroyWindow(window)
                return None
            continue

        vis = frame.copy()
        cv2.putText(vis, "Live Calibration Camera", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(vis, "Press S to capture & calibrate | Q / ESC to quit", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow(window, vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s") or key == ord("S"):
            captured = frame.copy()
            try:
                os.makedirs(save_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, f"live_court_calibration_{timestamp}.jpg")
                cv2.imwrite(save_path, captured)
                print(f"[CAM] Saved calibration frame: {save_path}")
            except Exception as e:
                print(f"[CAM] Could not save calibration frame: {e}")
            cv2.destroyWindow(window)
            return captured

        elif key == ord("q") or key == 27:
            print("[CAM] Cancelled.")
            cv2.destroyWindow(window)
            return None


def read_frame_from_image_or_video(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return None

    print("Loaded frame resolution:", frame.shape[1], "x", frame.shape[0])
    return frame


# ======================================================================
# 啟動 UI：選擇輸入來源 (NDI / 攝影機 / 影片檔)
# ======================================================================
_LAST_SOURCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_source.json")

VIDEO_TYPES = "*.mp4 *.MP4 *.mov *.MOV *.avi *.AVI *.mkv *.MKV *.m4v *.wmv"
IMAGE_TYPES = "*.jpg *.JPG *.jpeg *.png *.PNG *.bmp"


def _load_last_source():
    try:
        with open(_LAST_SOURCE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_last_source(d):
    try:
        with open(_LAST_SOURCE_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[UI] Could not save last_source.json: {e}")


def _file_types(allow_images=False):
    types = [("影片檔", VIDEO_TYPES)]
    if allow_images:
        types = [("影片 / 圖片", VIDEO_TYPES + " " + IMAGE_TYPES)] + types
    return types + [("所有檔案", "*.*")]


def pick_video_file(initial_dir=None, allow_images=False):
    """跳出檔案總管視窗讓使用者選影片，回傳路徑；取消則回傳 None。"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if not initial_dir or not os.path.isdir(initial_dir):
        initial_dir = os.path.expanduser("~")
    path = filedialog.askopenfilename(
        parent=root, title="選擇影片檔", initialdir=initial_dir,
        filetypes=_file_types(allow_images)
    )
    root.destroy()
    return os.path.normpath(path) if path else None


def select_source_ui(default_mode=2, allow_ndi=True, allow_images=False, show_recalibrate=True):
    """
    程式啟動時跳出的選單，回傳：
        {"mode": 0|1|2, "video_path": str|None, "camera_index": int, "recalibrate": bool}
    mode 0 = NDI 串流, 1 = 即時攝影機/GoPro, 2 = 上傳影片檔
    使用者取消則回傳 None。上次的選擇會記在 last_source.json。
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox

    last = _load_last_source()
    mode0 = last.get("mode", default_mode)
    if mode0 == 0 and not allow_ndi:
        mode0 = 2

    root = tk.Tk()
    root.title("選擇輸入來源")
    root.resizable(False, False)
    root.option_add("*Font", ("Microsoft JhengHei UI", 11))

    mode_var = tk.IntVar(value=mode0)
    cam_var = tk.StringVar(value=str(last.get("camera_index", 0)))
    path_var = tk.StringVar(value=last.get("video_path") or "")
    recal_var = tk.BooleanVar(value=bool(last.get("recalibrate", True)))
    result = {"value": None}

    body = tk.Frame(root, padx=20, pady=14)
    body.pack(fill="both")
    tk.Label(body, text="請選擇要使用的輸入模式",
             font=("Microsoft JhengHei UI", 13, "bold")).pack(anchor="w", pady=(0, 8))

    if allow_ndi:
        tk.Radiobutton(body, text="Mode 0　NDI 串流", variable=mode_var, value=0,
                       command=lambda: refresh()).pack(anchor="w", pady=4)

    r1 = tk.Frame(body)
    r1.pack(fill="x", pady=4)
    tk.Radiobutton(r1, text="Mode 1　即時攝影機 / GoPro　編號：", variable=mode_var, value=1,
                   command=lambda: refresh()).pack(side="left")
    spin = tk.Spinbox(r1, from_=0, to=9, width=3, textvariable=cam_var)
    spin.pack(side="left")

    r2 = tk.Frame(body)
    r2.pack(fill="x", pady=4)
    tk.Radiobutton(r2, text="Mode 2　上傳影片檔", variable=mode_var, value=2,
                   command=lambda: refresh()).pack(anchor="w")
    r3 = tk.Frame(body)
    r3.pack(fill="x", padx=(24, 0))
    entry = tk.Entry(r3, textvariable=path_var, width=48, state="readonly")
    entry.pack(side="left", padx=(0, 6))
    browse_btn = tk.Button(r3, text="瀏覽…", width=8, command=lambda: browse())
    browse_btn.pack(side="left")

    if show_recalibrate:
        tk.Checkbutton(body, text="啟動後先校正球場（點禁區四個角，自動更新 SRC）",
                       variable=recal_var).pack(anchor="w", pady=(12, 0))

    def refresh():
        m = mode_var.get()
        spin.config(state="normal" if m == 1 else "disabled")
        browse_btn.config(state="normal" if m == 2 else "disabled")
        entry.config(state="readonly")

    def browse():
        init = os.path.dirname(path_var.get()) if path_var.get() else None
        if not init or not os.path.isdir(init):
            init = os.path.expanduser("~")
        p = filedialog.askopenfilename(parent=root, title="選擇影片檔", initialdir=init,
                                       filetypes=_file_types(allow_images))
        if p:
            path_var.set(os.path.normpath(p))
            mode_var.set(2)
            refresh()

    def confirm(event=None):
        m = mode_var.get()
        cam_idx = 0
        vp = None
        if m == 1:
            try:
                cam_idx = int(cam_var.get())
            except ValueError:
                messagebox.showwarning("提示", "攝影機編號必須是整數", parent=root)
                return
        elif m == 2:
            vp = path_var.get()
            if not vp or not os.path.isfile(vp):
                messagebox.showwarning("提示", "請先按「瀏覽…」選擇一個影片檔", parent=root)
                return
        recal = bool(recal_var.get()) if show_recalibrate else True
        result["value"] = {"mode": m, "video_path": vp or None, "camera_index": cam_idx,
                           "recalibrate": recal}
        _save_last_source({"mode": m, "video_path": vp or path_var.get() or None,
                           "camera_index": cam_idx, "recalibrate": recal})
        root.destroy()

    def cancel(event=None):
        root.destroy()

    btns = tk.Frame(root, padx=20, pady=(0))
    btns.pack(fill="x", pady=(0, 14))
    tk.Button(btns, text="開始", width=10, command=confirm).pack(side="right")
    tk.Button(btns, text="取消", width=10, command=cancel).pack(side="right", padx=8)

    root.bind("<Return>", confirm)
    root.bind("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)

    refresh()
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    root.geometry(f"+{(root.winfo_screenwidth() - w) // 2}+{(root.winfo_screenheight() - h) // 3}")
    root.attributes("-topmost", True)
    root.mainloop()
    return result["value"]


# ======================================================================
# 自動校正：在實際要處理的畫面上點 SRC，並存到 src_points.json
# ======================================================================
SRC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src_points.json")


def save_src(src, frame_shape=None):
    data = {
        "src": [[float(x), float(y)] for x, y in src],
        "view_from": VIEW_FROM,
        "frame_size": [int(frame_shape[1]), int(frame_shape[0])] if frame_shape is not None else None,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        with open(SRC_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[CALIB] SRC saved to {SRC_FILE}")
    except Exception as e:
        print(f"[CALIB] Could not save SRC: {e}")


def load_saved_src(frame_shape=None):
    """讀取上次存的 SRC；左右定義或畫面大小不一致就回傳 None。"""
    try:
        with open(SRC_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return None

    if d.get("view_from") != VIEW_FROM:
        print("[CALIB] Saved SRC was made with a different VIEW_FROM, ignoring it.")
        return None
    if frame_shape is not None and d.get("frame_size"):
        if list(d["frame_size"]) != [int(frame_shape[1]), int(frame_shape[0])]:
            print(f"[CALIB] Saved SRC frame size {d['frame_size']} != current "
                  f"{[int(frame_shape[1]), int(frame_shape[0])]}, ignoring it.")
            return None
    src = d.get("src")
    if not src or len(src) != 4:
        return None
    return [[float(x), float(y)] for x, y in src]


def calibrate_on_frame(frame):
    """
    讓使用者在 frame 上點禁區四個角，接著把球場線投回畫面讓你檢查：
        ENTER = 接受 | R = 重點 | Q / ESC = 取消
    回傳 SRC (4 個 [x, y])；取消則回傳 None。
    """
    while True:
        pts = click_src_points(frame)
        if pts is None:
            return None

        vis = CourtCalibrator(pts).draw_court_on_frame(frame)
        cv2.putText(vis, "ENTER = accept | R = redo | Q / ESC = cancel",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.namedWindow("CALIB CHECK", cv2.WINDOW_NORMAL)
        cv2.imshow("CALIB CHECK", vis)

        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (13, 10):
                cv2.destroyWindow("CALIB CHECK")
                return pts
            if key == ord("r"):
                cv2.destroyWindow("CALIB CHECK")
                break
            if key == ord("q") or key == 27:
                cv2.destroyWindow("CALIB CHECK")
                return None


def get_src_for_frame(frame, recalibrate=True):
    """
    main 呼叫這個函式取得 SRC：
        recalibrate=True  -> 先在 frame 上點四個角並自動存檔 (預設)
        recalibrate=False -> 直接用上次存的 SRC (沒有或不吻合時才重新點)
    回傳 SRC，或 None (取消且沒有可用的舊 SRC)。
    """
    if frame is None:
        src = load_saved_src(None)
        if src is None:
            print("[CALIB] No frame available and no saved SRC.")
        return src

    if not recalibrate:
        src = load_saved_src(frame.shape)
        if src is not None:
            print("[CALIB] Using saved SRC:", src)
            return src
        print("[CALIB] No valid saved SRC, calibrating now...")

    pts = calibrate_on_frame(frame)
    if pts is None:
        saved = load_saved_src(frame.shape)
        if saved is not None:
            print("[CALIB] Cancelled, using last saved SRC.")
        return saved

    save_src(pts, frame.shape)
    print("SRC = [")
    for p in pts:
        print(f"    [{float(p[0])}, {float(p[1])}],")
    print("]")
    return pts


# ============================ RUN DIRECTLY ============================
if __name__ == "__main__":

    # 影片 / 圖片的 GoPro 4:3 原圖要裁成 1920x1080 時設 True
    RESIZE_TO_1920x1080 = True

    # 球場規格："FIBA" / "NBA" / "CUSTOM"（CUSTOM 請改 COURT_PRESETS 內的數值）
    COURT_TYPE = "FIBA"

    # 跳出 UI 選擇輸入來源（校正只需要一張畫面，所以沒有 NDI 選項）
    sel = select_source_ui(default_mode=2, allow_ndi=False, allow_images=True, show_recalibrate=False)
    if sel is None:
        print("Cancelled.")
        raise SystemExit

    if sel["mode"] == 1:
        frame = capture_frame_from_live_camera(
            camera_index=sel["camera_index"],
            width=1920,
            height=1080,
            fps=30,
            warmup_frames=10
        )
    else:
        frame = read_frame_from_image_or_video(sel["video_path"])

    if frame is None:
        raise RuntimeError("Could not read or capture a frame. Check camera index / image path.")

    if RESIZE_TO_1920x1080:
        frame = crop_resize_to_1920x1080(frame)

    SRC = click_src_points(frame)

    if SRC is None:
        print("Cancelled.")
        raise SystemExit

    print("\nCopy this SRC into your backend file:\n")
    print("SRC = [")
    for p in SRC:
        print(f"    [{float(p[0])}, {float(p[1])}],")
    print("]")
    print(f'COURT_TYPE = "{COURT_TYPE}"\n')

    save_src(SRC, frame.shape)  # 同時更新 src_points.json，main 之後可以直接讀
    calib = CourtCalibrator(SRC, court=COURT_TYPE, debug=True)

    topdown = calib.warp_frame_topdown(frame)
    topdown_vis = calib.draw_court_overlay(topdown)

    cv2.namedWindow("TOPDOWN DEBUG", cv2.WINDOW_NORMAL)
    cv2.imshow("TOPDOWN DEBUG", topdown_vis)

    frame_vis = calib.draw_court_on_frame(frame)
    cv2.namedWindow("FRAME OVERLAY", cv2.WINDOW_NORMAL)
    cv2.imshow("FRAME OVERLAY", frame_vis)

    print(f"Showing TOPDOWN DEBUG window (whole half court, VIEW_FROM={calib.view_from}).")
    print("線條顏色：青=邊線/底線，洋紅=半場線/中圈，紅=禁區/罰球圈，綠=三分線，橘=籃框")
    print("FRAME OVERLAY 視窗會把這些線投回原始畫面，應該要和真實球場線重合。")
    print("Press any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
