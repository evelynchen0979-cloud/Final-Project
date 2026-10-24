import cv2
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


class CourtCalibrator:
    """
    Provide SRC points in PIXELS on the camera frame (the PAINT / 禁區 corners),
    in THIS ORDER:
        BL = 底線(baseline)這一側的左角
        BR = 底線這一側的右角
        TR = 罰球線這一側的右角
        TL = 罰球線這一側的左角
    ("左/右" 以你在俯視圖裡面向球場中線的方向為準，
     也就是 BL 在俯視圖左下、TR 在俯視圖右上。)

    Then call:
        x01, y01 = calib.map_pixel_to_topdown(cx, cy, clamp=False)

    Output:
        x01, y01 normalized over the WHOLE HALF COURT, in [0..1]
        (0,0) = 半場底線左角, (1,1) = 半場中線右角
        禁區四個點之外的地方是由 homography 外推出來的，離禁區越遠誤差越大。
    """

    def __init__(self, src_pts, court="FIBA", px_per_m=60, debug=False):
        if src_pts is None or len(src_pts) != 4:
            raise ValueError("src_pts must be 4 points: [BL, BR, TR, TL]")

        cfg = COURT_PRESETS[court] if isinstance(court, str) else dict(court)
        self.cfg = cfg
        self.ppm = float(px_per_m)
        self.debug = bool(debug)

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
        return [xm * self.ppm, self.canvas_h - ym * self.ppm]

    # ------------------------------------------------------------------
    def _warp_point(self, x, y):
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        w = cv2.perspectiveTransform(pt, self.H_mat)
        return float(w[0, 0, 0]), float(w[0, 0, 1])

    def map_pixel_to_meters(self, x, y):
        """回傳 (x_m, y_m)：離底線左角的橫向 / 縱向距離（公尺）。"""
        X, Y = self._warp_point(x, y)
        return X / self.ppm, (self.canvas_h - Y) / self.ppm

    def map_pixel_to_topdown(self, x, y, clamp=True):
        X, Y = self._warp_point(x, y)

        x01 = X / self.canvas_w
        y01 = 1.0 - (Y / self.canvas_h)

        if clamp:
            x01 = float(np.clip(x01, 0.0, 1.0))
            y01 = float(np.clip(y01, 0.0, 1.0))
        return float(x01), float(y01)

    def map_pixel_to_topdown_debug(self, x, y, clamp=True, tag=""):
        X, Y = self._warp_point(x, y)
        x01 = X / self.canvas_w
        y01 = 1.0 - (Y / self.canvas_h)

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
        """
        img = frame.copy()
        Hinv = np.linalg.inv(self.H_mat)
        for name, (pts, color) in self.court_lines_m().items():
            canvas = np.array([self._m2px(x, y) for x, y in pts], dtype=np.float32)
            orig = cv2.perspectiveTransform(canvas.reshape(-1, 1, 2), Hinv)
            orig = np.clip(orig, -20000, 20000)
            cv2.polylines(img, [np.round(orig).astype(np.int32)],
                          False, color, thickness, cv2.LINE_AA)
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


def read_frame_from_image_or_video(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return None

    print("Loaded frame resolution:", frame.shape[1], "x", frame.shape[0])
    return frame


# ============================ RUN DIRECTLY ============================
if __name__ == "__main__":

    USE_LIVE_CAMERA = False
    LIVE_CAMERA_INDEX = 0

    VIDEO_PATH = r"" #填寫路徑
    RESIZE_TO_1920x1080 = True

    # 球場規格："FIBA" / "NBA" / "CUSTOM"（CUSTOM 請改 COURT_PRESETS 內的數值）
    COURT_TYPE = "FIBA"

    if USE_LIVE_CAMERA:
        frame = capture_frame_from_live_camera(
            camera_index=LIVE_CAMERA_INDEX,
            width=1920,
            height=1080,
            fps=30,
            warmup_frames=10
        )
    else:
        frame = read_frame_from_image_or_video(VIDEO_PATH)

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

    calib = CourtCalibrator(SRC, court=COURT_TYPE, debug=True)

    topdown = calib.warp_frame_topdown(frame)
    topdown_vis = calib.draw_court_overlay(topdown)

    cv2.namedWindow("TOPDOWN DEBUG", cv2.WINDOW_NORMAL)
    cv2.imshow("TOPDOWN DEBUG", topdown_vis)

    frame_vis = calib.draw_court_on_frame(frame)
    cv2.namedWindow("FRAME OVERLAY", cv2.WINDOW_NORMAL)
    cv2.imshow("FRAME OVERLAY", frame_vis)

    print("Showing TOPDOWN DEBUG window (whole half court).")
    print("線條顏色：青=邊線/底線，洋紅=半場線/中圈，紅=禁區/罰球圈，綠=三分線，橘=籃框")
    print("FRAME OVERLAY 視窗會把這些線投回原始畫面，應該要和真實球場線重合。")
    print("Press any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()