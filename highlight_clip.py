"""
highlight_clip.py  ——  依得分事件，從原始影片 / 分析時的錄影檔剪出精彩特輯 (合併成一支影片)

在 main 裡：分析時記錄得分事件；NDI / 攝影機模式另外用 FrameRecorder 邊分析邊錄影。
分析結束後呼叫 make_highlight_reel()。也可以單獨用事件檔重剪 (不必重新分析)：

    python highlight_clip.py highlights/xxx_events.json --pre 3 --post 2
"""
#修改mode 1影片過急的狀況

import argparse
import bisect
import json
import os
import queue
import threading
import time
from datetime import datetime

import cv2


class FrameRecorder:
    """
    NDI / 攝影機模式沒有原始影片檔，所以分析時把每一幀同時錄成影片，結束後再從錄影檔剪特輯。
    寫檔在背景執行緒進行，不會卡住分析迴圈。每幀會記錄時間戳記，用來換算「真實的幾秒」。
    """

    def __init__(self, path, fps=30.0, max_queue=60):
        self.path = path
        self.fps = fps if fps and fps > 1 else 30.0
        self.frame_times = []
        self.started = False
        self.failed = False
        self._q = queue.Queue(maxsize=max_queue)
        self._thread = None
        self._writer = None
        self._size = None

    def _start(self, frame):
        h, w = frame.shape[:2]
        self._size = (w, h)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._size)
        if not self._writer.isOpened():
            print(f"[REC] 無法建立錄影檔：{self.path}")
            self.failed = True
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[REC] 開始錄影：{self.path} ({w}x{h})")

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            if (item.shape[1], item.shape[0]) != self._size:
                item = cv2.resize(item, self._size)
            self._writer.write(item)

    def push(self, frame, t=None):
        """錄一幀，回傳這一幀在錄影檔中的編號 (0 起算)；錄影失敗回傳 None。t 只用於測試。"""
        if self.failed:
            return None
        if not self.started:
            self.started = True
            self._start(frame)
            if self.failed:
                return None
        idx = len(self.frame_times)
        self.frame_times.append(time.perf_counter() if t is None else t)
        self._q.put(frame.copy())  # 佇列滿了會等待，不會掉幀 (編號才會和錄影檔一致)
        return idx

    def close(self):
        """結束錄影，回傳每幀時間戳記 (沒開始錄就回傳空 list)。"""
        if self._thread is not None:
            self._q.put(None)
            self._thread.join()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return list(self.frame_times)


def save_events(events, video_path, out_dir="highlights", frame_times=None):
    """把得分事件存成 JSON (方便之後調整秒數重剪)。回傳檔案路徑。"""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"{stem}_{stamp}_events.json")
    data = {"video": video_path, "events": events}
    if frame_times:
        data["frame_times"] = frame_times
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def merge_segments(segments):
    """把重疊 / 相連的 (start, end) 區間合併。"""
    merged = []
    for s, e in sorted(segments):
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]


def merge_time_segments(segments):
    """把重疊的 (開始秒, 結束秒) 區間合併。"""
    merged = []
    for s, e in sorted(segments):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]


def make_highlight_reel(video_path, events, pre_sec=2.5, post_sec=2.5,
                        out_dir="highlights", out_path=None, frame_times=None):
    """
    events: 每筆至少要有 "release_frame" (出手幀編號，0 起算)。
    每個得分剪出 [出手前 pre_sec 秒, 出手後 post_sec 秒]，重疊的會合併，最後輸出成一支影片 (無聲)。

    frame_times: 錄影檔 (NDI / 攝影機) 每幀被讀取的時間戳記。有提供時：
      - 「幾秒」依真實時間計算；
      - 因為分析迴圈每幀花的時間不固定 (投籃偵測時會變慢)，輸出影片會依時間戳記重新取樣成固定 fps
        (慢的地方重複畫面)，播放速度才會和真實一致，不會忽快忽慢。
    回傳輸出檔案路徑；沒有事件或失敗則回傳 None。
    """
    if not events:
        print("[HIGHLIGHT] 沒有得分事件，不產生特輯。")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[HIGHLIGHT] 無法開啟影片：{video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if out_path is None:
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(video_path))[0]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(out_dir, f"{stem}_highlights_{stamp}.mp4")

    ret, frame = cap.read()
    if not ret:
        print("[HIGHLIGHT] 讀不到影片畫面。")
        cap.release()
        return None
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print("[HIGHLIGHT] 無法建立輸出影片。")
        cap.release()
        return None

    written = 0

    if frame_times:
        # ---------- NDI / 攝影機：依時間戳記重新取樣成固定 fps ----------
        n = len(frame_times)
        duration = frame_times[-1] - frame_times[0]
        measured = (n - 1) / duration if n > 1 and duration > 0 else 0.0
        tsegs = []
        for ev in events:
            rf = min(max(int(ev["release_frame"]), 0), n - 1)
            rt = frame_times[rf]
            tsegs.append((rt - pre_sec, rt + post_sec))
        merged_t = merge_time_segments(tsegs)
        print(f"[HIGHLIGHT] {len(events)} 個得分 -> {len(merged_t)} 段 | 前 {pre_sec}s / 後 {post_sec}s | "
              f"輸出 {fps:.1f} fps (分析實測平均 {measured:.1f} fps)")

        state = {"idx": 0, "frame": frame}

        def advance(target):
            while state["idx"] < target:
                ok, f = cap.read()
                if not ok:
                    break
                state["frame"] = f
                state["idx"] += 1
            return state["frame"]

        for t0, t1 in merged_t:
            t0, t1 = max(t0, frame_times[0]), min(t1, frame_times[-1])
            if t1 < t0:
                continue
            k = 0
            while True:
                t = t0 + k / fps
                if t > t1:
                    break
                idx = min(max(bisect.bisect_right(frame_times, t) - 1, 0), n - 1)
                writer.write(advance(idx))
                written += 1
                k += 1
    else:
        # ---------- 影片檔：幀編號 / 原始 fps 即可 ----------
        pre_f, post_f = int(round(pre_sec * fps)), int(round(post_sec * fps))
        segs = []
        for ev in events:
            rf = int(ev["release_frame"])
            s_f = max(0, rf - pre_f)
            e_f = rf + post_f
            if total > 0:
                e_f = min(e_f, total - 1)
            segs.append((s_f, e_f))
        merged = merge_segments(segs)
        print(f"[HIGHLIGHT] {len(events)} 個得分 -> {len(merged)} 段 | 前 {pre_sec}s / 後 {post_sec}s | fps={fps:.2f}")

        # 依序讀取影片 
        last_end = merged[-1][1]
        idx, seg_i = 0, 0
        while True:
            while seg_i < len(merged) and idx > merged[seg_i][1]:
                seg_i += 1
            if seg_i < len(merged) and merged[seg_i][0] <= idx <= merged[seg_i][1]:
                writer.write(frame)
                written += 1
            idx += 1
            if idx > last_end:
                break
            ret, frame = cap.read()
            if not ret:
                break

    writer.release()
    cap.release()
    print(f"[HIGHLIGHT] 完成：{out_path} ({written} 幀 ≈ {written / fps:.1f} 秒)")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="用事件檔重新剪出精彩特輯")
    ap.add_argument("events_json")
    ap.add_argument("--pre", type=float, default=2.5, help="出手前幾秒")
    ap.add_argument("--post", type=float, default=2.5, help="出手後幾秒")
    ap.add_argument("--video", default=None, help="覆蓋事件檔裡的影片 / 錄影檔路徑")
    a = ap.parse_args()
    with open(a.events_json, "r", encoding="utf-8") as f:
        d = json.load(f)
    make_highlight_reel(a.video or d["video"], d["events"], pre_sec=a.pre, post_sec=a.post,
                        out_dir=os.path.dirname(os.path.abspath(a.events_json)),
                        frame_times=d.get("frame_times"))
