"""
highlight_clip.py  ——  依得分事件，從原始影片剪出精彩特輯 (合併成一支影片)

在 main 裡：分析時記錄得分事件，分析結束後呼叫 make_highlight_reel()。
也可以單獨用事件檔重剪 (不必重新分析)，方便測試不同的秒數：

    python highlight_clip.py highlights/xxx_events.json --pre 3 --post 2
"""
import argparse
import json
import os
from datetime import datetime

import cv2


def save_events(events, video_path, out_dir="highlights"):
    """把得分事件存成 JSON (方便之後調整秒數重剪)。回傳檔案路徑。"""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"{stem}_{stamp}_events.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"video": video_path, "events": events}, f, ensure_ascii=False, indent=2)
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


def make_highlight_reel(video_path, events, pre_sec=2.5, post_sec=2.5,
                        out_dir="highlights", out_path=None):
    """
    events: 每筆至少要有 "release_frame" (出手幀編號，0 起算)。
    每個得分剪出 [出手前 pre_sec 秒, 出手後 post_sec 秒]，重疊的會合併，最後輸出成一支影片 (無聲)。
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
    pre_f, post_f = int(round(pre_sec * fps)), int(round(post_sec * fps))

    segs = []
    for ev in events:
        rf = int(ev["release_frame"])
        s = max(0, rf - pre_f)
        e = rf + post_f
        if total > 0:
            e = min(e, total - 1)
        segs.append((s, e))
    merged = merge_segments(segs)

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

    print(f"[HIGHLIGHT] {len(events)} 個得分 -> {len(merged)} 段 | 前 {pre_sec}s / 後 {post_sec}s | fps={fps:.2f}")

    # 依序讀取影片 
    last_end = merged[-1][1]
    idx, seg_i, written = 0, 0, 0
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
    ap.add_argument("--video", default=None, help="覆蓋事件檔裡的影片路徑")
    a = ap.parse_args()
    with open(a.events_json, "r", encoding="utf-8") as f:
        d = json.load(f)
    make_highlight_reel(a.video or d["video"], d["events"], pre_sec=a.pre, post_sec=a.post,
                        out_dir=os.path.dirname(os.path.abspath(a.events_json)))
