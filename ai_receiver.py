import socket
import threading
import json
import math
import logging
from typing import Optional, Callable, Dict, Any, Tuple

logger = logging.getLogger("bl.ai_receiver")


class AISocketReceiver:
    """接收 AI 視覺端 (127.0.0.1:8888) 傳送的資料，驗證站位並自動計分。"""

    # 座標比對時的容許半徑（球場歸一化比例，0.15 約等於 2.2 公尺內）
    POSITION_TOLERANCE = 0.15

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8888,
        get_engine: Optional[Callable[[], Any]] = None,
        strict_position: bool = True,
    ):
        self.host = host
        self.port = port
        self.get_engine = get_engine
        self.strict_position = strict_position
        self.server_socket: Optional[socket.socket] = None
        self.is_running = False
        self._accept_thread: Optional[threading.Thread] = None
        self._last_shot_state = "idle"

    def start(self) -> bool:
        if self.is_running:
            return True
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(5)
            self.is_running = True
        except Exception as e:
            logger.error(f"[AI Receiver] 無法綁定 {self.host}:{self.port} ({e})")
            return False

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        logger.info(f"[AI Receiver] 已啟動並監聽 {self.host}:{self.port}（站位驗證: {'開啟' if self.strict_position else '關閉'}）")
        return True

    def _recv_exact(self, sock: socket.socket, num_bytes: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < num_bytes:
            chunk = sock.recv(num_bytes - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _accept_loop(self) -> None:
        while self.is_running:
            try:
                if not self.server_socket:
                    break
                client_sock, _ = self.server_socket.accept()
                threading.Thread(target=self._handle_ai_packet, args=(client_sock,), daemon=True).start()
            except (socket.error, OSError):
                break

    def _handle_ai_packet(self, client_sock: socket.socket) -> None:
        try:
            header = self._recv_exact(client_sock, 4)
            if not header:
                return
            payload_len = int.from_bytes(header, byteorder="little")
            raw_body = self._recv_exact(client_sock, payload_len)
            if not raw_body:
                return
            data = json.loads(raw_body.decode("utf-8"))
            self._process_ai_result(data)
        except Exception:
            pass
        finally:
            try:
                client_sock.close()
            except Exception:
                pass

    def _map_ai_zone_to_game_level(self, shooter_role: str, shot_zone: str) -> Optional[int]:
        role = (shooter_role or "").lower()
        zone = (shot_zone or "").lower()
        if not zone or zone == "idle":
            return None
        if role == "kid":
            return 1 if "1" in zone else (2 if "2" in zone else None)
        else:
            return 2 if "1" in zone else (3 if "2" in zone else None)

    def _extract_station_spot_tag(self, station: Dict[str, Any]) -> Optional[str]:
        raw = " ".join([
            str(station.get("spot", "")),
            str(station.get("position_name", "")),
            str(station.get("label", "")),
            str(station.get("station_id", "")),
        ]).lower()

        if "left_corner" in raw or ("left" in raw and "corner" in raw) or "左底" in raw:
            return "left_corner"
        if "right_corner" in raw or ("right" in raw and "corner" in raw) or "右底" in raw:
            return "right_corner"
        if "left_wing" in raw or ("left" in raw and "wing" in raw) or "左45" in raw or "左翼" in raw:
            return "left_wing"
        if "right_wing" in raw or ("right" in raw and "wing" in raw) or "右45" in raw or "右翼" in raw:
            return "right_wing"
        if "center" in raw or "top" in raw or "弧頂" in raw or "中間" in raw:
            return "center"
        return None

    def _check_position_match(self, engine: Any, data: Dict[str, Any]) -> Tuple[bool, str]:
        if not self.strict_position:
            return True, "站位檢查已關閉"

        station = engine.get_current_station()
        if not station:
            return True, "無指定目標點位"

        target_name = station.get("position_name", station.get("station_id", "Unknown"))
        target_level = int(station.get("level", 1))

        ai_pos = data.get("shot_pos") or data.get("player_pos")
        ai_zone = str(data.get("shot_zone", "idle")).lower()
        ai_spot = str(data.get("shot_spot", "idle")).lower()
        ai_role = str(data.get("shooter_role") or data.get("player_role") or "adult").lower()

        # 1. 若點位有存歸一化座標 (x, y)，直接計算歐氏距離
        st_x = station.get("x") if station.get("x") is not None else station.get("norm_x")
        st_y = station.get("y") if station.get("y") is not None else station.get("norm_y")
        if st_x is not None and st_y is not None and isinstance(ai_pos, (list, tuple)) and len(ai_pos) >= 2:
            dist = math.hypot(float(ai_pos[0]) - float(st_x), float(ai_pos[1]) - float(st_y))
            if dist <= self.POSITION_TOLERANCE:
                return True, f"座標吻合 (目標={target_name}, 誤差={dist:.3f})"
            else:
                return False, f"座標不符 (目標={target_name} [{st_x:.2f},{st_y:.2f}], 實際=[{ai_pos[0]:.2f},{ai_pos[1]:.2f}], 誤差={dist:.3f})"

        # 2. 若點位無內建座標，改比對「距離等級 (Level)」與「方位 (Spot)」
        if ai_zone == "idle" or ai_spot == "idle":
            return False, f"AI 未回傳有效站位 (zone={ai_zone}, spot={ai_spot})"

        ai_mapped_level = self._map_ai_zone_to_game_level(ai_role, ai_zone)
        if ai_mapped_level is not None and ai_mapped_level != target_level:
            return False, f"距離等級不符 (目標=Level {target_level} [{target_name}], 實際={ai_role} {ai_zone} -> Level {ai_mapped_level})"

        target_spot_tag = self._extract_station_spot_tag(station)
        if target_spot_tag is not None and ai_spot != target_spot_tag:
            return False, f"方位不符 (目標={target_name} [{target_spot_tag}], 實際={ai_spot})"

        return True, f"區域吻合 (目標={target_name} L{target_level}, 實際={ai_role} {ai_zone} {ai_spot})"

    def _process_ai_result(self, data: Dict[str, Any]) -> None:
        shot_type = str(data.get("shot_type", "idle")).lower()
        shot_result = str(data.get("shot_result", "idle")).lower()

        if shot_type == "idle" or shot_result == "idle":
            self._last_shot_state = "idle"
            return

        if self._last_shot_state != "idle":
            return

        if shot_result in ("made", "score", "hit", "in", "goal"):
            mapped_result = "HIT"
        elif shot_result in ("missed", "miss", "out", "no_goal"):
            mapped_result = "MISS"
        else:
            return

        self._last_shot_state = mapped_result

        engine = self.get_engine() if self.get_engine else None
        if engine is None or engine.is_game_over:
            return

        # 檢查站位是否站在亮燈的指定點位上
        is_valid_pos, reason = self._check_position_match(engine, data)

        try:
            if not is_valid_pos:
                # 站錯位置出手：不管進不進，一律判 MISS（0分、計入出手1次、換下一位球員、並強制換下一個點位）
                logger.warning(f"[AI WRONG SPOT] 原始結果={mapped_result} -> 判為無效(MISS)並換點換人！原因: {reason}")
                engine.record_shot("MISS", force_next_point=True)
            else:
                logger.info(f"[AI SHOT VALID] 站位正確 ({reason}) -> 記錄 {mapped_result} ({shot_type})")
                engine.record_shot(mapped_result)
        except Exception as e:
            logger.warning(f"[AI Receiver] 自動計分失敗: {e}")

    def stop(self) -> None:
        self.is_running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass
            self.server_socket = None