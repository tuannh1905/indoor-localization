"""
CÔNG CỤ THU THẬP & ĐÁNH GIÁ DỮ LIỆU 6 ZONE (MẶC ĐỊNH 150 KHUNG / ZONE ≈ 60 GIÂY @ 400ms)

Bố cục 6 Zone (`config.ZONE6_RECTS`):
  • Z0: Phòng chính — Trên-Trái (gần A3)        (0.81, 0.82)
  • Z1: Phòng chính — Trên-Phải (cạnh Tủ)       (2.42, 0.82)
  • Z2: Phòng chính — Dưới-Trái (gần A2)        (0.81, 2.46)
  • Z3: Phòng chính — Dưới-Phải (lối hành lang) (2.42, 2.46)
  • Z4: Hành lang Bếp & Cửa ra vào (gần A1)     (4.28, 2.36)
  • Z5: Phòng tắm / WC                          (4.45, 1.05)

Các chế độ:
  [1] Thu mới toàn bộ 6 Zone (mặc định 150 khung ~ 60 giây / Zone @ 400ms) -> `data/rf_6zones.csv`
  [2] Đo cập nhật lại lẻ 1–2 Zone (vd `3` hoặc `1,3`) vào `data/rf_6zones.csv`
  [3] Xem báo cáo sức khỏe RF & benchmark `Zone6MLLocalizer` / `Zone6HMMLocalizer` từ `data/rf_6zones.csv`
  [4] Xem tín hiệu trực tiếp từng giây (`cur / med / σ / cnt / null%`) (Live Monitor)
  [5] Ghi bài đi bộ thực tế -> `data/walk_6zones.csv`
"""

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import os
import sys
import threading
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_hmm import (
    DEFAULT_6Z_CSV,
    Zone6HMMLocalizer,
)
from core.zone6_ml import Zone6MLLocalizer


NATURAL_6Z_ORDER = [0, 1, 3, 2, 4, 5]
WALK_6Z_LOOP = [0, 1, 3, 4, 5, 4, 3, 2, 0]
DEFAULT_WALK_6Z_CSV = os.path.join(os.path.dirname(DEFAULT_6Z_CSV), "walk_6zones.csv")


def _beep(freq=900, dur_ms=120):
    try:
        import winsound
        winsound.Beep(int(freq), int(dur_ms))
    except Exception:
        pass


class MQTTTagCollector:
    """Lắng nghe trực tiếp topic `ips/tag/rssi` (2.5 Hz @ 400ms) để thu mẫu và theo dõi live."""

    def __init__(self, window_size=20):
        self.lock = threading.Lock()
        self.connected = False
        self.total_pkts = 0
        self.last_pkt_ts = 0.0
        self.latest = {aid: np.nan for aid in config.ANCHOR_IDS}
        self.recent = deque(maxlen=window_size)

        self._recording = False
        self._target_n = 200
        self._rec_rows = []
        self._done_ev = threading.Event()
        self.client = None

    def start(self):
        cb_api = getattr(mqtt, "CallbackAPIVersion", None)
        cid = f"IPS_Zone6Col_{int(time.time()) % 10000}"
        if cb_api is not None:
            self.client = mqtt.Client(cb_api.VERSION2, client_id=cid)
        else:
            self.client = mqtt.Client(client_id=cid)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

        broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER
        self.client.connect(broker, config.MQTT_PORT, 60)
        self.client.loop_start()

        t0 = time.time()
        while not self.connected and (time.time() - t0) < 4.0:
            time.sleep(0.1)
        return self.connected

    def stop(self):
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        self.connected = True
        client.subscribe(config.MQTT_TAG_TOPIC)

    def _on_message(self, client, userdata, msg):
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return

        rssi_obj = data.get("rssi")
        if rssi_obj is None:
            rssi_obj = data.get("vector")
        if isinstance(rssi_obj, list):
            rssi_obj = {
                aid: (rssi_obj[i] if i < len(rssi_obj) else None)
                for i, aid in enumerate(config.ANCHOR_IDS)
            }
        elif not isinstance(rssi_obj, dict):
            return

        row = {"timestamp": round(time.time(), 3), "seq": data.get("seq", "")}
        rssi_max_obj = data.get("rssi_max") if isinstance(data.get("rssi_max"), dict) else {}
        rssi_iqr_obj = data.get("rssi_iqr") if isinstance(data.get("rssi_iqr"), dict) else {}
        counts_obj = data.get("counts") if isinstance(data.get("counts"), dict) else {}

        for aid in config.ANCHOR_IDS:
            v = rssi_obj.get(aid)
            try:
                fv = float(v) if v is not None else np.nan
            except (TypeError, ValueError):
                fv = np.nan
            row[aid] = fv if np.isfinite(fv) else np.nan

            mv = rssi_max_obj.get(aid)
            try:
                fmv = float(mv) if mv is not None else np.nan
            except (TypeError, ValueError):
                fmv = np.nan
            row[f"max_{aid}"] = fmv if np.isfinite(fmv) else np.nan

            iv = rssi_iqr_obj.get(aid)
            try:
                fiv = float(iv) if iv is not None else np.nan
            except (TypeError, ValueError):
                fiv = np.nan
            row[f"iqr_{aid}"] = fiv if np.isfinite(fiv) else np.nan

            cv = counts_obj.get(aid)
            try:
                fcv = int(cv) if cv is not None else -1
            except (TypeError, ValueError):
                fcv = -1
            row[f"cnt_{aid}"] = fcv

        with self.lock:
            self.total_pkts += 1
            self.last_pkt_ts = time.time()
            for aid in config.ANCHOR_IDS:
                self.latest[aid] = row[aid]
            self.recent.append(row)
            if self._recording:
                self._rec_rows.append(row)
                if len(self._rec_rows) >= self._target_n:
                    self._recording = False
                    self._done_ev.set()

    def wait_for_tag(self, timeout=8.0):
        t0 = time.time()
        while (time.time() - t0) < timeout:
            with self.lock:
                if self.total_pkts > 0 and (time.time() - self.last_pkt_ts) < 2.0:
                    return True
            time.sleep(0.15)
        return False

    def check_all_anchors_online(self, wait_sec=2.0):
        """Kiểm tra nhanh trong 2 giây xem cả 3 Anchor A1, A2, A3 có đang phát ổn định không."""
        time.sleep(wait_sec)
        with self.lock:
            recent = list(self.recent)
        missing = []
        status_parts = []
        for aid in config.ANCHOR_IDS:
            valid = [r[aid] for r in recent if np.isfinite(r[aid])]
            if valid:
                status_parts.append(f"{aid}: OK ({np.median(valid):.1f} dBm)")
            else:
                status_parts.append(f"{aid}: NULL!")
                missing.append(aid)
        print("[Pre-check 3 Anchor] " + " | ".join(status_parts))
        return missing

    def start_continuous_record(self):
        with self.lock:
            self._rec_rows = []
            self._target_n = 100000
            self._done_ev.clear()
            self._recording = True

    def pop_recorded_rows(self):
        with self.lock:
            rows = list(self._rec_rows)
            self._rec_rows = []
            return rows

    def stop_continuous_record(self):
        with self.lock:
            self._recording = False
            rows = list(self._rec_rows)
            self._rec_rows = []
            return rows

    def capture_frames(self, n_frames=150):
        dt_nom = config.SAMPLE_WINDOW_MS / 1000.0
        timeout_sec = max(45.0, float(n_frames) * dt_nom * 1.8)
        with self.lock:
            self._rec_rows = []
            self._target_n = int(n_frames)
            self._done_ev.clear()
            self._recording = True

        _beep(950, 110)
        t0 = time.time()
        while not self._done_ev.wait(timeout=0.35):
            with self.lock:
                cur = len(self._rec_rows)
                lat = dict(self.latest)
            elapsed = time.time() - t0
            pct = 100.0 * cur / max(1, n_frames)
            bar_w = 22
            filled = int(round(bar_w * cur / max(1, n_frames)))
            bar = "#" * filled + "-" * (bar_w - filled)
            eta = ((n_frames - cur) * (elapsed / cur)) if cur >= 5 else (n_frames * dt_nom)
            r_str = " ".join(
                f"{aid}:{lat[aid]:5.1f}" if np.isfinite(lat[aid]) else f"{aid}: NULL"
                for aid in config.ANCHOR_IDS
            )
            print(
                f"\r  [{bar}] {cur:3d}/{n_frames} ({pct:4.0f}%) | còn ~{eta:4.0f}s | {r_str}   ",
                end="",
                flush=True,
            )
            if elapsed >= timeout_sec:
                with self.lock:
                    self._recording = False
                break
        print()
        _beep(1350, 160)
        with self.lock:
            return list(self._rec_rows)


def run_live_monitor(collector: MQTTTagCollector):
    print("\n=== XEM TÍN HIỆU THÔ TRỰC TIẾP (Nhấn Ctrl+C để dừng) ===")
    for aid, info in config.ANCHORS.items():
        print(f"  • {aid}: {info['pos']} — {info['name']}")
    print("\nTime     | Pkts |      A1 (cur / med / σ / cnt / null)      |      A2 (cur / med / σ / cnt / null)      |      A3 (cur / med / σ / cnt / null)")
    print("-" * 150)
    try:
        while True:
            time.sleep(1.0)
            with collector.lock:
                pkts = collector.total_pkts
                recent = list(collector.recent)
                latest = dict(collector.latest)
            now_s = datetime.now().strftime("%H:%M:%S")
            parts = []
            for aid in config.ANCHOR_IDS:
                cur = latest[aid]
                cur_s = f"{cur:5.1f}" if np.isfinite(cur) else " NULL"
                if recent:
                    all_v = [r[aid] for r in recent]
                    valid = [x for x in all_v if np.isfinite(x)]
                    null_pct = 100.0 * (len(all_v) - len(valid)) / len(all_v)
                    med_s = f"{float(np.median(valid)):5.1f}" if valid else "  -- "
                    std_s = f"{float(np.std(valid)):4.1f}" if valid else " -- "
                    cnts = [r.get(f"cnt_{aid}", -1) for r in recent if r.get(f"cnt_{aid}", -1) >= 0]
                    cnt_s = f"{float(np.mean(cnts)):4.1f}" if cnts else " -- "
                else:
                    med_s, std_s, cnt_s, null_pct = "  -- ", " -- ", " -- ", 100.0
                parts.append(f"{cur_s} / {med_s} / σ={std_s} / c={cnt_s} / {null_pct:3.0f}%")
            print(f"{now_s} | {pkts:4d} | " + " | ".join(parts), flush=True)
    except KeyboardInterrupt:
        print("\nĐã dừng Live Monitor.")


def analyze_6zones_csv(csv_path=DEFAULT_6Z_CSV):
    if not os.path.exists(csv_path):
        print(f"[Lỗi] Không tìm thấy file: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    aids = list(config.ANCHOR_IDS)
    zids = sorted(df["zone_id"].dropna().astype(int).unique().tolist())
    has_max = all(
        f"rssi_max_{aid}" in df.columns
        and pd.to_numeric(df[f"rssi_max_{aid}"], errors="coerce").notna().any()
        for aid in aids
    )
    prefix = "rssi_max_" if has_max else "rssi_"
    src_label = "rssi_max on-chip" if has_max else "rssi"

    print(f"\n====================== BÁO CÁO 6 ZONE ({os.path.basename(csv_path)}, tổng {len(df)} mẫu | {src_label}) ======================")
    print("  Zone |  N  |   A1 (med ± std, null%)  |   A2 (med ± std, null%)  |   A3 (med ± std, null%)  | Khu vực")
    print("  -----+-----+--------------------------+--------------------------+--------------------------+---------------------------------")

    meds = {}
    for z in zids:
        sub = df[df["zone_id"] == z]
        meds[z] = np.full(len(aids), np.nan, dtype=float)
        cells = []
        for k, aid in enumerate(aids):
            s = pd.to_numeric(sub[f"{prefix}{aid}"], errors="coerce")
            null_pct = 100.0 * float(s.isna().mean())
            valid = s.dropna().to_numpy(dtype=float)
            if len(valid) > 0:
                m = float(np.median(valid))
                sd = float(np.std(valid))
                meds[z][k] = m
                cells.append(f"{m:5.1f} ± {sd:4.1f} ({null_pct:3.0f}%)")
            else:
                cells.append(f" NULL       ({null_pct:3.0f}%)")
        name = config.ZONE6_RECTS[z]["name"] if z in config.ZONE6_RECTS else f"Zone {z}"
        print(f"  Z{z}   | {len(sub):3d} | " + " | ".join(cells) + f" | {name}")

    print(f"\n1) MA TRẬN PHÂN TÁCH SÓNG 6×6 trên `{src_label}` (dB — mục tiêu >= 6.0 dB giữa mọi cặp):")
    print("       " + " ".join([f"   Z{z}  " for z in zids]))
    min_pair = (float("inf"), -1, -1)
    for za in zids:
        row_s = []
        for zb in zids:
            if za == zb:
                row_s.append("   --  ")
            elif np.all(np.isfinite(meds[za])) and np.all(np.isfinite(meds[zb])):
                d = float(np.linalg.norm(meds[za] - meds[zb]))
                if za < zb and d < min_pair[0]:
                    min_pair = (d, za, zb)
                mark = "!" if d < 6.0 else " "
                row_s.append(f"{d:5.1f}{mark} ")
            else:
                row_s.append("   ??  ")
        print(f"  Z{za} | " + " ".join(row_s))

    if min_pair[1] >= 0:
        tag = "TỐT (>= 6 dB)" if min_pair[0] >= 6.0 else "HƠI GẦN (< 6 dB)"
        print(f"  >> Cặp gần sóng nhất: Z{min_pair[1]} <-> Z{min_pair[2]} = {min_pair[0]:.2f} dB [{tag}]")

    # Đánh giá 5-Fold Contiguous Block CV (không rò rỉ dữ liệu thời gian)
    if len(zids) == config.NUM_ZONES_6:
        cm_ml = np.zeros((config.NUM_ZONES_6, config.NUM_ZONES_6), dtype=int)
        cm_fp = np.zeros((config.NUM_ZONES_6, config.NUM_ZONES_6), dtype=int)
        win_used = 5 if has_max else 7
        tmp_csv = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "_tmp_eval_tr.csv")
        try:
            for fold in range(5):
                tr_parts, te_r, te_m = [], {}, {}
                for z in range(config.NUM_ZONES_6):
                    sub = df[df["zone_id"] == z].reset_index(drop=True)
                    step = max(5, len(sub) // 5)
                    a, b = fold * step, (fold + 1) * step if fold < 4 else len(sub)
                    tr_parts.append(pd.concat([sub.iloc[:a], sub.iloc[b:]], ignore_index=True))
                    te_r[z] = sub.iloc[a:b][[f"rssi_{aid}" for aid in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                    te_m[z] = (
                        sub.iloc[a:b][[f"rssi_max_{aid}" for aid in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                        if has_max
                        else None
                    )
                pd.concat(tr_parts, ignore_index=True).to_csv(tmp_csv, index=False)
                ml_loc = Zone6MLLocalizer.from_csv(tmp_csv, walk_csv_path=None)
                fp_loc = Zone6HMMLocalizer.from_csv(tmp_csv, mode="fingerprint")
                win_used = ml_loc.window
                for z in range(config.NUM_ZONES_6):
                    for o in ml_loc.predict_sequence(te_r[z], reset_state=True, max_sequence=te_m[z]):
                        cm_ml[z, o["zone_id"]] += 1
                    for o in fp_loc.predict_sequence(te_r[z], reset_state=True, max_sequence=te_m[z]):
                        cm_fp[z, o["zone_id"]] += 1
        finally:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)

        print(f"\n2) BENCHMARK ĐỘC LẬP 5-FOLD BLOCK CV (không rò rỉ thời gian | W={win_used}):")
        for label, cm in [("ml (Ens14F)", cm_ml), ("fingerprint", cm_fp)]:
            acc = 100.0 * float(np.trace(cm)) / max(1, int(np.sum(cm)))
            per_z = [f"Z{z}:{100.0 * cm[z, z] / max(1, int(cm[z].sum())):3.0f}%" for z in range(config.NUM_ZONES_6)]
            print(f"  • {label:11s} | Accuracy = {acc:5.1f}% | " + " ".join(per_z))


def _row_to_record(r, cx, cy, zid):
    rec = {
        "rssi_A1": "" if not np.isfinite(r["A1"]) else round(float(r["A1"]), 1),
        "rssi_A2": "" if not np.isfinite(r["A2"]) else round(float(r["A2"]), 1),
        "rssi_A3": "" if not np.isfinite(r["A3"]) else round(float(r["A3"]), 1),
        "rssi_max_A1": "" if not np.isfinite(r.get("max_A1", np.nan)) else round(float(r["max_A1"]), 1),
        "rssi_max_A2": "" if not np.isfinite(r.get("max_A2", np.nan)) else round(float(r["max_A2"]), 1),
        "rssi_max_A3": "" if not np.isfinite(r.get("max_A3", np.nan)) else round(float(r["max_A3"]), 1),
        "rssi_iqr_A1": "" if not np.isfinite(r.get("iqr_A1", np.nan)) else round(float(r["iqr_A1"]), 1),
        "rssi_iqr_A2": "" if not np.isfinite(r.get("iqr_A2", np.nan)) else round(float(r["iqr_A2"]), 1),
        "rssi_iqr_A3": "" if not np.isfinite(r.get("iqr_A3", np.nan)) else round(float(r["iqr_A3"]), 1),
        "cnt_A1": "" if r.get("cnt_A1", -1) < 0 else int(r["cnt_A1"]),
        "cnt_A2": "" if r.get("cnt_A2", -1) < 0 else int(r["cnt_A2"]),
        "cnt_A3": "" if r.get("cnt_A3", -1) < 0 else int(r["cnt_A3"]),
        "x": cx,
        "y": cy,
        "zone_id": zid,
        "seq": r["seq"],
        "timestamp": r["timestamp"],
    }
    return rec


def capture_zone_list(collector: MQTTTagCollector, zone_ids, n_frames=150):
    records = []
    est_sec = int(round(n_frames * config.SAMPLE_WINDOW_MS / 1000.0))
    for zid in zone_ids:
        cx, cy = config.ZONE6_CENTERS[zid]
        info = config.ZONE6_RECTS[zid]
        while True:
            print(f"\n>>> Z{zid} — {info['name']} | tâm ({cx:.2f}, {cy:.2f}) m")
            print(f"    Hướng dẫn: {info['guide']}")
            print(f"    Số mẫu: {n_frames} khung (~{est_sec} giây). Đứng/di chuyển nhẹ quanh ô Zone rồi nhấn Enter.")
            cmd = input("    Nhấn [Enter] để bắt đầu thu (gõ 's' để bỏ qua): ").strip().lower()
            if cmd == "s":
                break
            rows = collector.capture_frames(n_frames=n_frames)
            parts = []
            for aid in config.ANCHOR_IDS:
                vals = [r[aid] for r in rows if np.isfinite(r[aid])]
                null_pct = 100.0 * (len(rows) - len(vals)) / max(1, len(rows))
                cnts = [r.get(f"cnt_{aid}", -1) for r in rows if r.get(f"cnt_{aid}", -1) >= 0]
                cnt_s = f", c={np.mean(cnts):.1f}" if cnts else ""
                if vals:
                    m3 = pd.Series(vals).rolling(3, min_periods=1).median().to_numpy()
                    parts.append(f"{aid}={np.median(vals):.1f}±{np.std(m3):.1f} (null {null_pct:.0f}%{cnt_s})")
                else:
                    parts.append(f"{aid}=NULL")
            print(f"    Thu được {len(rows)} khung (Med3 std): " + " | ".join(parts))
            retry = input("    Nhấn [Enter] để lưu, gõ 'r' để đo lại Zone này: ").strip().lower()
            if retry != "r":
                for r in rows:
                    records.append(_row_to_record(r, cx, cy, zid))
                break
    return records


def save_records(records, out_csv, merge_existing=False):
    fieldnames = [
        "rssi_A1", "rssi_A2", "rssi_A3",
        "rssi_max_A1", "rssi_max_A2", "rssi_max_A3",
        "rssi_iqr_A1", "rssi_iqr_A2", "rssi_iqr_A3",
        "cnt_A1", "cnt_A2", "cnt_A3",
        "x", "y", "zone_id", "seq", "timestamp",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    if merge_existing and os.path.exists(out_csv):
        old_df = pd.read_csv(out_csv)
        new_zids = {int(r["zone_id"]) for r in records}
        kept_df = old_df[~old_df["zone_id"].isin(new_zids)]
        new_df = pd.DataFrame(records, columns=fieldnames)
        merged = pd.concat([kept_df, new_df], ignore_index=True)
        for col in fieldnames:
            if col not in merged.columns:
                merged[col] = ""
        merged = merged[fieldnames].sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
        merged.to_csv(out_csv, index=False)
        print(f"\n[OK] Đã cập nhật Zone {sorted(new_zids)} vào {out_csv} (tổng {len(merged)} mẫu).")
    else:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        print(f"\n[OK] Đã lưu {len(records)} mẫu vào: {out_csv}")


def analyze_walk_csv(walk_csv=DEFAULT_WALK_6Z_CSV, ref_csv=DEFAULT_6Z_CSV):
    """Chẩn đoán bài đi bộ thực tế: so sánh RSSI lúc đi bộ với mẫu chuẩn & in ma trận nhầm lẫn."""
    if not os.path.exists(walk_csv):
        print(f"[Lỗi] Không tìm thấy file đi bộ: {walk_csv}")
        return
    df_w = pd.read_csv(walk_csv)
    aids = list(config.ANCHOR_IDS)
    hmm_loc = Zone6HMMLocalizer.from_csv(ref_csv, mode="fingerprint")
    ml_loc = Zone6MLLocalizer.from_csv(ref_csv, walk_csv_path=None)
    ref_prof = hmm_loc.active_profiles

    seq = df_w[[f"rssi_{a}" for a in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    max_seq = (
        df_w[[f"rssi_max_{a}" for a in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if all(f"rssi_max_{a}" in df_w.columns for a in aids)
        else None
    )
    gt_z = df_w["zone_id"].to_numpy(dtype=int)
    outs_ml = ml_loc.predict_sequence(seq, reset_state=True, max_sequence=max_seq)
    outs_fp = hmm_loc.predict_sequence(seq, reset_state=True, max_sequence=max_seq)
    pred_z = np.asarray([o["zone_id"] for o in outs_ml], dtype=int)
    pred_fp = np.asarray([o["zone_id"] for o in outs_fp], dtype=int)

    acc_ml = 100.0 * float(np.mean(pred_z == gt_z))
    acc_fp = 100.0 * float(np.mean(pred_fp == gt_z))
    print(f"\n================ CHẨN ĐOÁN ĐI BỘ THỰC TẾ ({os.path.basename(walk_csv)}, {len(df_w)} khung) ================")
    print(f"  Độ chính xác (chỉ học tập tĩnh): ML ExtraTrees = {acc_ml:.1f}%  |  Fingerprint = {acc_fp:.1f}%\n")
    print("  Zone | Khung | Đúng  | Trung vị LÚC ĐI (A1, A2, A3) | Trung vị MẪU CHUẨN          | Lệch (Đi - Mẫu)")
    print("  -----+-------+-------+------------------------------+-----------------------------+----------------------")
    for z in range(config.NUM_ZONES_6):
        mask = gt_z == z
        if not np.any(mask):
            continue
        sub = df_w[mask]
        z_acc = 100.0 * float(np.mean(pred_z[mask] == z))
        w_med = [float(pd.to_numeric(sub[f"rssi_{a}"], errors="coerce").dropna().median()) for a in aids]
        r_med = [float(ref_prof[z, k]) for k in range(len(aids))]
        diff = [w_med[k] - r_med[k] for k in range(len(aids))]
        print(
            f"  Z{z}   | {int(np.sum(mask)):5d} | {z_acc:4.0f}% | "
            f"[{w_med[0]:5.1f}, {w_med[1]:5.1f}, {w_med[2]:5.1f}]       | "
            f"[{r_med[0]:5.1f}, {r_med[1]:5.1f}, {r_med[2]:5.1f}]      | "
            f"[{diff[0]:+5.1f}, {diff[1]:+5.1f}, {diff[2]:+5.1f}] dB"
        )

    cm = np.zeros((6, 6), dtype=int)
    for t_z, p_z in zip(gt_z, pred_z):
        if 0 <= t_z < 6 and 0 <= p_z < 6:
            cm[t_z, p_z] += 1
    print("\n  Ma trận nhầm lẫn lúc đi bộ (Hàng = Thật, Cột = Dự đoán):")
    print("    Thật\\Đoán |   Z0   Z1   Z2   Z3   Z4   Z5")
    for i in range(6):
        if cm[i].sum() > 0:
            print(f"       Z{i}     | " + " ".join([f"{cm[i, j]:4d}" for j in range(6)]))


def record_walk_test(collector: MQTTTagCollector, out_csv=DEFAULT_WALK_6Z_CSV):
    print("\n=== GHI BÀI ĐI BỘ THỰC TẾ 6 ZONE (Z0 -> Z1 -> Z3 -> Z4 -> Z5 -> Z4 -> Z3 -> Z2 -> Z0) ===")
    print("Hướng dẫn: Đi chậm tự nhiên qua từng Zone. MỖI KHI BƯỚC VÀO ZONE MỚI, nhấn [Enter].\n")
    input("Đứng sẵn tại Z0 (Trên-Trái), nhấn [Enter] để BẮT ĐẦU ghi lộ trình...")

    collector.start_continuous_record()
    _beep(950, 120)
    all_rows = []
    try:
        for step_idx, zid in enumerate(WALK_6Z_LOOP):
            nxt_s = (
                f"Z{WALK_6Z_LOOP[step_idx + 1]} ({config.ZONE6_RECTS[WALK_6Z_LOOP[step_idx + 1]]['name']})"
                if step_idx + 1 < len(WALK_6Z_LOOP)
                else "KẾT THÚC"
            )
            input(f"  [{step_idx + 1}/{len(WALK_6Z_LOOP)}] Đang ở Z{zid} ({config.ZONE6_RECTS[zid]['name']}) — đi tới {nxt_s} rồi nhấn [Enter]: ")
            chunk = collector.pop_recorded_rows()
            _beep(1250, 90)
            cx, cy = config.ZONE6_CENTERS[zid]
            for r in chunk:
                all_rows.append(_row_to_record(r, cx, cy, zid))
            print(f"      -> Đã ghi {len(chunk)} khung cho Z{zid}")
    finally:
        collector.stop_continuous_record()

    if not all_rows:
        print("[Hủy] Không có khung nào được ghi.")
        return
    save_records(all_rows, out_csv, merge_existing=False)
    analyze_walk_csv(out_csv)


def main():
    parser = argparse.ArgumentParser(description="Thu thập & đánh giá dữ liệu 6 Zone (mặc định 150 khung/Zone @ 400ms)")
    parser.add_argument("--analyze", type=str, default=None, help="Phân tích trực tiếp file CSV 6 Zone")
    parser.add_argument("--analyze-walk", type=str, default=None, help="Chẩn đoán file đi bộ walk_6zones.csv")
    parser.add_argument("--frames", type=int, default=150, help="Số khung mỗi Zone (mặc định 150 khung ~ 60 giây @ 400ms)")
    parser.add_argument("--out", type=str, default=DEFAULT_6Z_CSV, help="File CSV đầu ra")
    args = parser.parse_args()

    if args.analyze:
        analyze_6zones_csv(args.analyze)
        return
    if args.analyze_walk:
        analyze_walk_csv(args.analyze_walk, ref_csv=args.out)
        return

    est_sec = int(round(args.frames * config.SAMPLE_WINDOW_MS / 1000.0))
    print("=========================================================================")
    print(f"  THU DỮ LIỆU 6 ZONE ({args.frames} KHUNG / ZONE ≈ {est_sec}s @ {config.SAMPLE_WINDOW_MS}ms)         ")
    print("=========================================================================")
    print("  • Z0: Phòng chính Trên-Trái  |  Z1: Phòng chính Trên-Phải (cạnh Tủ)")
    print("  • Z2: Phòng chính Dưới-Trái  |  Z3: Phòng chính Dưới-Phải (lối hành lang)")
    print("  • Z4: Hành lang Bếp & Cửa    |  Z5: Phòng tắm / WC")
    print(f"\n  Mẹo: Khi thu {args.frames} khung/Zone (~{est_sec}s), hãy đi chậm vài bước nhỏ quanh vùng ô Zone đó")
    print("  để mẫu phủ đều cả diện tích ô thay vì đứng chết tại 1 điểm duy nhất!\n")
    print(f"  [1] Thu mới toàn bộ 6 Zone ({args.frames} khung/Zone) -> data/rf_6zones.csv")
    print("  [2] Đo cập nhật lại lẻ 1–2 Zone vào data/rf_6zones.csv")
    print("  [3] Xem báo cáo phân tích & benchmark data/rf_6zones.csv hiện có")
    print("  [4] Xem tín hiệu trực tiếp từng giây (Live Monitor: cur/med/σ/cnt/null%)")
    print("  [5] Ghi bài đi bộ thực tế (~30s) & chẩn đoán chính xác điểm sai -> data/walk_6zones.csv")
    choice = input("\nChọn chế độ [1/2/3/4/5, mặc định 1]: ").strip() or "1"

    if choice == "3":
        analyze_6zones_csv(args.out)
        return

    collector = MQTTTagCollector()
    if not collector.start():
        print("[Lỗi] Không kết nối được MQTT Broker (localhost:1883). Kiểm tra Mosquitto!")
        return
    print("[MQTT] Đã kết nối Broker. Đang chờ gói tin từ Tag ESP32-S3...")
    if not collector.wait_for_tag(timeout=8.0):
        print("[Lỗi] Chưa thấy gói tin trên `ips/tag/rssi`. Kiểm tra nguồn Tag / WiFi / Broker.")
        collector.stop()
        return

    try:
        if choice == "4":
            run_live_monitor(collector)
        else:
            missing = collector.check_all_anchors_online(wait_sec=2.0)
            if missing:
                print(f"[CẢNH BÁO NGHIÊM TRỌNG] Các Anchor sau đang bị NULL/OFFLINE: {missing}!")
                ans = input("  Bạn có chắc vẫn muốn tiếp tục? (gõ 'y' để tiếp tục, Enter để dừng kiểm tra phần cứng): ").strip().lower()
                if ans != "y":
                    return

            if choice == "5":
                record_walk_test(collector, DEFAULT_WALK_6Z_CSV)
            elif choice == "2":
                raw = input("Nhập danh sách Zone cần đo lại (0..5, cách nhau dấu phẩy, vd `3` hoặc `1,3`): ").strip()
                zlist = [int(tok.strip()) for tok in raw.split(",") if tok.strip().isdigit() and 0 <= int(tok.strip()) < 6]
                if not zlist:
                    print("[Hủy] Danh sách Zone không hợp lệ.")
                    return
                recs = capture_zone_list(collector, zlist, n_frames=args.frames)
                if recs:
                    save_records(recs, args.out, merge_existing=True)
                    analyze_6zones_csv(args.out)
            else:
                recs = capture_zone_list(collector, NATURAL_6Z_ORDER, n_frames=args.frames)
                if recs:
                    save_records(recs, args.out, merge_existing=False)
                    analyze_6zones_csv(args.out)
    finally:
        collector.stop()


if __name__ == "__main__":
    main()
