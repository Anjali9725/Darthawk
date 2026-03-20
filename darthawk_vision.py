from ultralytics import YOLO
import cv2
import os
import numpy as np
from enum import Enum
import time


class LockingStrategy(Enum):
    CLOSEST = "closest"
    CENTER = "center"
    LARGEST = "largest"
    HIGHEST_CONFIDENCE = "confidence"
    TRACKING = "tracking"


class YOLOFaceDetectorRPi:
    # ── Configuration constants tuned for RPi 5 ──────────────────────
    CAPTURE_WIDTH = 640
    CAPTURE_HEIGHT = 480
    INFER_SIZE = 160          # YOLO input resolution (tiny = fast)
    MAX_FACES = 3             # hard cap on detections
    SKIP_FRAMES = 2           # run inference every Nth frame
    CONFIDENCE = 0.45         # slightly lower to compensate for tiny input
    KNOWN_FACE_WIDTH = 14.0   # cm
    FOCAL_LENGTH = 600        # calibrate for your lens
    IOA_THRESHOLD = 0.35      # IoU for target continuity
    LOST_FRAME_LIMIT = 20     # frames before releasing lock

    def __init__(self, model_name='yolov8n-face.pt',
                 strategy=LockingStrategy.CENTER):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, model_name)

        if not os.path.exists(model_path):
            print(f"Error: Model file '{model_name}' not found in {script_dir}")
            raise SystemExit(1)

        print(f"Loading model: {model_name}")
        self.model = YOLO(model_path)
        print("✓ Model loaded\n")

        self.lock_strategy = strategy
        self.locked_target = None
        self.tracking_frames = 0
        self._last_boxes = []       # reused on skip frames

    # ── Geometry helpers (no changes, just inlined types) ─────────────

    @staticmethod
    def _bbox(box):
        """Return (x1, y1, x2, y2) as plain floats."""
        return box.xyxy[0].tolist()

    @staticmethod
    def _center(x1, y1, x2, y2):
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    @staticmethod
    def _area(x1, y1, x2, y2):
        return (x2 - x1) * (y2 - y1)

    @staticmethod
    def _iou(b1, b2):
        x1_i = max(b1[0], b2[0])
        y1_i = max(b1[1], b2[1])
        x2_i = min(b1[2], b2[2])
        y2_i = min(b1[3], b2[3])
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        inter = (x2_i - x1_i) * (y2_i - y1_i)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0.0

    def _distance_cm(self, bbox_width):
        if bbox_width <= 0:
            return 9999.0
        return (self.KNOWN_FACE_WIDTH * self.FOCAL_LENGTH) / bbox_width

    # ── Target selection ──────────────────────────────────────────────

    def _score_box(self, box, frame_center):
        """Return a scalar score for one detection (higher = preferred)."""
        x1, y1, x2, y2 = self._bbox(box)
        strat = self.lock_strategy

        if strat == LockingStrategy.CLOSEST:
            return 1000.0 / max(self._distance_cm(x2 - x1), 0.1)

        if strat == LockingStrategy.CENTER:
            cx, cy = self._center(x1, y1, x2, y2)
            d = np.hypot(cx - frame_center[0], cy - frame_center[1])
            return 100.0 / max(d, 1.0)

        if strat == LockingStrategy.LARGEST:
            return self._area(x1, y1, x2, y2)

        if strat == LockingStrategy.HIGHEST_CONFIDENCE:
            return box.conf[0].item()

        # TRACKING – prefer box that overlaps current lock
        if self.locked_target is not None:
            return self._iou([x1, y1, x2, y2],
                             self.locked_target['bbox']) * 100
        # fallback to center
        cx, cy = self._center(x1, y1, x2, y2)
        d = np.hypot(cx - frame_center[0], cy - frame_center[1])
        return 100.0 / max(d, 1.0)

    def _select_target(self, boxes, frame_center):
        if len(boxes) == 0:
            return None
        best_idx = max(range(len(boxes)),
                       key=lambda i: self._score_box(boxes[i], frame_center))
        # for tracking mode, reject weak overlaps
        if (self.lock_strategy == LockingStrategy.TRACKING
                and self._score_box(boxes[best_idx], frame_center)
                < self.IOA_THRESHOLD * 100):
            return None
        return best_idx

    # ── Lock maintenance ──────────────────────────────────────────────

    def _update_lock(self, boxes, frame_center):
        if self.locked_target is not None:
            # try to keep existing lock via IoU match
            best_iou, best_idx = 0.0, None
            for i, box in enumerate(boxes):
                iou = self._iou(self._bbox(box), self.locked_target['bbox'])
                if iou > best_iou:
                    best_iou, best_idx = iou, i

            if best_idx is not None and best_iou > self.IOA_THRESHOLD:
                self.locked_target['bbox'] = self._bbox(boxes[best_idx])
                self.locked_target['idx'] = best_idx
                self.locked_target['lost'] = 0
                self.tracking_frames += 1
                return

            # target lost this frame
            self.locked_target['lost'] = self.locked_target.get('lost', 0) + 1
            if self.locked_target['lost'] > self.LOST_FRAME_LIMIT:
                print("⚠️  Target lost – UNLOCKING")
                self.locked_target = None
                self.tracking_frames = 0
            return

        # acquire new target
        idx = self._select_target(boxes, frame_center)
        if idx is not None:
            bb = self._bbox(boxes[idx])
            dist_m = self._distance_cm(bb[2] - bb[0]) / 100
            conf = boxes[idx].conf[0].item()
            self.locked_target = {
                'idx': idx, 'bbox': bb, 'lost': 0,
                'lock_time': time.monotonic()
            }
            self.tracking_frames = 1
            print(f"🎯 LOCKED ({self.lock_strategy.value}) "
                  f"dist={dist_m:.2f}m conf={conf:.2f}")

    # ── Drawing (minimal – every putText costs ~0.3 ms on Pi) ────────

    def _draw(self, frame, boxes, frame_center, fps):
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in self._bbox(box)]
            is_locked = (self.locked_target is not None
                         and idx == self.locked_target['idx'])

            color = (0, 0, 255) if is_locked else (0, 255, 0)
            thick = 2 if is_locked else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

            # single compact label
            dist_m = self._distance_cm(x2 - x1) / 100
            tag = "LOCK " if is_locked else ""
            label = f"{tag}{dist_m:.1f}m {box.conf[0].item():.0%}"
            cv2.putText(frame, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        cv2.LINE_AA)

        # HUD – two lines only
        status = "LOCKED" if self.locked_target else "---"
        cv2.putText(frame, f"{fps:.0f}fps  faces:{len(boxes)}  {status}",
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"strat:{self.lock_strategy.value}  q:quit u:unlock",
                    (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (180, 180, 180), 1, cv2.LINE_AA)

    # ── Camera init helpers ───────────────────────────────────────────

    @staticmethod
    def _try_picamera2(w, h):
        """Return a capture-function using picamera2 (preferred on Pi)."""
        try:
            from picamera2 import Picamera2          # noqa: F401
            cam = Picamera2()
            cfg = cam.create_preview_configuration(
                main={"size": (w, h), "format": "RGB888"})
            cam.configure(cfg)
            cam.start()
            print("✓ Using picamera2 (hardware-accelerated)\n")

            def grab():
                return True, cam.capture_array()

            def release():
                cam.stop()

            return grab, release
        except Exception:
            return None, None

    @staticmethod
    def _try_cv2(index, w, h):
        """Fallback to OpenCV VideoCapture (USB cam / v4l2)."""
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            return None, None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"✓ Using cv2.VideoCapture (index={index})\n")

        def grab():
            return cap.read()

        def release():
            cap.release()

        return grab, release

    # ── Main loop ─────────────────────────────────────────────────────

    def run(self, camera_index=0):
        W, H = self.CAPTURE_WIDTH, self.CAPTURE_HEIGHT

        grab, release = self._try_picamera2(W, H)
        if grab is None:
            grab, release = self._try_cv2(camera_index, W, H)
        if grab is None:
            print("Error: no camera available"); return

        frame_center = (W // 2, H // 2)
        frame_count = 0
        fps = 0.0
        t_prev = time.monotonic()

        print("╔════════════════════════════════════════════╗")
        print("║  YOLOv8 Face Detect – Raspberry Pi 5      ║")
        print("╠════════════════════════════════════════════╣")
        print(f"║  Resolution : {W}×{H}                     ║")
        print(f"║  YOLO imgsz : {self.INFER_SIZE}                        ║")
        print(f"║  Max faces  : {self.MAX_FACES}                          ║")
        print(f"║  Strategy   : {self.lock_strategy.value:<28s}║")
        print("║  Keys       : q = quit, u = unlock        ║")
        print("╚════════════════════════════════════════════╝\n")

        try:
            while True:
                ok, frame = grab()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)

                # ── Run YOLO only every Nth frame ─────────────────
                if frame_count % self.SKIP_FRAMES == 0:
                    results = self.model(
                        frame,
                        conf=self.CONFIDENCE,
                        imgsz=self.INFER_SIZE,
                        max_det=self.MAX_FACES,
                        verbose=False
                    )
                    self._last_boxes = results[0].boxes
                frame_count += 1

                boxes = self._last_boxes

                # ── Lock logic + drawing ──────���───────────────────
                self._update_lock(boxes, frame_center)
                self._draw(frame, boxes, frame_center, fps)

                cv2.imshow('FaceTrack', frame)

                # ── FPS counter (rolling) ─────────────────────────
                now = time.monotonic()
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
                t_prev = now

                # ── Keyboard (minimal) ────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('u'):
                    self.locked_target = None
                    self.tracking_frames = 0
                    print("🔓 UNLOCKED")

        except KeyboardInterrupt:
            pass
        finally:
            release()
            cv2.destroyAllWindows()
            print("\nStopped.")


# ── Entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    detector = YOLOFaceDetectorRPi(
        model_name='yolov8n-face.pt',
        strategy=LockingStrategy.CENTER       # change as needed
    )
    detector.run(camera_index=0)