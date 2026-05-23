import cv2
import zmq
import time
import json
import threading
import queue
import logging
import signal
import os
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Tuple
import copy


# =============================================================================
# IMX477 (Raspberry Pi HQ Camera) — V4L2 Yapılandırması
#
# CSI bağlantısı için gerekli kernel modülleri:
#   sudo modprobe v4l2_common
#   sudo modprobe bcm2835-v4l2          # Eski Pi OS / Raspbian
#   veya otomatik yüklenir (Bookworm'da)
#
# Kamera aygıtını bulmak için:
#   v4l2-ctl --list-devices
#   → genellikle /dev/video0
#
# Desteklenen formatları görmek için:
#   v4l2-ctl -d /dev/video0 --list-formats-ext
#
# IMX477 maksimum çözünürlük: 4056x3040 (ham modda)
# OpenCV ile pratik maksimum: 1920x1080 @ 30fps veya 1280x720 @ 60fps
# =============================================================================


@dataclass
class VideoConfig:
    # --- Aygıt ---
    camera_device: str = "/dev/video0"      # v4l2-ctl --list-devices ile doğrula
    camera_index: int = 0                   # OpenCV fallback için

    # --- Çözünürlük / FPS ---
    # IMX477 önerilen modlar:
    #   4056x3040 @ 10fps  → max çözünürlük
    #   1920x1080 @ 30fps  → Full HD
    #   1280x720  @ 60fps  → Yüksek hız
    frame_width: int = 1920
    frame_height: int = 1080
    fps: int = 30

    # --- ZMQ ---
    zmq_pub_addr: str = "tcp://127.0.0.1:10102"
    zmq_sub_addr: str = "tcp://127.0.0.1:10103"

    # --- Kayıt ---
    output_dir: str = "recordings"
    match_no: str = "1"
    team_name: str = "Antigravity"

    # --- Görsel ---
    lock_rect_color: Tuple[int, int, int] = (0, 0, 255)
    target_rect_color: Tuple[int, int, int] = (0, 255, 0)
    lock_rect_thickness: int = 2
    target_rect_thickness: int = 2
    font_scale: float = 0.6
    font_thickness: int = 1

    # --- Kuyruk ---
    frame_queue_size: int = 8
    buffer_size: int = 1                    # Düşük buffer → gecikmeyi azaltır

    # --- Codec ---
    preferred_fourcc: Tuple[str, ...] = ("mp4v", "XVID", "avc1")

    # ==========================================================================
    # IMX477 / V4L2 Kamera Parametreleri
    # ==========================================================================

    # MJPG: CSI kameralarda genellikle gerekmez (ham YUV aktarımı daha verimli)
    # Ancak yüksek çözünürlük + yüksek fps kombinasyonunda etkinleştirilebilir.
    use_mjpg: bool = False

    # Pozlama — IMX477 V4L2 üzerinden manuel kontrol
    # Birim: mikrosaniye (µs). Aralık: ~100 – 11,760,000 µs (sahneye göre)
    # Örnek değerler:
    #   Kapalı ortam iyi ışık → 5000–20000
    #   Parlak gün ışığı      → 500–2000
    #   Hareket dondurmak     → <2000
    auto_exposure: bool = False             # False → manuel (tavsiye edilen)
    exposure_us: int = 8000                 # Manuel pozlama süresi (µs)

    # Kazanç (ISO benzeri) — IMX477 analog gain: 1.0–22.0 arası
    # v4l2-ctl -d /dev/video0 --set-ctrl=analogue_gain=400
    analogue_gain: float = 1.0             # 1.0 = minimum gürültü; artırınca parlaklaşır

    # Beyaz denge
    auto_white_balance: bool = True         # True → otomatik
    # Manuel için: red_balance / blue_balance (0–7999, varsayılan ~1500)
    red_balance: int = 1500
    blue_balance: int = 1500

    # Parlaklık / Kontrast (opsiyonel, -1 → sürücü varsayılanı)
    brightness: int = -1
    contrast: int = -1

    # Yatay / Dikey ayna (mounting durumuna göre)
    hflip: bool = False
    vflip: bool = False


CFG = VideoConfig()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("VideoManager")


# =============================================================================
# Yardımcı: v4l2-ctl ile V4L2 kontrollerini doğrudan ayarla
# OpenCV CAP_PROP_* bazı IMX477 kontrollerini geçirmez; v4l2-ctl daha güvenilir.
# =============================================================================

def v4l2_set(device: str, control: str, value):
    """v4l2-ctl komutuyla kamera kontrolü ayarla."""
    cmd = ["v4l2-ctl", "-d", device, f"--set-ctrl={control}={value}"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if result.returncode == 0:
            log.info(f"v4l2-ctl: {control}={value} ✓")
        else:
            log.warning(f"v4l2-ctl: {control}={value} başarısız → {result.stderr.strip()}")
    except FileNotFoundError:
        log.warning("v4l2-ctl bulunamadı. 'sudo apt install v4l-utils' ile yükleyin.")
    except subprocess.TimeoutExpired:
        log.warning(f"v4l2-ctl timeout: {control}")


def apply_imx477_v4l2_controls(cfg: VideoConfig):
    """IMX477'ye özgü V4L2 kontrollerini uygula."""
    dev = cfg.camera_device

    # --- Pozlama ---
    if cfg.auto_exposure:
        v4l2_set(dev, "auto_exposure", 0)          # 0 = Aperture Priority (otomatik)
        log.info("IMX477: Otomatik pozlama aktif")
    else:
        v4l2_set(dev, "auto_exposure", 1)          # 1 = Manuel
        v4l2_set(dev, "exposure_time_absolute", cfg.exposure_us)
        log.info(f"IMX477: Manuel pozlama {cfg.exposure_us} µs")

    # --- Analog Kazanç ---
    # IMX477 analogue_gain için ondalık değil, tamsayı katsayı gönder (×100)
    gain_int = int(cfg.analogue_gain * 100)
    v4l2_set(dev, "analogue_gain", gain_int)

    # --- Beyaz Denge ---
    if cfg.auto_white_balance:
        v4l2_set(dev, "white_balance_auto_preset", 1)
    else:
        v4l2_set(dev, "white_balance_auto_preset", 0)
        v4l2_set(dev, "red_balance", cfg.red_balance)
        v4l2_set(dev, "blue_balance", cfg.blue_balance)

    # --- Ayna / Döndürme ---
    v4l2_set(dev, "horizontal_flip", int(cfg.hflip))
    v4l2_set(dev, "vertical_flip", int(cfg.vflip))

    # --- Parlaklık / Kontrast ---
    if cfg.brightness >= 0:
        v4l2_set(dev, "brightness", cfg.brightness)
    if cfg.contrast >= 0:
        v4l2_set(dev, "contrast", cfg.contrast)


# =============================================================================
# Veri Sınıfları
# =============================================================================

@dataclass
class LockInfo:
    active: bool = False
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    target_id: str = ""


class ServerClock:
    def __init__(self):
        self._offset_ms: float = 0.0
        self._lock = threading.Lock()

    def set_offset(self, offset_ms: float):
        with self._lock:
            self._offset_ms = offset_ms

    def now_ms(self) -> float:
        with self._lock:
            return time.time() * 1000.0 + self._offset_ms

    def now_str(self) -> str:
        ms = self.now_ms()
        secs = ms / 1000.0
        dt = datetime.fromtimestamp(secs, tz=timezone.utc)
        return dt.strftime("%H:%M:%S.") + f"{dt.microsecond // 1000:03d}"


SERVER_CLOCK = ServerClock()


# =============================================================================
# Kamera Yakalama Thread'i — IMX477 + V4L2
# =============================================================================

class CameraCapture(threading.Thread):
    def __init__(self, cfg: VideoConfig, out_queue: queue.Queue):
        super().__init__(name="CameraCapture", daemon=True)
        self.cfg = cfg
        self.out_queue = out_queue
        self._stop_event = threading.Event()
        self._frame_id = 0
        self.cap = None

    def _open_camera(self) -> cv2.VideoCapture:
        log.info(f"IMX477 açılıyor: {self.cfg.camera_device} (V4L2)")

        # IMX477 CSI kamerası için V4L2 backend zorunlu
        cap = cv2.VideoCapture(self.cfg.camera_device, cv2.CAP_V4L2)

        if not cap.isOpened():
            log.warning(f"V4L2 ile {self.cfg.camera_device} açılamadı, index fallback deneniyor...")
            cap.release()
            cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_V4L2)

        if not cap.isOpened():
            log.error("Kamera açılamadı! v4l2-ctl --list-devices ile aygıtı kontrol edin.")
            return cap

        # --- FOURCC Ayarı ---
        # IMX477 ham veri için YUYV veya MJPG destekler.
        # YUYV: ham, işlemci dostu; MJPG: sıkıştırılmış, yüksek fps için
        if self.cfg.use_mjpg:
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            log.info("FOURCC → MJPG (yüksek fps modu)")
        else:
            # YUYV → OpenCV BGR'ye düşük gecikmeyle dönüştürür
            fourcc = cv2.VideoWriter_fourcc(*'YUYV')
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            log.info("FOURCC → YUYV (ham, düşük gecikme modu)")

        # --- Çözünürlük ve FPS ---
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)

        # Buffer'ı minimize et → en güncel kareyi al, gecikmeyi azalt
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.cfg.buffer_size)

        # --- V4L2 kontrollerini uygula (v4l2-ctl) ---
        # OpenCV'nin CAP_PROP_EXPOSURE IMX477 V4L2 sürücüsüyle uyumsuz olabilir;
        # v4l2-ctl ile doğrudan ayarlamak çok daha güvenilir.
        apply_imx477_v4l2_controls(self.cfg)

        # --- Gerçek değerleri logla ---
        actual_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        log.info(f"IMX477 gerçek çözünürlük: {actual_w}x{actual_h} @ {actual_fps:.1f} fps")

        if actual_w != self.cfg.frame_width or actual_h != self.cfg.frame_height:
            log.warning(
                f"İstenen {self.cfg.frame_width}x{self.cfg.frame_height} "
                f"≠ gerçek {actual_w}x{actual_h}. "
                f"IMX477 için desteklenen modları kontrol edin: "
                f"v4l2-ctl -d {self.cfg.camera_device} --list-formats-ext"
            )

        return cap

    def run(self):
        self.cap = self._open_camera()
        if not self.cap.isOpened():
            return

        interval = 1.0 / self.cfg.fps
        next_time = time.monotonic()

        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                log.warning("Kare okunamadı, yeniden deneniyor...")
                time.sleep(0.005)
                continue

            self._frame_id += 1
            packet = {
                "frame_id": self._frame_id,
                "timestamp_ms": SERVER_CLOCK.now_ms(),
                "frame": frame
            }

            # Kuyruğu dolu tutma: en yeni kareyi tercih et
            try:
                self.out_queue.put_nowait(packet)
            except queue.Full:
                try:
                    self.out_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.out_queue.put_nowait(packet)
                except queue.Full:
                    pass

            next_time += interval
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_time = time.monotonic()

        if self.cap:
            self.cap.release()
            log.info("Kamera serbest bırakıldı.")

    def stop(self):
        self._stop_event.set()


# =============================================================================
# Disk Kaydedici
# =============================================================================

class DiskRecorder:
    def __init__(self, cfg: VideoConfig):
        self.cfg = cfg
        self.writer: Optional[cv2.VideoWriter] = None
        self._recording = False
        self.output_path: Optional[str] = None

    def _make_writer(self, path: str, fps: int, width: int, height: int) -> Optional[cv2.VideoWriter]:
        for fourcc_name in self.cfg.preferred_fourcc:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
            writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
            if writer.isOpened():
                log.info(f"VideoWriter açıldı: {fourcc_name} → {path}")
                return writer
            writer.release()
        log.error("Hiçbir codec ile VideoWriter açılamadı!")
        return None

    def start(self, width: int, height: int) -> Optional[str]:
        Path(self.cfg.output_dir).mkdir(parents=True, exist_ok=True)
        filename = f"{self.cfg.match_no}_{self.cfg.team_name}.mp4"
        self.output_path = os.path.join(self.cfg.output_dir, filename)

        self.writer = self._make_writer(self.output_path, self.cfg.fps, width, height)
        if not self.writer:
            return None

        self._recording = True
        log.info(f"Kayıt başladı: {self.output_path}")
        return self.output_path

    def write_frame(self, frame, lock_info: Optional[LockInfo]):
        if not self._recording or self.writer is None:
            return

        out_frame = frame.copy()
        h, w = out_frame.shape[:2]

        # Kilit kutusu
        if lock_info and lock_info.active:
            cv2.rectangle(
                out_frame,
                (lock_info.x1, lock_info.y1),
                (lock_info.x2, lock_info.y2),
                self.cfg.lock_rect_color,
                self.cfg.lock_rect_thickness
            )

        # Hedef merkez kutusu (%35–%65 arası)
        target_x1 = int(w * 0.35)
        target_y1 = int(h * 0.35)
        target_x2 = int(w * 0.65)
        target_y2 = int(h * 0.65)
        cv2.rectangle(
            out_frame,
            (target_x1, target_y1),
            (target_x2, target_y2),
            self.cfg.target_rect_color,
            self.cfg.target_rect_thickness
        )

        # Zaman damgası
        time_str = SERVER_CLOCK.now_str()
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(time_str, font, self.cfg.font_scale, self.cfg.font_thickness)[0]
        text_x = w - text_size[0] - 10
        text_y = text_size[1] + 10
        cv2.rectangle(out_frame, (text_x - 5, 5), (w - 5, text_y + 5), (0, 0, 0), -1)
        cv2.putText(
            out_frame, time_str, (text_x, text_y), font,
            self.cfg.font_scale, (255, 255, 255), self.cfg.font_thickness, cv2.LINE_AA
        )

        self.writer.write(out_frame)

    def stop(self):
        if self.writer:
            self.writer.release()
            self.writer = None
            log.info(f"Kayıt tamamlandı: {self.output_path}")
        self._recording = False


# =============================================================================
# ZMQ Yayıncı
# =============================================================================

class ZMQPublisher:
    def __init__(self, addr: str):
        self.sock = zmq.Context.instance().socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, 5)
        self.sock.bind(addr)
        log.info(f"ZMQ PUB başlatıldı: {addr}")

    def publish(self, frame_id: int, timestamp_ms: float, frame, lock_info: Optional[LockInfo]):
        h, w = frame.shape[:2]
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            log.warning("JPEG encode başarısız")
            return

        header = {
            "frame_id": frame_id,
            "timestamp_ms": timestamp_ms,
            "width": w,
            "height": h,
            "lock": {}
        }
        if lock_info and lock_info.active:
            header["lock"] = {
                "active": True,
                "x1": lock_info.x1,
                "y1": lock_info.y1,
                "x2": lock_info.x2,
                "y2": lock_info.y2,
                "target_id": lock_info.target_id
            }

        try:
            self.sock.send_multipart(
                [b"frame_ready", json.dumps(header).encode(), buf.tobytes()],
                zmq.NOBLOCK
            )
        except zmq.Again:
            pass
        except Exception as e:
            log.warning(f"ZMQ publish hatası: {e}")

    def close(self):
        self.sock.close()


# =============================================================================
# ZMQ Kilit Alıcı
# =============================================================================

class ZMQLockReceiver(threading.Thread):
    def __init__(self, addr: str):
        super().__init__(name="ZMQLockReceiver", daemon=True)
        self.addr = addr
        self._lock_info = LockInfo()
        self._mutex = threading.Lock()
        self._stop_event = threading.Event()

    def get_lock_info(self) -> LockInfo:
        with self._mutex:
            return copy.deepcopy(self._lock_info)

    def run(self):
        sock = zmq.Context.instance().socket(zmq.SUB)
        sock.connect(self.addr)
        sock.setsockopt(zmq.SUBSCRIBE, b"lock_info")
        sock.setsockopt(zmq.RCVTIMEO, 100)

        while not self._stop_event.is_set():
            try:
                parts = sock.recv_multipart()
                data = json.loads(parts[1].decode())
                new_info = LockInfo(
                    active=data.get("active", False),
                    x1=data.get("x1", 0),
                    y1=data.get("y1", 0),
                    x2=data.get("x2", 0),
                    y2=data.get("y2", 0),
                    target_id=data.get("target_id", "")
                )
                with self._mutex:
                    self._lock_info = new_info
                if "server_time_offset_ms" in data:
                    SERVER_CLOCK.set_offset(float(data["server_time_offset_ms"]))
            except zmq.Again:
                continue
            except Exception as e:
                log.warning(f"Lock receiver hatası: {e}")

        sock.close()

    def stop(self):
        self._stop_event.set()


# =============================================================================
# Video Yöneticisi
# =============================================================================

class VideoManager:
    def __init__(self, cfg: VideoConfig = CFG):
        self.cfg = cfg
        self.frame_queue = queue.Queue(maxsize=cfg.frame_queue_size)
        self.camera = CameraCapture(cfg, self.frame_queue)
        self.recorder = DiskRecorder(cfg)
        self.publisher = ZMQPublisher(cfg.zmq_pub_addr)
        self.lock_receiver = ZMQLockReceiver(cfg.zmq_sub_addr)
        self._running = False
        self._recording_started = False

    def start(self):
        log.info("VideoManager başlatılıyor (IMX477 / V4L2)...")
        self._running = True
        self.lock_receiver.start()
        self.camera.start()

        log.info("İlk kare bekleniyor (max 10 saniye)...")
        try:
            first = self.frame_queue.get(timeout=10)
        except queue.Empty:
            log.error(
                "Kameradan kare alınamadı! Kontrol listesi:\n"
                "  1. v4l2-ctl --list-devices → /dev/video0 var mı?\n"
                "  2. ls -la /dev/video* → aygıt izinleri\n"
                "  3. sudo usermod -aG video $USER\n"
                f"  4. v4l2-ctl -d {self.cfg.camera_device} --list-formats-ext\n"
                "  5. Kablo bağlantısını kontrol edin (CSI kilidini sıkıştırın)"
            )
            self.stop()
            return

        h, w = first["frame"].shape[:2]
        log.info(f"İlk kare alındı: {w}x{h}")

        self.recorder.start(w, h)
        self._recording_started = True

        # İlk kareyi işle
        lock_info = self.lock_receiver.get_lock_info()
        self.recorder.write_frame(first["frame"], lock_info)
        self.publisher.publish(first["frame_id"], first["timestamp_ms"], first["frame"], lock_info)

        self._loop()

    def _loop(self):
        interval = 1.0 / self.cfg.fps
        next_time = time.monotonic()
        last_frame = None

        while self._running:
            # Kuyruktaki en güncel kareyi al
            try:
                while True:
                    last_frame = self.frame_queue.get_nowait()
            except queue.Empty:
                pass

            if last_frame is None:
                time.sleep(0.001)
                continue

            lock_info = self.lock_receiver.get_lock_info()
            self.recorder.write_frame(last_frame["frame"], lock_info)
            self.publisher.publish(
                last_frame["frame_id"],
                last_frame["timestamp_ms"],
                last_frame["frame"],
                lock_info
            )

            next_time += interval
            sleep_time = next_time - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_time = time.monotonic()

    def stop(self):
        log.info("VideoManager kapatılıyor...")
        self._running = False
        self.camera.stop()
        self.lock_receiver.stop()
        self.camera.join(timeout=3)
        self.lock_receiver.join(timeout=3)
        if self._recording_started:
            self.recorder.stop()
        self.publisher.close()
        log.info("VideoManager kapatıldı.")


# =============================================================================
# Giriş Noktası
# =============================================================================

def main():
    vm = VideoManager(CFG)

    def handle_signal(signum, frame):
        vm.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        vm.start()
    except KeyboardInterrupt:
        vm.stop()
    except Exception as e:
        log.exception(f"Beklenmeyen hata: {e}")
        vm.stop()


if __name__ == "__main__":
    main()
