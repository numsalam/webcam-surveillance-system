import cv2
import threading
import time
import logging
import signal
import os
import queue
from typing import List, Dict, Optional, Any
from datetime import datetime
from cryptography.fernet import Fernet
import hashlib
from collections import deque

# Configure logging for SOC 2 compliance: Structured logs to file with timestamps and levels
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('surveillance.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class MotionDetector:
    """Handles motion detection using background subtraction."""
    
    def __init__(self, threshold: int = 5000) -> None:
        self.bg_subtractor: cv2.BackgroundSubtractorMOG2 = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.threshold: int = threshold
        self.last_motion_time: Optional[float] = None
    
    def detect(self, frame: cv2.Mat) -> Dict[str, Any]:
        """Detect motion and return metadata."""
        fg_mask: cv2.Mat = self.bg_subtractor.apply(frame)
        motion_score: int = cv2.countNonZero(fg_mask)
        motion_detected: bool = motion_score > self.threshold
        
        if motion_detected:
            self.last_motion_time = time.time()
        
        return {
            'motion_detected': motion_detected,
            'motion_score': motion_score,
            'timestamp': datetime.now().isoformat()
        }


class FrameBuffer:
    """Thread-safe buffer for frames using a fixed-size queue."""
    
    def __init__(self, max_size: int = 150) -> None:  # ~10s at 15 FPS
        self.buffer: queue.Queue[cv2.Mat] = queue.Queue(maxsize=max_size)
    
    def add_frame(self, frame: cv2.Mat) -> bool:
        """Add frame; returns True if added, False if dropped."""
        try:
            self.buffer.put_nowait(frame)
            return True
        except queue.Full:
            try:
                self.buffer.get_nowait()  # Drop oldest
            except queue.Empty:
                pass
            self.buffer.put_nowait(frame)
            logger.warning("Buffer overflow: Dropped oldest frame")
            return False
    
    def get_frames(self, count: int = 1) -> List[cv2.Mat]:
        """Get up to 'count' frames; blocks if empty."""
        frames: List[cv2.Mat] = []
        for _ in range(count):
            try:
                frames.append(self.buffer.get(timeout=1))
            except queue.Empty:
                break
        return frames
    
    def size(self) -> int:
        return self.buffer.qsize()


class VideoStorage:
    """Handles compression and encrypted storage of video clips."""
    
    def __init__(self, output_dir: str = './clips', key: Optional[bytes] = None) -> None:
        self.output_dir: str = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.key: bytes = key or Fernet.generate_key()
        self.cipher: Fernet = Fernet(self.key)
        self.fps: int = 15
    
    def store_clip(self, frames: List[cv2.Mat], metadata: Dict[str, Any]) -> str:
        """Compress frames to MP4, encrypt, and store. Returns encrypted file path."""
        if not frames:
            raise ValueError("No frames to store")
        
        timestamp: str = metadata['timestamp'].replace(':', '-').replace('.', '_')
        clip_path: str = os.path.join(self.output_dir, f"clip_{timestamp}.mp4")
        
        # Compress to MP4
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(clip_path, fourcc, self.fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        out.release()
        
        # Encrypt
        with open(clip_path, 'rb') as f:
            encrypted_data = self.cipher.encrypt(f.read())
        enc_path = clip_path + '.enc'
        with open(enc_path, 'wb') as f:
            f.write(encrypted_data)
        os.remove(clip_path)  # Secure delete unencrypted
        
        # Compute hash for audit
        with open(enc_path, 'rb') as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        
        # Log metadata and hash
        audit_entry = {**metadata, 'file_path': enc_path, 'file_hash': file_hash}
        logger.info(f"Stored clip: {audit_entry}")
        
        return enc_path


class SurveillanceSystem:
    """Full webcam surveillance system with continuous capture, buffering, motion detection, and storage."""
    
    def __init__(self, camera_id: int = 0, fps: int = 15, resolution: tuple[int, int] = (1920, 1080)) -> None:
        self.camera_id: int = camera_id
        self.fps: int = fps
        self.resolution: tuple[int, int] = resolution
        self.cap: Optional[cv2.VideoCapture] = None
        self.buffer: FrameBuffer = FrameBuffer()
        self.detector: MotionDetector = MotionDetector()
        self.storage: VideoStorage = VideoStorage()
        self.stop_event: threading.Event = threading.Event()
        self.capture_thread: Optional[threading.Thread] = None
        self.processing_thread: Optional[threading.Thread] = None
        self.running: bool = False
        self.motion_frames: List[cv2.Mat] = []  # Temp buffer for clip on motion
        self.pre_motion_buffer: deque[cv2.Mat] = deque(maxlen=75)  # 5s pre-motion @15 FPS
        self.clip_duration: int = 30  # Seconds for clip on motion
    
    def _initialize_camera(self) -> bool:
        """Initialize and configure camera."""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                raise RuntimeError("Failed to open camera")
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            if actual_w != self.resolution[0] or actual_h != self.resolution[1]:
                logger.warning(f"Resolution set to {actual_w}x{actual_h} (requested {self.resolution})")
            
            logger.info(f"Camera initialized: {actual_w}x{actual_h} @ {actual_fps} FPS")
            return True
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            return False
    
    def _capture_loop(self) -> None:
        """Continuous capture loop."""
        frame_interval = 1.0 / self.fps
        while self.running and not self.stop_event.is_set():
            if self.cap is None or not self.cap.isOpened():
                logger.error("Camera not available; attempting reinitialization")
                if not self._initialize_camera():
                    time.sleep(5)  # Backoff retry
                    continue
            
            ret, frame = self.cap.read()
            if not ret:
                logger.error("Failed to read frame; reinitializing camera")
                self.cap.release()
                time.sleep(1)
                if not self._initialize_camera():
                    continue
            
            # Add timestamp to frame
            timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cv2.putText(frame, timestamp_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Buffer frame
            self.buffer.add_frame(frame)
            
            # Maintain pre-motion buffer
            self.pre_motion_buffer.append(frame.copy())
            
            time.sleep(frame_interval)  # Pace to FPS
        
        logger.info("Capture loop stopped")
    
    def _processing_loop(self) -> None:
        """Processing loop for motion detection and storage."""
        clip_frame_count = self.clip_duration * self.fps
        motion_start_time: Optional[float] = None
        
        while self.running and not self.stop_event.is_set():
            try:
                frames = self.buffer.get_frames(1)
                if not frames:
                    time.sleep(0.1)
                    continue
                
                frame = frames[0]
                meta = self.detector.detect(frame)
                
                if meta['motion_detected']:
                    if motion_start_time is None:
                        motion_start_time = time.time()
                        logger.info(f"Motion detected at {meta['timestamp']}; starting clip collection")
                    
                    self.motion_frames.append(frame.copy())
                    
                    # Check if clip is complete
                    if len(self.motion_frames) >= clip_frame_count:
                        # Build full clip: pre + motion frames
                        full_clip = list(self.pre_motion_buffer) + self.motion_frames
                        full_clip = full_clip[-clip_frame_count:]  # Ensure exact duration
                        
                        # Store
                        self.storage.store_clip(full_clip, {**meta, 'clip_type': 'motion'})
                        
                        # Reset
                        self.motion_frames.clear()
                        motion_start_time = None
                        logger.info("Motion clip stored and reset")
                
                elif motion_start_time and (time.time() - motion_start_time > self.clip_duration):
                    # End motion if no more detection
                    remaining_frames = clip_frame_count - len(self.motion_frames)
                    if remaining_frames > 0:
                        extra_frames = self.buffer.get_frames(remaining_frames)
                        self.motion_frames.extend(extra_frames)
                    
                    full_clip = list(self.pre_motion_buffer) + self.motion_frames
                    full_clip = full_clip[-clip_frame_count:]
                    
                    self.storage.store_clip(full_clip, {**meta, 'clip_type': 'motion_end'})
                    
                    self.motion_frames.clear()
                    motion_start_time = None
                    logger.info("Motion clip stored on timeout")
                
                time.sleep(0.01)  # Light polling
                
            except Exception as e:
                logger.error(f"Processing error: {e}")
                time.sleep(1)  # Backoff on error
    
    def start(self) -> bool:
        """Start the surveillance system."""
        if not self._initialize_camera():
            return False
        
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        
        self.capture_thread.start()
        self.processing_thread.start()
        
        logger.info("Surveillance system started")
        return True
    
    def stop(self) -> None:
        """Graceful shutdown."""
        self.running = False
        self.stop_event.set()
        
        if self.capture_thread:
            self.capture_thread.join(timeout=5)
        if self.processing_thread:
            self.processing_thread.join(timeout=5)
        
        if self.cap:
            self.cap.release()
        
        # Flush any pending motion frames (store as idle clip if needed)
        if self.motion_frames:
            meta = {'timestamp': datetime.now().isoformat(), 'motion_detected': False, 'motion_score': 0}
            self.storage.store_clip(self.motion_frames, {**meta, 'clip_type': 'shutdown'})
        
        logger.info("Surveillance system stopped gracefully")
    
    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}; initiating graceful shutdown")
        self.stop()


def main() -> None:
    """Entry point for 24/7 operation."""
    system = SurveillanceSystem()
    
    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, system._signal_handler)
    signal.signal(signal.SIGTERM, system._signal_handler)
    
    try:
        if system.start():
            # Run indefinitely
            while system.running:
                time.sleep(1)
        else:
            logger.error("Failed to start system")
            return 1
    except KeyboardInterrupt:
        pass
    finally:
        system.stop()
    
    return 0


if __name__ == "__main__":
    exit(main())