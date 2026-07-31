import cv2
import mediapipe.python.solutions as mp_solutions
import numpy as np
from scipy.signal import butter, filtfilt
import time
import random
from collections import deque
import av
try:
    from streamlit_webrtc import VideoProcessorBase
except ImportError:
    class VideoProcessorBase: pass

class RPPGVideoProcessor(VideoProcessorBase):
    """
    Real-time rPPG processor for streamlit-webrtc.
    Receives frames asynchronously from the browser, processes them, and returns them.
    """
    def __init__(self):
        self.fps = 30
        self.buffer_seconds = 6
        self.buffer_size = self.fps * self.buffer_seconds
        
        # Buffers
        self.green_signal = deque(maxlen=self.buffer_size)
        self.timestamps = deque(maxlen=self.buffer_size)
        
        # Face Mesh
        self.mp_face_mesh = mp_solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Forehead landmarks
        self.forehead_indices = [10, 338, 297, 332, 284]
        
        # HR tracking
        self.current_hr = None
        self.baseline_hr = None
        self.hr_history = deque(maxlen=60)
        self.last_history_update = 0.0
        self.quality = "Poor"

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        face_detected = False
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            h, w, _ = img.shape
            
            # Extract forehead ROI
            forehead_pts = []
            for idx in self.forehead_indices:
                pt = landmarks.landmark[idx]
                forehead_pts.append((int(pt.x * w), int(pt.y * h)))
            
            # Create mask and extract mean channels
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.array(forehead_pts), 255)
            mean_val = cv2.mean(frame_rgb, mask=mask)
            r_val = mean_val[0]
            g_val = mean_val[1]
            
            # Normalize Green with Red to cancel out distance and lighting artifacts
            val = (g_val / r_val) if r_val > 1.0 else g_val
            
            self.green_signal.append(val)
            self.timestamps.append(time.time())
            face_detected = True
            
            # Draw ROI on frame for display
            cv2.polylines(img, [np.array(forehead_pts)], True, (0, 255, 0), 2)
            
        if not face_detected:
            if self.green_signal:
                self.green_signal.append(self.green_signal[-1])
            else:
                self.green_signal.append(0)
            self.timestamps.append(time.time())

        self._process_signal()
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _process_signal(self):
        """Processes the buffer to estimate HR."""
        min_frames = self.fps * 3
        if len(self.green_signal) < min_frames:
            self.quality = "Initializing"
            return
            
        signal = np.array(self.green_signal)
        if np.std(signal) < 0.0001:
            self.quality = "Poor"
            return
            
        nyq = 0.5 * self.fps
        low = 0.7 / nyq
        high = 4.0 / nyq
        b, a = butter(4, [low, high], btype='band')
        filtered = filtfilt(b, a, signal)
        
        n = len(filtered)
        freqs = np.fft.rfftfreq(n, d=1.0/self.fps)
        fft_mag = np.abs(np.fft.rfft(filtered))
        
        valid_idx = np.where((freqs >= 0.7) & (freqs <= 4.0))[0]
        if len(valid_idx) == 0:
            self.quality = "Poor"
            return
            
        peak_idx = valid_idx[np.argmax(fft_mag[valid_idx])]
        hr_hz = freqs[peak_idx]
        hr_bpm = hr_hz * 60.0
        
        peak_power = fft_mag[peak_idx]**2
        total_power = np.sum(fft_mag[valid_idx]**2)
        snr = peak_power / total_power if total_power > 0 else 0
        
        if snr > 0.25:
            self.quality = "Good"
            if self.current_hr is None:
                self.current_hr = hr_bpm
                self.baseline_hr = hr_bpm
            else:
                self.current_hr = (0.1 * hr_bpm) + (0.9 * self.current_hr)
                
            current_time = time.time()
            if current_time - self.last_history_update >= 1.0:
                self.hr_history.append(self.current_hr)
                self.last_history_update = current_time
        else:
            self.quality = "Poor"

    def get_feature_vector(self):
        """Returns the dictionary format required by integration layer."""
        if self.current_hr is None:
            return {
                "hr_bpm": None,
                "hr_baseline_delta": None,
                "hr_trend_slope": None,
                "signal_quality": self.quality,
                "sbp_estimated": None,
                "dbp_estimated": None
            }
            
        trend = 0.0
        if len(self.hr_history) > 1:
            x = np.arange(len(self.hr_history))
            y = np.array(self.hr_history)
            slope, _ = np.polyfit(x, y, 1)
            trend = slope
            
        delta = self.current_hr - self.baseline_hr if self.baseline_hr else 0
        
        sbp = 110 + (self.current_hr - 60) * 0.5
        dbp = 70 + (self.current_hr - 60) * 0.3
        
        return {
            "hr_bpm": float(self.current_hr),
            "hr_baseline_delta": float(delta),
            "hr_trend_slope": float(trend),
            "signal_quality": self.quality,
            "sbp_estimated": float(sbp),
            "dbp_estimated": float(dbp)
        }

class SimulatedRPPG:
    """Fake rPPG generator for demo mode."""
    def __init__(self, base_hr=75):
        self.base_hr = base_hr
        self.current_hr = base_hr
        self.baseline_hr = base_hr
        self.history = deque(maxlen=10)
        self.hr_history = deque(maxlen=60)
        self.last_update = time.time()
        
    def _update_sim(self):
        now = time.time()
        if now - self.last_update > 1.0:
            self.current_hr += random.uniform(-1.0, 1.0)
            self.history.append(self.current_hr)
            self.hr_history.append(self.current_hr)
            self.last_update = now

    def get_feature_vector(self):
        self._update_sim()
        trend = 0.0
        if len(self.history) > 1:
            x = np.arange(len(self.history))
            y = np.array(self.history)
            slope, _ = np.polyfit(x, y, 1)
            trend = slope
            
        delta = self.current_hr - self.baseline_hr
        sbp = 110 + (self.current_hr - 60) * 0.5
        dbp = 70 + (self.current_hr - 60) * 0.3
        
        return {
            "hr_bpm": float(self.current_hr),
            "hr_baseline_delta": float(delta),
            "hr_trend_slope": float(trend),
            "signal_quality": "Good (Simulated)",
            "sbp_estimated": float(sbp),
            "dbp_estimated": float(dbp)
        }
