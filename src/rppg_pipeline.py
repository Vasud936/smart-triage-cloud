import numpy as np
from scipy.signal import butter, filtfilt
import time
import random
from collections import deque


class SimulatedRPPG:
    """Fake rPPG generator for demo mode. No cv2 or mediapipe needed."""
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
