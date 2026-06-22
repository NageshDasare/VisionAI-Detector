import sys
import os

# 🔥 FIX PATH (VERY IMPORTANT)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference.predictor import RealTimePredictor

if __name__ == "__main__":
    print("[INFO] Starting Real-Time Inference...")

    predictor = RealTimePredictor()
    predictor.run()