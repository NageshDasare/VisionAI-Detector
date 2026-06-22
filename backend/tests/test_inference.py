from src.inference.predictor import RealTimePredictor
import cv2

def test_inference():
    print("[TEST] Inference check...")

    predictor = RealTimePredictor()

    img = cv2.imread("data/test_logs/test.jpg")  # put one test image

    if img is None:
        print("[TEST FAILED] No test image found")
        return

    label, conf = predictor.predict(img)

    print(f"[TEST RESULT] {label} ({conf*100:.2f}%)")

if __name__ == "__main__":
    test_inference()