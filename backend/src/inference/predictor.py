import cv2
import numpy as np
import os
import json
import tensorflow as tf
import yaml

from datetime import datetime


class RealTimePredictor:

    def __init__(self):

        BASE_DIR = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../../"
            )
        )

        config_path = os.path.join(
            BASE_DIR,
            "config",
            "config.yaml"
        )

        # =========================================
        # LOAD CONFIG
        # =========================================
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.model_path = self.config["model"]["path"]

        self.img_size = self.config["model"]["img_size"]

        self.threshold = self.config[
            "prediction"
        ]["confidence_threshold"]

        self.processed_path = self.config[
            "data"
        ]["processed"]

        self.test_logs_path = self.config[
            "data"
        ]["test_logs"]

        self.cam_start = self.config[
            "camera"
        ]["external_start_index"]

        self.cam_end = self.config[
            "camera"
        ]["external_end_index"]

        self.cam_fallback = self.config[
            "camera"
        ]["fallback_index"]

        # =========================================
        # LOAD MODEL
        # =========================================
        self.model = tf.keras.models.load_model(
            self.model_path
        )

        self.class_names = self._get_class_names()

        if "Unknown" not in self.class_names:
            self.class_names.append("Unknown")

        os.makedirs(
            self.test_logs_path,
            exist_ok=True
        )

    # =========================================
    # CLASS NAMES
    # =========================================
    def _get_class_names(self):

        classes = sorted(
            os.listdir(self.processed_path)
        )

        print(f"[INFO] Classes: {classes}")

        return classes

    # =========================================
    # PREPROCESS
    # =========================================
    def preprocess(self, frame):

        img = cv2.resize(
            frame,
            (self.img_size, self.img_size)
        )

        img = img / 255.0

        img = np.expand_dims(
            img,
            axis=0
        )

        return img

    # =========================================
    # PREDICT
    # =========================================
    def predict(self, frame):

        processed = self.preprocess(frame)

        preds = self.model.predict(
            processed,
            verbose=0
        )

        class_index = np.argmax(preds)

        confidence = float(
            np.max(preds)
        )

        if confidence < self.threshold:
            return "Unknown", confidence

        if class_index >= len(self.class_names):
            return "Unknown", confidence

        return (
            self.class_names[class_index],
            confidence
        )

    # =========================================
    # SAVE TEST RESULT
    # =========================================
    def save_result(
        self,
        frame,
        label,
        confidence
    ):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        img_name = f"test_{timestamp}.jpg"

        img_path = os.path.join(
            self.test_logs_path,
            img_name
        )

        cv2.imwrite(
            img_path,
            frame
        )

        result = {
            "image": img_name,
            "prediction": label,
            "confidence": confidence
        }

        json_path = os.path.join(
            self.test_logs_path,
            "results.json"
        )

        if os.path.exists(json_path):

            try:
                with open(json_path, "r") as f:
                    data = json.load(f)

            except:
                data = []

        else:
            data = []

        data.append(result)

        with open(json_path, "w") as f:
            json.dump(
                data,
                f,
                indent=4
            )

    # =========================================
    # CAMERA
    # =========================================
    def get_camera(self):

        for i in range(
            self.cam_start,
            self.cam_end + 1
        ):

            cap = cv2.VideoCapture(
                i,
                cv2.CAP_DSHOW
            )

            if cap.isOpened():

                print(
                    f"[INFO] External webcam "
                    f"(index {i})"
                )

                return cap

        cap = cv2.VideoCapture(
            self.cam_fallback,
            cv2.CAP_DSHOW
        )

        if cap.isOpened():

            print("[INFO] Laptop camera")

            return cap

        print("[ERROR] No camera found")

        return None

    # =========================================
    # RUN
    # =========================================
    def run(self):

        cap = self.get_camera()

        if cap is None:
            return

        print("\n[INFO] Press 'q' to quit")
        print("[INFO] Press 's' to save image\n")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            label, confidence = self.predict(frame)

            text = (
                f"{label} "
                f"({confidence*100:.2f}%)"
            )

            cv2.putText(
                frame,
                text,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Real-Time Prediction",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):

                self.save_result(
                    frame,
                    label,
                    confidence
                )

                print(
                    f"[INFO] Saved: {label}"
                )

            if key == ord('q'):
                break

        cap.release()

        cv2.destroyAllWindows()


# =========================================
# MAIN
# =========================================
if __name__ == "__main__":

    predictor = RealTimePredictor()

    predictor.run()