import cv2
import os


class WebcamCapture:

    def __init__(self):

        # =========================================
        # FIXED BACKEND DATA PATH
        # =========================================
        BASE_DIR = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../../"
            )
        )

        self.output_dir = os.path.join(
            BASE_DIR,
            "data",
            "raw"
        )

    # =========================================
    # TRY CAMERA
    # =========================================
    def try_open(self, index, backend):

        cap = cv2.VideoCapture(index, backend)

        if cap.isOpened():

            ret, _ = cap.read()

            if ret:
                return cap

            cap.release()

        return None

    # =========================================
    # GET CAMERA
    # =========================================
    def get_camera(self):

        print("[INFO] Searching for external webcam...")

        backends = [
            cv2.CAP_DSHOW,
            cv2.CAP_MSMF
        ]

        # =========================================
        # TRY EXTERNAL CAMERA
        # =========================================
        for backend in backends:

            for i in range(1, 5):

                cap = self.try_open(i, backend)

                if cap:

                    print(
                        f"[INFO] External webcam selected "
                        f"(index {i}, backend {backend})"
                    )

                    return cap

        print("[WARNING] External webcam not found")
        print("[INFO] Trying laptop camera...")

        # =========================================
        # FALLBACK TO LAPTOP CAMERA
        # =========================================
        for backend in backends:

            cap = self.try_open(0, backend)

            if cap:

                print(
                    f"[INFO] Laptop camera selected "
                    f"(index 0, backend {backend})"
                )

                return cap

        print("[ERROR] No camera available")
        return None

    # =========================================
    # RUN CAPTURE
    # =========================================
    def run(self):

        class_name = input(
            "Enter class name: "
        ).strip()

        # =========================================
        # CREATE CLASS FOLDER
        # =========================================
        class_path = os.path.join(
            self.output_dir,
            class_name
        )

        os.makedirs(
            class_path,
            exist_ok=True
        )

        print(f"\n[INFO] Saving images to:")
        print(class_path)

        # =========================================
        # OPEN CAMERA
        # =========================================
        cap = self.get_camera()

        if cap is None:
            return

        print("\n===================================")
        print("[INFO] Press 'c' to capture image")
        print("[INFO] Press 'q' to quit")
        print("===================================\n")

        count = len(os.listdir(class_path))

        while True:

            ret, frame = cap.read()

            if not ret:
                print("[ERROR] Failed to read frame")
                break

            # =========================================
            # DISPLAY INFO
            # =========================================
            cv2.putText(
                frame,
                f"Class: {class_name}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Images: {count}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "Local AI Studio Capture",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # =========================================
            # CAPTURE IMAGE
            # =========================================
            if key == ord('c'):

                img_name = f"{class_name}_{count}.jpg"

                img_path = os.path.join(
                    class_path,
                    img_name
                )

                cv2.imwrite(
                    img_path,
                    frame
                )

                print(f"[INFO] Saved: {img_name}")

                count += 1

            # =========================================
            # EXIT
            # =========================================
            elif key == ord('q'):

                print("[INFO] Capture stopped")
                break

        # =========================================
        # RELEASE CAMERA
        # =========================================
        cap.release()

        cv2.destroyAllWindows()


# =========================================
# MAIN
# =========================================
if __name__ == "__main__":

    wc = WebcamCapture()

    wc.run()