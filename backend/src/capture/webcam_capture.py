import cv2
import os
import time
import uuid


class WebcamCapture:
    def __init__(self, base_path="data/raw", img_size=224):
        self.base_path = base_path
        self.img_size = img_size

        # Create base directory if not exists
        os.makedirs(self.base_path, exist_ok=True)

    def create_class(self, class_name):
        class_path = os.path.join(self.base_path, class_name)
        os.makedirs(class_path, exist_ok=True)
        print(f"[INFO] Class '{class_name}' ready at {class_path}")
        return class_path

    def start_capture(self, class_name, num_images=100, delay=0.5):
        class_path = self.create_class(class_name)

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("[ERROR] Cannot access webcam")
            return

        print("\n[INFO] Press 's' to start capturing")
        print("[INFO] Press 'q' to quit anytime\n")

        capturing = False
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame")
                break

            # Resize frame
            frame_resized = cv2.resize(frame, (self.img_size, self.img_size))

            # Show frame
            cv2.putText(frame, f"Class: {class_name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Captured: {count}/{num_images}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.imshow("Webcam Capture", frame)

            key = cv2.waitKey(1) & 0xFF

            # Start capturing
            if key == ord('s'):
                capturing = True
                print("[INFO] Capturing started... Move object in different angles!")

            # Quit
            if key == ord('q'):
                print("[INFO] Exiting...")
                break

            # Capture logic
            if capturing and count < num_images:
                filename = f"{class_name}_{uuid.uuid4().hex}.jpg"
                filepath = os.path.join(class_path, filename)

                cv2.imwrite(filepath, frame_resized)
                count += 1

                print(f"[INFO] Saved: {filepath}")

                time.sleep(delay)

            # Stop when done
            if count >= num_images:
                print("[INFO] Capture completed!")
                break

        cap.release()
        cv2.destroyAllWindows()


# Run directly
if __name__ == "__main__":
    wc = WebcamCapture()

    class_name = input("Enter class name: ")
    num_images = int(input("Number of images: "))

    wc.start_capture(class_name, num_images)