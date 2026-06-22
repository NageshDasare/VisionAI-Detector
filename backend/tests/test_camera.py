import cv2

def test_camera():
    print("[TEST] Checking camera...")

    cap = None

    for i in range(5):
        temp = cv2.VideoCapture(i)
        if temp.isOpened():
            print(f"[TEST] Camera working at index {i}")
            cap = temp
            break

    if cap is None:
        print("[TEST FAILED] No camera found")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[TEST FAILED] Frame not received")
            break

        cv2.imshow("Test Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[TEST PASSED] Camera working")


if __name__ == "__main__":
    test_camera()