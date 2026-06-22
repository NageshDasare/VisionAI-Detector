from tests.test_camera import test_camera
from tests.test_training import test_training
from tests.test_inference import test_inference

if __name__ == "__main__":
    print("\n===== RUNNING ALL TESTS =====\n")

    test_camera()
    test_training()
    test_inference()

    print("\n===== ALL TESTS COMPLETED =====\n")