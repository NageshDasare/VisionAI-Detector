import os
import sys

def run_capture():
    print("\n[INFO] Starting Image Capture...")
    os.system("python scripts/run_capture.py")


def run_augmentation():
    print("\n[INFO] Starting Data Augmentation...")
    os.system("python src/data/augmentation.py")


def run_training():
    print("\n[INFO] Starting Model Training...")
    os.system("python scripts/run_training.py")


def run_inference():
    print("\n[INFO] Starting Real-Time Prediction...")
    os.system("python scripts/run_inference.py")


def main():
    while True:
        print("\n===== LOCAL AI STUDIO MENU =====")
        print("1. Capture Images")
        print("2. Augment Data")
        print("3. Train Model")
        print("4. Run Inference (Live Prediction)")
        print("5. Exit")

        choice = input("Enter your choice: ")

        if choice == "1":
            run_capture()
        elif choice == "2":
            run_augmentation()
        elif choice == "3":
            run_training()
        elif choice == "4":
            run_inference()
        elif choice == "5":
            print("[INFO] Exiting project...")
            sys.exit()
        else:
            print("[ERROR] Invalid choice. Try again.")


if __name__ == "__main__":
    main()