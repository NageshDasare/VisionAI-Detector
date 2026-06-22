import os
import cv2
import uuid
from tqdm import tqdm
import albumentations as A


class DataAugmentor:

    def __init__(self):

        BASE_DIR = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../../"
            )
        )

        self.input_dir = os.path.join(
            BASE_DIR,
            "data",
            "raw"
        )

        self.output_dir = os.path.join(
            BASE_DIR,
            "data",
            "processed"
        )

        self.img_size = 224

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        # =========================================
        # AUGMENTATION PIPELINE
        # =========================================
        self.transform = A.Compose([

            A.Resize(
                self.img_size,
                self.img_size
            ),

            A.Rotate(
                limit=30,
                p=0.7
            ),

            A.GaussianBlur(
                blur_limit=(3, 7),
                p=0.5
            ),

            A.MotionBlur(
                blur_limit=5,
                p=0.3
            ),

            A.RandomBrightnessContrast(
                p=0.5
            ),

            A.GaussNoise(
                p=0.3
            ),

            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=20,
                p=0.5
            )
        ])

    # =========================================
    # PROCESS DATASET
    # =========================================
    def process(self, augment_per_image=3):

        print("\n[INFO] Starting augmentation...\n")

        classes = os.listdir(
            self.input_dir
        )

        for cls in classes:

            class_input_path = os.path.join(
                self.input_dir,
                cls
            )

            class_output_path = os.path.join(
                self.output_dir,
                cls
            )

            os.makedirs(
                class_output_path,
                exist_ok=True
            )

            images = os.listdir(
                class_input_path
            )

            for img_name in tqdm(
                images,
                desc=f"Processing {cls}"
            ):

                img_path = os.path.join(
                    class_input_path,
                    img_name
                )

                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(
                    image,
                    (self.img_size, self.img_size)
                )

                # =========================================
                # SAVE ORIGINAL
                # =========================================
                original_name = (
                    f"{cls}_{uuid.uuid4().hex}.jpg"
                )

                cv2.imwrite(
                    os.path.join(
                        class_output_path,
                        original_name
                    ),
                    image
                )

                # =========================================
                # CREATE AUGMENTED IMAGES
                # =========================================
                for _ in range(augment_per_image):

                    augmented = self.transform(
                        image=image
                    )

                    aug_image = augmented["image"]

                    aug_name = (
                        f"{cls}_aug_{uuid.uuid4().hex}.jpg"
                    )

                    cv2.imwrite(
                        os.path.join(
                            class_output_path,
                            aug_name
                        ),
                        aug_image
                    )

        print("\n[INFO] Augmentation completed!")


# =========================================
# MAIN
# =========================================
if __name__ == "__main__":

    augmentor = DataAugmentor()

    augmentor.process(
        augment_per_image=3
    )