import os
import sys

# =========================================
# FIX PROJECT IMPORT PATH
# =========================================
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../../"
        )
    )
)

import tensorflow as tf

from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator
)

from backend.src.training.model import build_model


class Trainer:

    def __init__(self):

        # =========================================
        # BASE DIRECTORY
        # =========================================
        BASE_DIR = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "../../"
            )
        )

        # =========================================
        # DATASET PATH
        # =========================================
        self.data_dir = os.path.join(
            BASE_DIR,
            "data",
            "processed"
        )

        # =========================================
        # TRAINING SETTINGS
        # =========================================
        self.img_size = 224

        self.batch_size = 32

        self.epochs = 10

        # =========================================
        # MODEL SAVE PATHS
        # =========================================
        self.saved_path = os.path.join(
            BASE_DIR,
            "models",
            "saved",
            "model_latest.h5"
        )

        self.best_path = os.path.join(
            BASE_DIR,
            "models",
            "best",
            "best_model.h5"
        )

        # =========================================
        # CREATE MODEL DIRECTORIES
        # =========================================
        os.makedirs(
            os.path.dirname(self.saved_path),
            exist_ok=True
        )

        os.makedirs(
            os.path.dirname(self.best_path),
            exist_ok=True
        )

    # =========================================
    # DATA GENERATORS
    # =========================================
    def _get_generators(self):

        datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )

        train_gen = datagen.flow_from_directory(
            self.data_dir,
            target_size=(
                self.img_size,
                self.img_size
            ),
            batch_size=self.batch_size,
            class_mode="categorical",
            subset="training"
        )

        val_gen = datagen.flow_from_directory(
            self.data_dir,
            target_size=(
                self.img_size,
                self.img_size
            ),
            batch_size=self.batch_size,
            class_mode="categorical",
            subset="validation"
        )

        return train_gen, val_gen

    # =========================================
    # TRAIN MODEL
    # =========================================
    def train(self):

        train_gen, val_gen = self._get_generators()

        num_classes = len(
            train_gen.class_indices
        )

        print(
            f"[INFO] Classes Found: "
            f"{train_gen.class_indices}"
        )

        # =========================================
        # BUILD MODEL
        # =========================================
        model = build_model(
            num_classes,
            self.img_size
        )

        # =========================================
        # CALLBACKS
        # =========================================
        callbacks = [

            tf.keras.callbacks.ModelCheckpoint(
                self.saved_path,
                monitor="val_accuracy",
                save_best_only=False,
                verbose=1
            ),

            tf.keras.callbacks.ModelCheckpoint(
                self.best_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1
            ),

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True
            )
        ]

        # =========================================
        # START TRAINING
        # =========================================
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=self.epochs,
            callbacks=callbacks
        )

        print("\n===================================")
        print("[INFO] Training completed!")
        print(f"[INFO] Best Model: {self.best_path}")
        print(f"[INFO] Latest Model: {self.saved_path}")
        print("===================================\n")

        return history


# =========================================
# MAIN
# =========================================
if __name__ == "__main__":

    trainer = Trainer()

    trainer.train()