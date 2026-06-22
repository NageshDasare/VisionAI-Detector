import sys
import os
import webbrowser
import cv2
import numpy as np

from flask import (
    Flask,
    render_template,
    Response,
    request,
    jsonify
)

# =========================================
# FIX PROJECT IMPORT PATH
# =========================================

BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(BASE_DIR)

# =========================================
# IMPORT AI MODEL
# =========================================

from backend.src.inference.predictor import (
    RealTimePredictor
)

# =========================================
# CREATE FLASK APP
# =========================================

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# =========================================
# LOAD MODEL
# =========================================

predictor = RealTimePredictor()

# =========================================
# CAMERA INITIALIZATION
# =========================================

camera = None


def initialize_camera():

    global camera

    # =====================================
    # TRY EXTERNAL CAMERA FIRST
    # =====================================

    for index in [1, 2, 3]:

        cam = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW
        )

        if cam.isOpened():

            success, _ = cam.read()

            if success:

                print(f"[INFO] External Camera Found ({index})")

                camera = cam

                return

            cam.release()

    # =====================================
    # FALLBACK TO LAPTOP CAMERA
    # =====================================

    cam = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if cam.isOpened():

        success, _ = cam.read()

        if success:

            print("[INFO] Laptop Camera Started")

            camera = cam

            return

    print("[ERROR] No Camera Found")

    camera = None


# =========================================
# GENERATE LIVE FRAMES
# =========================================

def generate_frames():

    global camera

    if camera is None:

        initialize_camera()

    if camera is None:

        return

    while True:

        success, frame = camera.read()

        if not success:

            print("[ERROR] Failed Reading Camera")

            break

        # =================================
        # AI PREDICTION
        # =================================

        label, confidence = predictor.predict(frame)

        confidence_text = round(
            confidence * 100,
            2
        )

        # =================================
        # DRAW UI
        # =================================

        cv2.rectangle(
            frame,
            (10, 10),
            (450, 80),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"{label}",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence_text}%",
            (25, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # =================================
        # ENCODE FRAME
        # =================================

        ret, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame_bytes +
            b'\r\n'
        )


# =========================================
# HOME PAGE
# =========================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# =========================================
# LIVE VIDEO STREAM
# =========================================

@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# =========================================
# IMAGE UPLOAD PREDICTION
# =========================================

@app.route(
    "/upload",
    methods=["POST"]
)
def upload():

    if "file" not in request.files:

        return jsonify({
            "error": "No file uploaded"
        })

    file = request.files["file"]

    if file.filename == "":

        return jsonify({
            "error": "No selected image"
        })

    # =====================================
    # SAVE TEMP IMAGE
    # =====================================

    temp_path = os.path.join(
        BASE_DIR,
        "temp.jpg"
    )

    file.save(temp_path)

    # =====================================
    # READ IMAGE
    # =====================================

    image = cv2.imread(temp_path)

    if image is None:

        return jsonify({
            "error": "Image read failed"
        })

    # =====================================
    # AI PREDICTION
    # =====================================

    label, confidence = predictor.predict(
        image
    )

    return jsonify({

        "label": label,

        "confidence": round(
            confidence * 100,
            2
        )

    })


# =========================================
# RUN FLASK SERVER
# =========================================

if __name__ == "__main__":

    print("\n===================================")
    print("LOCAL AI STUDIO STARTED")
    print("OPEN: http://127.0.0.1:5000")
    print("===================================\n")

    webbrowser.open(
        "http://127.0.0.1:5000"
    )

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True,

        threaded=True
    )