// =====================================
// NEURAL NETWORK BACKGROUND
// =====================================

const canvas = document.getElementById("networkCanvas");
const ctx = canvas.getContext("2d");

canvas.width = window.innerWidth;
canvas.height = window.innerHeight;

let particles = [];
let mouse = {
    x: null,
    y: null,
    radius: 150
};

window.addEventListener("mousemove", function (event) {

    mouse.x = event.x;
    mouse.y = event.y;

});

class Particle {

    constructor(x, y, directionX, directionY, size) {

        this.x = x;
        this.y = y;
        this.directionX = directionX;
        this.directionY = directionY;
        this.size = size;

    }

    draw() {

        ctx.beginPath();

        ctx.arc(
            this.x,
            this.y,
            this.size,
            0,
            Math.PI * 2
        );

        ctx.fillStyle = "#19f5f5";

        ctx.fill();

    }

    update() {

        if (this.x > canvas.width || this.x < 0) {
            this.directionX = -this.directionX;
        }

        if (this.y > canvas.height || this.y < 0) {
            this.directionY = -this.directionY;
        }

        this.x += this.directionX;
        this.y += this.directionY;

        this.draw();

    }

}

function initParticles() {

    particles = [];

    for (let i = 0; i < 120; i++) {

        let size = Math.random() * 3 + 1;

        let x = Math.random() * canvas.width;

        let y = Math.random() * canvas.height;

        let directionX =
            (Math.random() * 0.6) - 0.3;

        let directionY =
            (Math.random() * 0.6) - 0.3;

        particles.push(
            new Particle(
                x,
                y,
                directionX,
                directionY,
                size
            )
        );

    }

}

function connectParticles() {

    for (let a = 0; a < particles.length; a++) {

        for (let b = a; b < particles.length; b++) {

            let dx =
                particles[a].x - particles[b].x;

            let dy =
                particles[a].y - particles[b].y;

            let distance =
                dx * dx + dy * dy;

            if (distance < 12000) {

                ctx.strokeStyle =
                    "rgba(0,255,255,0.12)";

                ctx.lineWidth = 1;

                ctx.beginPath();

                ctx.moveTo(
                    particles[a].x,
                    particles[a].y
                );

                ctx.lineTo(
                    particles[b].x,
                    particles[b].y
                );

                ctx.stroke();

            }

        }

        // mouse interaction

        let mouseDx =
            particles[a].x - mouse.x;

        let mouseDy =
            particles[a].y - mouse.y;

        let mouseDistance =
            mouseDx * mouseDx +
            mouseDy * mouseDy;

        if (mouseDistance < mouse.radius * mouse.radius) {

            ctx.strokeStyle =
                "rgba(0,255,255,0.35)";

            ctx.beginPath();

            ctx.moveTo(
                particles[a].x,
                particles[a].y
            );

            ctx.lineTo(
                mouse.x,
                mouse.y
            );

            ctx.stroke();

        }

    }

}

function animateParticles() {

    requestAnimationFrame(
        animateParticles
    );

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    particles.forEach((particle) => {

        particle.update();

    });

    connectParticles();

}

initParticles();
animateParticles();

window.addEventListener("resize", function () {

    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;

    initParticles();

});



// =====================================
// WEBCAM LOGIC
// =====================================

const video =
    document.getElementById("video");

const captureCanvas =
    document.getElementById("captureCanvas");

const captureContext =
    captureCanvas.getContext("2d");

const startCameraBtn =
    document.getElementById("startCameraBtn");

const captureBtn =
    document.getElementById("captureBtn");

const predictBtn =
    document.getElementById("predictBtn");

const predictionOverlay =
    document.getElementById("predictionOverlay");

let stream = null;

startCameraBtn.addEventListener("click", async () => {

    try {

        stream =
            await navigator.mediaDevices.getUserMedia({
                video: true
            });

        video.srcObject = stream;

        predictionOverlay.innerText =
            "Camera Started";

    }

    catch (error) {

        predictionOverlay.innerText =
            "Camera Permission Denied";

    }

});



// =====================================
// MOCK PREDICTION DATA
// =====================================

const classes = [
    "Bottle",
    "Phone",
    "Notebook",
    "Person",
    "Unknown"
];

const blurStatus = [
    "Clear Image",
    "Slight Blur",
    "High Blur"
];

const brightnessStatus = [
    "Low",
    "Normal",
    "High"
];



// =====================================
// CAPTURE IMAGE
// =====================================

const capturedPreview =
    document.getElementById("capturedPreview");

const detailPrediction =
    document.getElementById("detailPrediction");

const detailConfidence =
    document.getElementById("detailConfidence");

const detailResolution =
    document.getElementById("detailResolution");

const detailBlur =
    document.getElementById("detailBlur");

const detailBrightness =
    document.getElementById("detailBrightness");

const detailTime =
    document.getElementById("detailTime");

const confidenceBar =
    document.getElementById("confidenceBar");

const historyContainer =
    document.getElementById("historyContainer");

captureBtn.addEventListener("click", () => {

    captureCanvas.width =
        video.videoWidth;

    captureCanvas.height =
        video.videoHeight;

    captureContext.drawImage(
        video,
        0,
        0,
        captureCanvas.width,
        captureCanvas.height
    );

    const imageData =
        captureCanvas.toDataURL("image/png");

    capturedPreview.src = imageData;

    generateMockPrediction(imageData);

});



// =====================================
// PREDICT BUTTON
// =====================================

predictBtn.addEventListener("click", () => {

    if (capturedPreview.src.includes("data:image")) {

        generateMockPrediction(
            capturedPreview.src
        );

    }

});



// =====================================
// GENERATE MOCK RESULT
// =====================================

function generateMockPrediction(imageSrc) {

    const prediction =
        classes[
            Math.floor(
                Math.random() * classes.length
            )
        ];

    const confidence =
        Math.floor(
            Math.random() * 20
        ) + 80;

    const blur =
        blurStatus[
            Math.floor(
                Math.random() * blurStatus.length
            )
        ];

    const brightness =
        brightnessStatus[
            Math.floor(
                Math.random() * brightnessStatus.length
            )
        ];

    const resolution =
        `${video.videoWidth} x ${video.videoHeight}`;

    const time =
        new Date().toLocaleTimeString();

    // update overlay

    predictionOverlay.innerText =
        `${prediction} (${confidence}%)`;

    // update details

    detailPrediction.innerText =
        prediction;

    detailConfidence.innerText =
        confidence + "%";

    detailResolution.innerText =
        resolution;

    detailBlur.innerText =
        blur;

    detailBrightness.innerText =
        brightness;

    detailTime.innerText =
        time;

    confidenceBar.style.width =
        confidence + "%";

    // history

    const historyItem =
        document.createElement("div");

    historyItem.classList.add(
        "history-item"
    );

    historyItem.innerHTML = `

        <img src="${imageSrc}">

        <div>

            <h4>${prediction}</h4>

            <p>${confidence}% confidence</p>

            <span>${blur}</span>

            <br>

            <small>${time}</small>

        </div>

    `;

    historyContainer.prepend(
        historyItem
    );

}



// =====================================
// CLEAR HISTORY
// =====================================

const clearHistory =
    document.getElementById("clearHistory");

clearHistory.addEventListener("click", () => {

    historyContainer.innerHTML = "";

});



// =====================================
// IMAGE UPLOAD PREVIEW
// =====================================

const fileInput =
    document.getElementById("fileInput");

const previewImage =
    document.getElementById("previewImage");

fileInput.addEventListener("change", function () {

    const file = this.files[0];

    if (file) {

        const reader =
            new FileReader();

        reader.onload = function (e) {

            previewImage.src =
                e.target.result;

        };

        reader.readAsDataURL(file);

    }

});



// =====================================
// UPLOAD PREDICTION
// =====================================

const uploadPredictBtn =
    document.getElementById("uploadPredictBtn");

uploadPredictBtn.addEventListener("click", () => {

    if (previewImage.src.includes("data:image")) {

        generateMockPrediction(
            previewImage.src
        );

    }

});



// =====================================
// FEATURE DETAILS
// =====================================

const featureItems =
    document.querySelectorAll(".feature-item");

const featureTitle =
    document.getElementById("featureTitle");

const featureDescription =
    document.getElementById("featureDescription");

const featureList =
    document.getElementById("featureList");

const featureData = {

    ai: {

        title:
            "MobileNetV2 Based Transfer Learning",

        description:
            "TensorFlow based transfer learning architecture using CNN layers and optimized preprocessing.",

        points: [

            "224x224 preprocessing",

            "TensorFlow + Keras",

            "Transfer learning model",

            "labels.json support",

            "Model export pipeline"

        ]

    },

    realtime: {

        title:
            "Real-Time AI Detection",

        description:
            "Live OpenCV webcam streaming connected with deep learning inference.",

        points: [

            "Live camera streaming",

            "Frame-by-frame analysis",

            "Instant prediction",

            "Confidence calculation",

            "Real-time rendering"

        ]

    },

    smart: {

        title:
            "Smart Detection System",

        description:
            "Confidence threshold logic for intelligent prediction filtering.",

        points: [

            "Blur detection",

            "Unknown class logic",

            "Confidence threshold",

            "False prediction reduction",

            "Robust inference"

        ]

    },

    dataset: {

        title:
            "Dataset Builder Pipeline",

        description:
            "Capture and organize training data locally with augmentation support.",

        points: [

            "Class-wise dataset",

            "Data augmentation",

            "Training support",

            "Testing history",

            "Dataset balancing"

        ]

    }

};

featureItems.forEach((item) => {

    item.addEventListener("click", () => {

        featureItems.forEach((card) => {

            card.classList.remove("active");

        });

        item.classList.add("active");

        const selected =
            item.dataset.feature;

        const data =
            featureData[selected];

        featureTitle.innerText =
            data.title;

        featureDescription.innerText =
            data.description;

        featureList.innerHTML = "";

        data.points.forEach((point) => {

            const li =
                document.createElement("li");

            li.innerText = point;

            featureList.appendChild(li);

        });

    });

});