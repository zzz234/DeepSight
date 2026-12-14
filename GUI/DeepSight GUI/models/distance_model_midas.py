import cv2
import json
import torch
import torch.nn as nn
import numpy as np

from torchvision import models, transforms
from PIL import Image


class DistanceEstimator:
    """
    Hybrid distance estimator for DeepSight GUI.

    Final distance status:
        ResNet18 full-frame classifier + confidence threshold smoothing

    Auxiliary information:
        MiDaS relative depth estimate converted into approximate cm using config.

    IMPORTANT:
        MiDaS does NOT override the ResNet18 status in this version.
        It is only used as supporting display information.
    """

    def __init__(
        self,
        model_path="weights/best_distance_resnet18.pth",
        config_path="config/distance_config.json",
        device=None,
        confidence_threshold=0.65,
        enable_midas=True
    ):

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.confidence_threshold = confidence_threshold
        self.enable_midas = enable_midas

        # Must match training class_to_idx:
        # {'ok': 0, 'too_close': 1, 'too_far': 2}
        self.class_names = [
            "OK",
            "Too Close",
            "Too Far"
        ]

        # --------------------------------------------------
        # 1. Primary model: ResNet18 full-frame classifier
        # --------------------------------------------------
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            3
        )

        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # --------------------------------------------------
        # 2. Face detector
        # Used for GUI rectangle and MiDaS face-region depth.
        # It is NOT used to crop the ResNet18 input.
        # --------------------------------------------------
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        # --------------------------------------------------
        # 3. MiDaS auxiliary depth estimator
        # --------------------------------------------------
        self.coef = None
        self.intercept = None
        self.too_close_threshold = None
        self.too_far_threshold = None
        self.midas = None
        self.midas_transform = None
        self.midas_ready = False

        if self.enable_midas:
            self._load_midas_config(config_path)
            self._load_midas_model()

    def _load_midas_config(self, config_path):

        try:
            with open(config_path, "r") as f:
                cfg = json.load(f)

            self.coef = cfg.get("coef", None)
            self.intercept = cfg.get("intercept", None)
            self.too_close_threshold = cfg.get("too_close_threshold", 50)
            self.too_far_threshold = cfg.get("too_far_threshold", 70)

        except Exception as e:
            print("MiDaS config loading failed:", e)
            self.enable_midas = False

    def _load_midas_model(self):

        try:
            self.midas = torch.hub.load(
                "intel-isl/MiDaS",
                "MiDaS_small"
            )

            self.midas.to(self.device)
            self.midas.eval()

            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS",
                "transforms"
            )

            self.midas_transform = midas_transforms.small_transform
            self.midas_ready = True

        except Exception as e:
            print("MiDaS model loading failed:", e)
            print("The distance classifier will still run without MiDaS.")
            self.midas_ready = False
            self.enable_midas = False

    def _detect_face_box(self, frame):

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7
        )

        if len(faces) == 0:
            return None

        faces = sorted(
            faces,
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        x, y, w, h = faces[0]

        return (x, y, w, h)

    def _predict_resnet18_status(self, frame):

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(frame_rgb)

        input_tensor = self.transform(pil_image)
        input_tensor = input_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(
                probabilities,
                1
            )

        raw_status = self.class_names[predicted.item()]
        confidence = confidence.item()

        # Confidence threshold smoothing:
        # If model confidence is low, treat the distance as OK.
        # This prevents unstable warnings during real-time demo.
        if confidence < self.confidence_threshold:
            final_status = "OK"
        else:
            final_status = raw_status

        return final_status, raw_status, confidence, probabilities

    def _estimate_midas_depth_score(self, frame, face_box):

        if not self.enable_midas or not self.midas_ready:
            return None

        if frame is None or face_box is None:
            return None

        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            input_batch = self.midas_transform(img_rgb).to(self.device)

            with torch.no_grad():
                prediction = self.midas(input_batch)

                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

            depth_map = prediction.cpu().numpy()

            x, y, w, h = face_box

            # Use centre region of face to avoid background noise.
            cx1 = max(int(x + 0.35 * w), 0)
            cy1 = max(int(y + 0.35 * h), 0)
            cx2 = min(int(x + 0.65 * w), depth_map.shape[1])
            cy2 = min(int(y + 0.65 * h), depth_map.shape[0])

            face_center_depth = depth_map[cy1:cy2, cx1:cx2]

            if face_center_depth.size == 0:
                return None

            depth_score = float(np.mean(face_center_depth))

            return depth_score

        except Exception as e:
            print("MiDaS depth estimation failed:", e)
            return None

    def _depth_to_distance_cm(self, depth_score):

        if depth_score is None:
            return None

        if self.coef is None or self.intercept is None:
            return None

        try:
            distance_cm = float(self.coef * depth_score + self.intercept)
            return distance_cm

        except Exception as e:
            print("Depth-to-distance conversion failed:", e)
            return None

    def estimate_from_frame(self, frame):

        if frame is None:
            return {
                "distance_cm": None,
                "status": "Frame not available",
                "raw_status": "Frame not available",
                "confidence": 0.0,
                "depth_score": None,
                "source": "ResNet18 + MiDaS",
                "face_box": None
            }

        # Detect face for GUI rectangle and MiDaS face-region depth.
        # ResNet18 still uses the full frame.
        face_box = self._detect_face_box(frame)

        status, raw_status, confidence, probabilities = self._predict_resnet18_status(
            frame
        )

        depth_score = self._estimate_midas_depth_score(
            frame,
            face_box
        )

        distance_cm = self._depth_to_distance_cm(
            depth_score
        )

        # Debug prints: useful for checking whether both modules are changing.
        print("DISTANCE PROB:", probabilities.cpu().numpy())
        print("DISTANCE RAW STATUS:", raw_status)
        print("DISTANCE FINAL STATUS:", status)
        print("DISTANCE CONF:", confidence)
        print("MIDAS DEPTH SCORE:", depth_score)
        print("MIDAS DISTANCE CM:", distance_cm)

        return {
            "distance_cm": distance_cm,
            "status": status,
            "raw_status": raw_status,
            "confidence": confidence,
            "depth_score": depth_score,
            "source": "ResNet18 + MiDaS",
            "face_box": face_box
        }
