import cv2
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


class DistanceEstimator:
    def __init__(
        self,
        model_path="weights/best_distance_resnet18.pth",
        device=None,
        confidence_threshold=0.65
    ):

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.confidence_threshold = confidence_threshold

        # Must match training class_to_idx:
        # {'ok': 0, 'too_close': 1, 'too_far': 2}
        self.class_names = [
            "OK",
            "Too Close",
            "Too Far"
        ]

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

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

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

    def estimate_from_frame(self, frame):

        if frame is None:
            return {
                "distance_cm": None,
                "status": "Frame not available",
                "raw_status": "Frame not available",
                "confidence": 0.0,
                "depth_score": None,
                "source": "ResNet18 full-frame",
                "face_box": None
            }

        # Face detection is only used for GUI rectangle display.
        # The distance classifier uses the full frame because the model
        # was trained on full images/videos, not cropped face regions.
        face_box = self._detect_face_box(frame)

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
        # This reduces unstable warning states during real-time demo.
        if confidence < self.confidence_threshold:
            status = "OK"
        else:
            status = raw_status

        print("DISTANCE PROB:", probabilities.cpu().numpy())
        print("DISTANCE INDEX:", predicted.item())
        print("DISTANCE RAW STATUS:", raw_status)
        print("DISTANCE FINAL STATUS:", status)
        print("DISTANCE CONF:", confidence)

        return {
            "distance_cm": None,
            "status": status,
            "raw_status": raw_status,
            "confidence": confidence,
            "depth_score": None,
            "source": "ResNet18 full-frame",
            "face_box": face_box
        }