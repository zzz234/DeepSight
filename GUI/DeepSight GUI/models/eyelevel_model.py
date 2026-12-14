import cv2
import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image


class EyeLevelDetector:
    def __init__(
        self,
        model_path="weights/best_eyelevel_mobilenet_v2.pth",
        device=None
    ):

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        # IMPORTANT:
        # Must match training class_to_idx order
        # {'eyelevel_high':0, 'eyelevel_low':1, 'eyelevel_ok':2}

        self.class_names = [
            "Too High",
            "Too Low",
            "OK"
        ]

        # New model architecture: MobileNetV2
        self.model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        # Replace classifier for 3 classes
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features,
            3
        )

        # Load trained weights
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

    def predict(self, frame):

        if frame is None:
            return {
                "label": "Face not detected",
                "confidence": 0,
                "face_box": None
            }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7
        )

        if len(faces) == 0:
            return {
                "label": "Face not detected",
                "confidence": 0,
                "face_box": None
            }

        faces = sorted(
            faces,
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        x, y, w, h = faces[0]

        face_crop = frame[y:y+h, x:x+w]

        if face_crop.size == 0:
            return {
                "label": "Face not detected",
                "confidence": 0,
                "face_box": None
            }

        face_rgb = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(face_rgb)

        input_tensor = self.transform(pil_image)
        input_tensor = input_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():

            outputs = self.model(input_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(
                probabilities,
                1
            )

        label = self.class_names[predicted.item()]
        confidence = confidence.item()

        return {
            "label": label,
            "confidence": confidence,
            "face_box": (x, y, w, h)
        }