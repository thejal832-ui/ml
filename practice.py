import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torchvision import transforms

# Emotion labels
emotions = ['Angry', 'Disgust', 'Happy', 'Sad', 'Neutral']

# Model
class EmotionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 10 * 10, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# Load model
model = EmotionModel()

if os.path.exists('emotion_model.pth'):
    try:
        model.load_state_dict(torch.load('emotion_model.pth', map_location='cpu'))
        print("Model loaded")
    except Exception as e:
        print("Error loading model:", e)
else:
    print("Model not found → using untrained model")

model.eval()

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

# Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        face_tensor = transform(face).unsqueeze(0)

        with torch.no_grad():
            outputs = model(face_tensor)
            probs = F.softmax(outputs, dim=1)[0]

        # Sort all emotions
        sorted_probs, indices = torch.sort(probs, descending=True)

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # UI panel position
        start_y = y - 10

        for i in range(len(emotions)):
            emotion = emotions[indices[i].item()]
            confidence = sorted_probs[i].item()

            # Text
            text = f"{emotion}: {confidence:.2f}"

            # Bar length (max 100 px)
            bar_length = int(confidence * 100)

            # Draw bar
            cv2.rectangle(frame, (x, start_y + i*25),
                          (x + bar_length, start_y + i*25 + 15),
                          (0, 255, 0), -1)

            # Draw text
            cv2.putText(frame, text,
                        (x + 105, start_y + i*25 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1)

    cv2.imshow("Emotion Detection - All Emotions", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()