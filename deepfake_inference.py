"""Standalone inference for the deepfake detector (EfficientNet-B0 trained on Celeb-DF v2 face crops).

Usage:
    det = DeepfakeDetector('deepfake_detector_effnet_b0.pt')
    det.predict_image('photo.jpg')     # a face is detected first, then classified
    det.predict_video('clip.mp4')      # 20 frames are classified and their scores averaged
Limitation: trained on Celeb-DF only; accuracy was about 0.50 on StyleGAN faces (140k Real and Fake Faces).
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class _EffNet(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
        self.m = m

    def forward(self, x):
        return self.m(x).squeeze(1)


class DeepfakeDetector:
    def __init__(self, bundle_path, device='cpu', face_detector=True):
        self.device = device
        self.bundle = torch.load(bundle_path, map_location=device)
        self.model = _EffNet()
        self.model.load_state_dict(self.bundle['state_dict'])
        self.model.to(device).eval()
        size = self.bundle['img_size']
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(self.bundle['mean'], self.bundle['std'])])
        self.mtcnn = None
        if face_detector:
            try:
                from facenet_pytorch import MTCNN
                self.mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, post_process=False, device=device)
            except Exception as err:
                print('Face detector unavailable, inputs must already be face crops:', err)

    def _face(self, img):
        face = self.mtcnn(img)
        if face is None:
            return None
        return Image.fromarray(face.permute(1, 2, 0).byte().cpu().numpy())

    def _p_fake(self, face_img):
        with torch.no_grad():
            return torch.sigmoid(self.model(self.tf(face_img).unsqueeze(0).to(self.device))).item()

    def _result(self, p, **extra):
        label = self.bundle['labels'][int(p > self.bundle['threshold'])]
        return {'label': label, 'p_fake': round(p, 4), 'confidence': round(max(p, 1 - p), 4), **extra}

    def predict_image(self, path, detect_face=True):
        img = Image.open(path).convert('RGB')
        if detect_face and self.mtcnn is not None:
            img = self._face(img)
            if img is None:
                return {'label': 'no_face_detected', 'p_fake': None, 'confidence': None}
        return self._result(self._p_fake(img))

    def predict_video(self, path, n_frames=20):
        if self.mtcnn is None:
            raise RuntimeError('predict_video needs the face detector: pip install facenet-pytorch --no-deps')
        import cv2
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        probs = []
        for idx in np.linspace(0, max(total - 1, 0), n_frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            face = self._face(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if face is not None:
                probs.append(self._p_fake(face))
        cap.release()
        if not probs:
            return {'label': 'no_face_detected', 'p_fake': None, 'confidence': None, 'frames_used': 0}
        return self._result(float(np.mean(probs)), frames_used=len(probs))
