# network and preprocessing, shared by test.py and the backend

import cv2, torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.short(x))

class FaceNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.net = nn.Sequential(Block(3, 32, 2), Block(32, 64, 2), Block(64, 128, 2),
                                 Block(128, 256, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(256, emb)

    def forward(self, x):
        return F.normalize(self.fc(self.net(x)), dim=1)

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_lfw(path):   # same cropping as in training
    img = cv2.imread(str(path))
    found = detector.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5)
    if len(found) == 0:
        return img[50:200, 50:200]
    x, y, w, h = min(found, key=lambda f: abs(f[0] + f[2]/2 - 125) + abs(f[1] + f[3]/2 - 125))
    return img[y:y+h, x:x+w]

def to_tensor(bgr):
    face = cv2.cvtColor(cv2.resize(bgr, (112, 112)), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(face).permute(2, 0, 1).float() / 127.5 - 1

def load_model(file="face_model.pth"):
    ckpt = torch.load(file, map_location="cpu")
    model = FaceNet(ckpt["emb"])
    model.load_state_dict(ckpt["weights"])
    return model.eval()
