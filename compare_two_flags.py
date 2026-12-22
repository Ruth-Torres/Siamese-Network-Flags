import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import joblib
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from torchvision import models, transforms


# ============================================================
# CONFIGURACION
# ============================================================

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "modelos/siamese_checkpoint.pt"
CALIBRATION_PATH = "modelos/calibration.pkl"


# ============================================================
# PREPROCESAMIENTO
# ============================================================

class ResizeWithPadding:

    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):

        image = ImageOps.contain(image, (self.size, self.size))

        canvas = Image.new("RGB", (self.size, self.size), (255, 255, 255))

        x = (self.size - image.width) // 2
        y = (self.size - image.height) // 2

        canvas.paste(image, (x, y))

        return canvas


transform = transforms.Compose([
    ResizeWithPadding(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# MODELO SIAMESE
# ============================================================

class SiameseNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()

        self.embedding = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128)
        )

    def forward_once(self, image):

        features = self.backbone(image)
        embedding = self.embedding(features)

        return F.normalize(embedding, p=2, dim=1)

    def forward(self, image1, image2):

        emb1 = self.forward_once(image1)
        emb2 = self.forward_once(image2)

        return emb1, emb2


# ============================================================
# CARGAR MODELO Y CALIBRADOR
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = SiameseNetwork().to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

calibration = joblib.load(CALIBRATION_PATH)
calibrator = calibration["calibrator"]


# ============================================================
# COMPARAR DOS BANDERAS
# ============================================================

path1 = "dataset/imagenes/galicia.png"
path2 = "dataset/imagenes/extremadura.png"

image1 = Image.open(path1).convert("RGB")
image2 = Image.open(path2).convert("RGB")

tensor1 = transform(image1).unsqueeze(0).to(DEVICE)
tensor2 = transform(image2).unsqueeze(0).to(DEVICE)

# model.eval()

with torch.no_grad():

    emb1 = model.forward_once(tensor1)
    emb2 = model.forward_once(tensor2)

    distance = F.pairwise_distance(emb1, emb2).item()

similarity = calibrator.predict_proba(
    np.array([[distance]])
)[0, 1] * 100


# ============================================================
# MOSTRAR RESULTADO
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(9, 5))

axes[0].imshow(image1)
axes[0].set_title("Bandera 1")
axes[0].axis("off")

axes[1].imshow(image2)
axes[1].set_title("Bandera 2")
axes[1].axis("off")

fig.suptitle(
    f"Similitud: {similarity:.2f}%",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()
plt.show()