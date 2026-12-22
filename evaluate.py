# ============================================================
# EVALUACION - SIAMESE RESNET50
# ============================================================

# ============================================================
# IMPORTACIONES
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

import joblib


# ============================================================
# CLASES Y FUNCIONES AUXILIARES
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


class SiameseDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image1 = Image.open(row["image1"]).convert("RGB")

        image2 = Image.open(row["image2"]).convert("RGB")

        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        label = torch.tensor(float(row["label"]), dtype=torch.float32)

        return image1, image2, label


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
# FUNCIONES AUXILIARES DE COMPARACION
# ============================================================

def load_flag(path, transform, device):

    image = Image.open(path).convert("RGB")

    tensor = transform(image)

    return tensor.unsqueeze(0).to(device)


def compare_flags(path1, path2, model, calibrator, transform, device):

    image1 = load_flag(path1, transform, device)
    image2 = load_flag(path2, transform, device)

    model.eval()

    with torch.no_grad():

        emb1 = model.forward_once(image1)
        emb2 = model.forward_once(image2)

        distance = F.pairwise_distance(emb1, emb2).item()

    similarity = calibrator.predict_proba(
        np.array([[distance]])
    )[0, 1]

    return {
        "distance": distance,
        "similarity": similarity * 100
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # 1. CONFIGURACION
    # ========================================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", device)

    DATA_DIR = "dataset"
    MODEL_DIR = "modelos"
    RESULTS_DIR = "resultados"

    os.makedirs(RESULTS_DIR, exist_ok=True)

    IMAGE_SIZE = 224
    BATCH_SIZE = 8
    NUM_WORKERS = 2

    TEST_CSV = os.path.join(DATA_DIR, "pairs_test.csv")

    TARGET_CSV = os.path.join(DATA_DIR, "pairs_target.csv")

    CHECKPOINT_PATH = os.path.join(MODEL_DIR, "siamese_checkpoint.pt")

    CALIBRATION_PATH = os.path.join(MODEL_DIR, "calibration.pkl")

    # ========================================================
    # 2. PREPROCESAMIENTO
    # ========================================================

    transform = transforms.Compose([
        ResizeWithPadding(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ========================================================
    # 3. CARGAR MODELO Y CALIBRADOR
    # ========================================================

    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not os.path.isfile(CALIBRATION_PATH):
        raise FileNotFoundError(CALIBRATION_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model = SiameseNetwork().to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    calibration = joblib.load(CALIBRATION_PATH)

    calibrator = calibration["calibrator"]
    threshold = calibration["threshold"]

    print("Modelo y calibrador cargados correctamente.")

    # ========================================================
    # 4. CARGAR CONJUNTO TEST
    # ========================================================

    df = pd.read_csv(TEST_CSV)

    if len(df) == 0:
        raise ValueError("El conjunto test está vacío.")

    required = {"image1", "image2", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Columnas necesarias: {required}"
        )

    for col in ["image1", "image2"]:

        df[col] = df[col].apply(
            lambda p: p if os.path.isabs(p)
            else os.path.join(DATA_DIR, p)
        )

        if not df[col].apply(os.path.isfile).all():
            raise FileNotFoundError(
                f"Hay imágenes inexistentes en {col}"
            )

    test_dataset = SiameseDataset(
        df,
        transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # ========================================================
    # 5. OBTENER DISTANCIAS
    # ========================================================

    distances_all = []
    labels_all = []

    with torch.no_grad():

        for image1, image2, labels in test_loader:

            image1 = image1.to(device)
            image2 = image2.to(device)

            emb1, emb2 = model(image1, image2)

            distances = F.pairwise_distance(emb1, emb2)

            distances_all.extend(distances.cpu().numpy())

            labels_all.extend(labels.numpy())

    distances = np.array(distances_all)
    labels = np.array(labels_all)

    # ========================================================
    # 6. SIMILITUD CALIBRADA
    # ========================================================

    probabilities = calibrator.predict_proba(
        distances.reshape(-1, 1)
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # ========================================================
    # 7. METRICAS DE TEST
    # ========================================================

    accuracy = accuracy_score(labels, predictions)

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities
    )

    print("\n========== RESULTADOS TEST ==========")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print(
        classification_report(
            labels,
            predictions,
            zero_division=0
        )
    )

    # ========================================================
    # 8. MATRIZ DE CONFUSION
    # ========================================================

    cm = confusion_matrix(
        labels,
        predictions
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Diferentes",
            "Similares"
        ]
    )

    disp.plot(cmap="Blues")

    plt.title("Matriz de confusion - Test")

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "confusion_matrix.png"
        ),
        dpi=300
    )

    plt.show()

    # ========================================================
    # 9. CURVA ROC
    # ========================================================

    fpr, tpr, _ = roc_curve(
        labels,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("Curva ROC - Test")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "roc_curve.png"
        ),
        dpi=300
    )

    plt.show()

    # ========================================================
    # 10. GUARDAR RESULTADOS TEST
    # ========================================================

    test_results = pd.DataFrame({

        "image1": df["image1"].values,

        "image2": df["image2"].values,

        "label_real": labels,

        "distancia": distances,

        "similitud_calibrada": probabilities * 100,

        "prediccion": predictions
    })

    test_results.to_csv(
        os.path.join(
            RESULTS_DIR,
            "test_results.csv"
        ),
        index=False
    )

    # ========================================================
    # 11. COMPARACION CON BANDERA TEMPLARIA
    # ========================================================

    target_df = pd.read_csv(TARGET_CSV)

    required = {"name", "image1", "image2"}

    if not required.issubset(target_df.columns):
        raise ValueError(
            f"Columnas necesarias: {required}"
        )

    final_results = []

    for _, row in target_df.iterrows():

        path1 = row["image1"]
        path2 = row["image2"]

        if not os.path.isabs(path1):
            path1 = os.path.join(DATA_DIR, path1)

        if not os.path.isabs(path2):
            path2 = os.path.join(DATA_DIR, path2)

        if not os.path.isfile(path1):
            raise FileNotFoundError(path1)

        if not os.path.isfile(path2):
            raise FileNotFoundError(path2)

        result = compare_flags(path1, path2, model, calibrator, transform, device)

        final_results.append({

            "Bandera": row["name"],

            "Distancia": result["distance"],

            "Similitud_calibrada": result["similarity"]
        })

    # ========================================================
    # 12. ORDENAR RESULTADOS
    # ========================================================

    final_df = pd.DataFrame(final_results)

    final_df = final_df.sort_values(
        "Similitud_calibrada",
        ascending=False
    )

    final_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "comparacion_templaria.csv"
        ),
        index=False
    )

    print("\n========== COMPARACION TEMPLARIA ==========")

    print(
        final_df.to_string(index=False)
    )

    # ========================================================
    # 13. GRAFICO FINAL
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.barh(
        final_df["Bandera"],
        final_df["Similitud_calibrada"],
        color="steelblue"
    )

    plt.xlabel("Similitud calibrada (%)")

    plt.ylabel("Bandera")

    plt.title(
        "Similitud visual respecto a la bandera templaria"
    )

    plt.xlim(0, 100)

    plt.gca().invert_yaxis()

    plt.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "comparison_chart.png"
        ),
        dpi=300
    )

    plt.show()

    # ========================================================
    # 14. FINAL
    # ========================================================

    print("\n========== EVALUACION FINALIZADA ==========")

    print("Resultados guardados en:", RESULTS_DIR)


# ============================================================
# EJECUCION PRINCIPAL
# ============================================================

if __name__ == "__main__":
    main()
