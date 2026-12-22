# ============================================================
# IMPORTACIONES
# ============================================================

import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
# from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import joblib


# ============================================================
# CLASES Y FUNCIONES AUXILIARES
# ============================================================

class ResizeWithPadding:
    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):

        image = ImageOps.contain(
            image,
            (self.size, self.size)
        )

        canvas = Image.new(
            "RGB",
            (self.size, self.size),
            (255, 255, 255)
        )

        x = (self.size - image.width) // 2
        y = (self.size - image.height) // 2

        canvas.paste(image, (x, y))

        return canvas
    pass


class SiameseDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image1 = Image.open(
            row["image1"]
        ).convert("RGB")

        image2 = Image.open(
            row["image2"]
        ).convert("RGB")

        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        label = torch.tensor(
            float(row["label"]),
            dtype=torch.float32
        )

        return image1, image2, label
    pass


class SiameseNetwork(nn.Module):
    def __init__(self):

        super().__init__()

        self.backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )

        self.backbone.fc = nn.Identity()

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.embedding = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128)
        )

    def forward_once(self, image):

        features = self.backbone(image)

        embedding = self.embedding(features)

        return F.normalize(
            embedding,
            p=2,
            dim=1
        )

    def forward(self, image1, image2):

        emb1 = self.forward_once(image1)
        emb2 = self.forward_once(image2)

        return emb1, emb2
    pass


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, labels):

        distances = F.pairwise_distance(emb1, emb2)

        positive_loss = labels * distances.pow(2)

        negative_loss = (
            (1 - labels) *
            torch.clamp(
                self.margin - distances,
                min=0
            ).pow(2)
        )

        return (positive_loss + negative_loss).mean()
    pass


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None

    model.train() if training else model.eval()

    # Mantener BatchNorm estable.
    model.backbone.eval()

    total_loss = 0.0

    context = (
        torch.enable_grad()
        if training else torch.no_grad()
    )

    with context:

        for image1, image2, labels in loader:

            image1 = image1.to(device)
            image2 = image2.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            emb1, emb2 = model(image1, image2)

            loss = criterion(emb1, emb2, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * image1.size(0)

    return total_loss / len(loader.dataset)
    pass


def get_distances(model, loader, device):
    model.eval()

    distances_all = []
    labels_all = []

    with torch.no_grad():

        for image1, image2, labels in loader:

            image1 = image1.to(device)
            image2 = image2.to(device)

            emb1, emb2 = model(image1, image2)

            distances = F.pairwise_distance(emb1, emb2)

            distances_all.extend(distances.cpu().numpy())
            labels_all.extend(labels.numpy())

    return np.array(distances_all), np.array(labels_all)
    pass


def train_phase(
    model,
    optimizer,
    epochs,
    phase_name,
    best_val_loss,
    train_loader,
    val_loader,
    criterion,
    device,
    patience,
    model_dir
):
    train_history = []
    val_history = []

    # Mejor modelo de esta fase
    phase_best_loss = float("inf")
    phase_best_state = copy.deepcopy(model.state_dict())

    no_improvement = 0

    checkpoint_path = os.path.join(
        model_dir,
        "best_siamese_resnet50.pt"
    )

    for epoch in range(epochs):

        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        train_history.append(train_loss)
        val_history.append(val_loss)

        print(
            f"{phase_name} | "
            f"Epoch {epoch+1}/{epochs} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f}"
        )

        # Comprobar si mejora respecto a esta fase
        if val_loss < phase_best_loss:

            phase_best_loss = val_loss

            phase_best_state = copy.deepcopy(
                model.state_dict()
            )

            no_improvement = 0

            print("Mejor modelo de la fase actualizado.")

        else:
            no_improvement += 1

        # Comprobar si mejora el mejor modelo global
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Mejor modelo global guardado.")

        # Early stopping respecto a la mejor época de esta fase
        if no_improvement >= patience:

            print("Early stopping.")
            break

    # Recuperar los mejores pesos de esta fase
    model.load_state_dict(phase_best_state)

    print(
        f"Mejor validation loss de {phase_name}: "
        f"{phase_best_loss:.4f}"
    )

    return (
        model,
        best_val_loss,
        train_history,
        val_history
    )
    pass


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # 1. CONFIGURACION
    # ========================================================

    SEED = 42

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", device)

    DATA_DIR = "dataset"
    TRAIN_CSV = os.path.join(DATA_DIR, "pairs_train.csv")
    VAL_CSV = os.path.join(DATA_DIR, "pairs_val.csv")
    TEST_CSV = os.path.join(DATA_DIR, "pairs_test.csv")

    MODEL_DIR = "modelos"
    RESULTS_DIR = "resultados"

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    IMAGE_SIZE = 224
    BATCH_SIZE = 8

    EPOCHS_HEAD = 20
    EPOCHS_FINETUNE = 10

    LR_HEAD = 1e-4
    LR_BACKBONE = 1e-5
    LR_EMBEDDING = 1e-4

    WEIGHT_DECAY = 1e-4
    MARGIN = 1.0
    PATIENCE = 5

    NUM_WORKERS = 2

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
    # 3. CARGAR DATOS
    # ========================================================

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    for name, subset in [
        ("TRAIN", train_df),
        ("VALIDATION", val_df),
        ("TEST", test_df)
    ]:

        print(f"{name}: {len(subset)} parejas")

        required = {"image1", "image2", "label"}

        if not required.issubset(subset.columns):
            raise ValueError(f"Columnas incorrectas en {name}")

        if subset.empty:
            raise ValueError(f"{name} está vacío")

        if not set(subset["label"].unique()).issubset({0, 1}):
            raise ValueError("Las etiquetas deben ser 0 o 1")

        if subset["label"].nunique() != 2:
            raise ValueError(f"{name} necesita ambas etiquetas")

        for col in ["image1", "image2"]:

            subset[col] = subset[col].apply(
                lambda p: p if os.path.isabs(p)
                else os.path.join(DATA_DIR, p)
            )

            for path in subset[col]:

                if not os.path.isfile(path):
                    raise FileNotFoundError(path)

    print("Datos cargados correctamente.")

    # ========================================================
    # 4. COMPROBAR SEPARACION DE IMAGENES
    # ========================================================

    def get_images(subset):
        return set(subset["image1"]) | set(subset["image2"])

    assert get_images(train_df).isdisjoint(get_images(val_df))
    assert get_images(train_df).isdisjoint(get_images(test_df))
    assert get_images(val_df).isdisjoint(get_images(test_df))

    # ========================================================
    # 5. DATALOADERS
    # ========================================================

    train_dataset = SiameseDataset(train_df, transform)
    val_dataset = SiameseDataset(val_df, transform)
    # test_dataset = SiameseDataset(test_df, transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=BATCH_SIZE,
    #     shuffle=False,
    #     num_workers=NUM_WORKERS,
    #     pin_memory=torch.cuda.is_available()
    # )

    # ========================================================
    # 6. CREAR MODELO
    # ========================================================

    model = SiameseNetwork().to(device)

    criterion = ContrastiveLoss(MARGIN)

    # ========================================================
    # 7. FASE 1: ENTRENAR EMBEDDING
    # ========================================================

    print("\n========== FASE 1 ==========")

    optimizer = optim.AdamW(
        model.embedding.parameters(),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")

    model, best_val_loss, train_h1, val_h1 = train_phase(
        model=model,
        optimizer=optimizer,
        epochs=EPOCHS_HEAD,
        phase_name="EMBEDDING",
        best_val_loss=best_val_loss,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        patience=PATIENCE,
        model_dir=MODEL_DIR
    )

    # ========================================================
    # 8. FASE 2: FINE-TUNING
    # ========================================================

    print("\n========== FASE 2 ==========")

    for param in model.backbone.parameters():
        param.requires_grad = False

    for param in model.backbone.layer4.parameters():
        param.requires_grad = True

    for param in model.embedding.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        [
            {
                "params": model.backbone.layer4.parameters(),
                "lr": LR_BACKBONE
            },
            {
                "params": model.embedding.parameters(),
                "lr": LR_EMBEDDING
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    model, best_val_loss, train_h2, val_h2 = train_phase(
        model=model,
        optimizer=optimizer,
        epochs=EPOCHS_FINETUNE,
        phase_name="FINE-TUNING",
        best_val_loss=best_val_loss,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        patience=PATIENCE,
        model_dir=MODEL_DIR
    )

    # ========================================================
    # 9. RECUPERAR MEJOR MODELO GLOBAL
    # ========================================================

    checkpoint_path = os.path.join(
        MODEL_DIR,
        "best_siamese_resnet50.pt"
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            "No se ha encontrado el mejor modelo guardado."
        )

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": IMAGE_SIZE,
            "embedding_dim": 128,
            "margin": MARGIN,
            "weights": "IMAGENET1K_V2",
            "seed": SEED
        },
        os.path.join(
            MODEL_DIR,
            "siamese_checkpoint.pt"
        )
    )

    print("Mejor modelo global recuperado correctamente.")

    # ========================================================
    # 10. CURVAS DE ENTRENAMIENTO
    # ========================================================

    train_history = train_h1 + train_h2
    val_history = val_h1 + val_h2

    plt.figure(figsize=(10, 5))

    plt.plot(train_history, label="Training Loss")
    plt.plot(val_history, label="Validation Loss")

    plt.xlabel("Época")
    plt.ylabel("Contrastive Loss")

    plt.title("Entrenamiento Siamese ResNet50")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "training_curves.png"
        ),
        dpi=300
    )

    plt.show()

    # ========================================================
    # 11. CALIBRACION CON VALIDACION
    # ========================================================

    val_distances, val_labels = get_distances(
        model,
        val_loader,
        device
    )

    if len(np.unique(val_labels)) != 2:
        raise ValueError(
            "La validación necesita parejas positivas y negativas."
        )

    calibrator = LogisticRegression(
        random_state=SEED,
        max_iter=1000
    )

    calibrator.fit(
        val_distances.reshape(-1, 1),
        val_labels
    )

    positive_class_index = np.where(
        calibrator.classes_ == 1
    )[0][0]

    val_probabilities = calibrator.predict_proba(
        val_distances.reshape(-1, 1)
    )[:, positive_class_index]

    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.linspace(0.05, 0.95, 181):

        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            val_labels,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    print("\n========== CALIBRACIÓN ==========")

    print("Mejor F1 en validación:", best_f1)
    print("Umbral seleccionado:", best_threshold)

    # ========================================================
    # 12. GUARDAR CALIBRADOR
    # ========================================================

    joblib.dump(
        {
            "calibrator": calibrator,
            "threshold": best_threshold
        },
        os.path.join(
            MODEL_DIR,
            "calibration.pkl"
        )
    )

    print("Calibrador guardado correctamente.")

    # ========================================================
    # 13. FINAL
    # ========================================================

    print("\n========== ENTRENAMIENTO FINALIZADO ==========")

    print("Mejor validation loss:", best_val_loss)
    print("Umbral seleccionado:", best_threshold)

    print("Modelo guardado en:", MODEL_DIR)
    print("Calibrador guardado en:", MODEL_DIR)
    print("Curvas guardadas en:", RESULTS_DIR)


# ============================================================
# EJECUCION PRINCIPAL
# ============================================================

if __name__ == "__main__":
    main()