# Comparación de banderas mediante una red neuronal siamesa

Este proyecto desarrolla un sistema de comparación de imágenes de banderas mediante Deep Learning, utilizando una arquitectura neuronal siamesa basada en ResNet50 y técnicas de Transfer Learning.

El objetivo es determinar si dos imágenes de banderas presentan similitudes visuales, aprendiendo representaciones numéricas que permitan compararlas mediante una distancia en un espacio de características.

## Arquitectura

El modelo utiliza una red neuronal siamesa formada por dos ramas que comparten los mismos pesos.

Cada imagen pasa por una ResNet50 preentrenada en ImageNet, que actúa como extractor de características visuales y genera un vector de 2048 dimensiones.

Posteriormente, una red de embedding transforma estas características en vectores de 128 dimensiones mediante la siguiente estructura:
- Linear: 2048 → 256.
- ReLU.
- Dropout: 0.2.
- Linear: 256 → 128.
- Normalización L2.

La similitud entre ambas imágenes se calcula mediante la distancia euclídea entre sus embeddings.

## Entrenamiento

El entrenamiento se realiza en dos fases:

- **Entrenamiento del embedding**: se mantiene congelada ResNet50 y se entrenan únicamente las capas de embedding.
- **Fine-tuning**: se descongela la última etapa de ResNet50 (layer4) y se continúa el entrenamiento junto con las capas de embedding.

Se utiliza **Contrastive Loss** para acercar las representaciones de parejas similares y alejar las de parejas diferentes.

La optimización se realiza mediante **AdamW**, incorporando **Early Stopping** y selección del mejor modelo según la pérdida de validación.

## Calibración y clasificación

Una vez entrenada la red siamesa, se utiliza un **modelo de regresión logística** para transformar las distancias euclídeas en probabilidades estimadas de similitud.

El **umbral de decisión** se selecciona utilizando la **métrica F1** sobre el conjunto de validación.

## Tecnologías utilizadas
- Python
- PyTorch
- Torchvision
- ResNet50
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Resultados
El sistema permite comparar dos imágenes de banderas y estimar la probabilidad de que pertenezcan a la misma clase de similitud visual.
