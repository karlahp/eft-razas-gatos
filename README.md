# Pipeline de clasificación de razas de gatos similares

**Evaluación Final Transversal (EFT) – Técnicas Avanzadas de Machine Learning**

| | |
|---|---|
| **Autores** | Karla Hoch · Sebastián Huaiquimilla |
| **Docente** | Ignacio Meza |
| **Fecha** | 11-12-2026 |
| **Dataset** | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) |
| **Notebook principal** | [`notebooks/EFT_Pipeline_Razas_Gatos.ipynb`](notebooks/EFT_Pipeline_Razas_Gatos.ipynb) |

---

## 1. Descripción del proyecto

¿Puede un pipeline de aprendizaje profundo clasificar razas de gatos a partir de imágenes?

Este proyecto desarrolla y evalúa un pipeline completo para clasificar **cinco razas de gatos visualmente parecidas** (Birman, Ragdoll, Siamese, Persian y Maine Coon), pensado como **herramienta de apoyo al registro veterinario** que facilite una primera identificación (siempre con confirmación humana).

El EFT continúa el trabajo de la EP3, donde se comparó una MLP con una CNN (F1 macro cercano a 0,40). En esta etapa se agregan dos mejoras:

1. **Transfer learning:** EfficientNetB0 preentrenada en ImageNet, con base congelada y cabeza de clasificación propia.
2. **Evaluación más profunda del modelo:** predicciones sobre imágenes de prueba, análisis de errores y revisión de la distribución del dataset.

### KPIs

| KPI | Meta |
|---|---|
| F1 macro (test) | ≥ 0,40 |
| Recall mínimo (peor raza) | ≥ 0,20 |
| Accuracy | Métrica complementaria |

El azar con 5 razas balanceadas equivale a una accuracy de 0,20.

---

## 2. Dataset y variante propia

- **Oxford-IIIT Pet:** 7.349 imágenes anotadas de 37 razas de perros y gatos. Incluye *trimaps* (animal, fondo y borde), que se usan en la auditoría de explicabilidad.
- **Variante propia:** 10 razas de gatos divididas en dos subconjuntos, con **184 imágenes por raza**:
  - **PARECIDAS:** Birman, Ragdoll, Siamese, Persian, Maine Coon (**subconjunto principal de los experimentos**).
  - **DISTINTAS:** Bombay, Sphynx, Russian Blue, Bengal, Abyssinian.
- **Subconjunto de trabajo (PARECIDAS):** 920 imágenes → 782 de desarrollo (validación cruzada) y 138 de prueba, con partición estratificada 70 / 15 / 15 (semilla 2604). El conjunto de prueba se reservó antes de cualquier análisis.
- **Calidad de datos:** clases balanceadas, sin imágenes dañadas, duplicadas ni datos faltantes.

> El dataset **no está incluido en el repositorio**. El notebook lo descarga automáticamente desde el sitio oficial del Oxford VGG (ver `data/README.md`).

---

## 3. Metodología (CRISP-DM)

![Metodología CRISP-DM](images/06_crisp_dm.png)

Etapas del pipeline:

1. **Carga de datos:** descarga y lectura de `list.txt` (raza y especie por imagen).
2. **Partición y validación cruzada:** test separado + 5 folds estratificados sobre desarrollo.
3. **Preprocesamiento:** imágenes RGB; 64×64 px para MLP y CNN (normalización ajustada solo con entrenamiento) y 224×224 px para EfficientNetB0.
4. **EDA:** balance de clases, calidad de datos, dimensiones y proporciones.
5. **Modelos:** MLP, CNN y transfer learning.
6. **Entrenamiento y validación cruzada** con Early Stopping.
7. **Optimización de hiperparámetros:** un factor a la vez (learning rate, dropout, aumento de datos); selección por F1 macro medio con regla fijada antes de ejecutar.
8. **Evaluación final en test** con 5 semillas.
9. **Auditoría y XAI:** matrices de confusión, métricas por raza, Grad-CAM, prueba de fondo, abstención.
10. **Comparación final** de los tres modelos y recomendación.

---

## 4. Modelos

| Modelo | Entrada | Descripción | Parámetros |
|---|---|---|---|
| **MLP** | 64×64×3 | Aplana la imagen (12.288 valores) → Dense 128 (ReLU) → Dropout 0,3 → Softmax (5) | 1.573.644 |
| **CNN** | 64×64×3 | 3 bloques Conv 3×3 + MaxPool (32, 64, 128 filtros) → Global Average Pooling → Dense 64 → Dropout 0,3 → Softmax (5). Configuración elegida: **sin aumento de datos**, lr = 0,001 | 101.836 |
| **Transfer learning** | 224×224×3 | EfficientNetB0 (ImageNet, **congelada**) extrae un vector de 1.280 valores; solo se entrena la cabeza de clasificación | — |

Entrenamiento: entropía cruzada, optimizador Adam, lotes de 32 imágenes, Early Stopping sobre la pérdida de validación.

![Cómo funciona el transfer learning](images/21_como_funciona_transfer_learning.png)

---

## 5. Resultados

### Validación cruzada (5 folds)

| Configuración | F1 macro |
|---|---|
| MLP base | 0,387 ± 0,022 |
| CNN base | 0,386 ± 0,079 |
| MLP elegida (`MLP_lr1e-3`) | 0,407 ± 0,039 |
| CNN elegida (`CNN_sin_aumento`) | 0,475 ± 0,058 |

El aumento de datos ayudó a la MLP, pero perjudicó a la CNN. L2 cambió poco y Batch Normalization tuvo efectos opuestos según el modelo (experimento exploratorio, una semilla).

![Curvas de aprendizaje del transfer learning](images/07_transfer_learning_curvas_cv.png)

### Evaluación final en test (138 imágenes, promedio ± desv. estándar en 5 semillas)

| Modelo | F1 macro | Accuracy | ROC-AUC | Recall mínimo | ¿Cumple KPIs? |
|---|---|---|---|---|---|
| MLP | 0,376 ± 0,013 | 0,378 ± 0,013 | 0,704 ± 0,018 | 0,259 ± 0,045 | F1: no · Recall: sí |
| CNN | 0,376 ± 0,053 | 0,386 ± 0,046 | 0,742 ± 0,022 | 0,206 ± 0,075 | F1: no · Recall: sí (justo) |
| **Transfer learning (EfficientNetB0)** | **0,873 ± 0,013** | **0,874 ± 0,013** | **0,984 ± 0,004** | **0,764** (promedio) | **Sí, en las 5 semillas** |

Con transfer learning, el menor F1 entre semillas fue 0,861 (el mejor, 0,892, en la semilla 101).

![Matriz de confusión del transfer learning](images/08_transfer_learning_matriz_confusion.png)

![Predicciones sobre imágenes de prueba](images/10_tl_predicciones_prueba.png)

![Errores sobre imágenes de prueba](images/11_tl_errores_prueba.png)

---

## 6. Auditoría del modelo (MLP y CNN)

- **Errores por raza:** en la CNN, el recall fue 0,25 para Birman y 0,54 para Ragdoll. La CNN predijo Ragdoll en el 32 % de los casos aunque esa raza representa el 20 %, y confundió razas visualmente parecidas.
- **Atención del modelo (Grad-CAM / saliencia):** el animal ocupa el 49,4 % de la imagen y la atención cayó allí en un 54,0 % (CNN) y 52,4 % (MLP): apenas más de lo esperable si se mirara toda la imagen por igual. Grad-CAM no demuestra causalidad.
- **Prueba de fondo:** usando solo el fondo, la accuracy fue 0,235 (MLP) y 0,245 (CNN), cerca del azar (0,20). No hay evidencia clara de que dependan del fondo como atajo.
- **Uso responsable (abstención):** respondiendo solo la mitad de los casos, la accuracy sube a 0,429 (MLP) y 0,443 (CNN). La mejora es limitada y se requiere confirmación humana.

---

## 7. Conclusiones

- Se construyó un pipeline integrado que cubre preparación de datos, modelado, validación, optimización, evaluación final y auditoría.
- Con imágenes de 64×64 y modelos entrenados desde cero, **MLP y CNN no alcanzan el KPI de F1 ≥ 0,40** en test (ambas 0,376); clasificar razas parecidas es difícil con pocos datos.
- **El transfer learning con EfficientNetB0 mejora el desempeño de forma muy marcada** (F1 macro 0,873) y cumple ambos KPIs en las cinco semillas.
- Aun así, el sistema debe usarse como **apoyo**, con confirmación humana ante dudas.

### Limitaciones

- Conjunto de prueba pequeño (138 imágenes): una sola imagen mueve el recall de una raza cerca de 3 puntos.
- La búsqueda de hiperparámetros usó una semilla y los mismos folds de selección; las diferencias no se sometieron a pruebas inferenciales.
- Los resultados de MLP y CNN provienen de la corrida completa de la EP3; las secciones de transfer learning se ejecutaron después, con las mismas particiones, semillas y folds. Otros entornos pueden producir variaciones.
- Solo se trabajó con 5 de las 37 razas del dataset y 184 imágenes por raza.

---

## 8. Estructura del repositorio

```
eft-razas-gatos/
├── data/                  # Instrucciones del dataset (se descarga automáticamente)
├── images/                # Figuras generadas por el notebook
├── models/                # Modelos entrenados (.keras)
├── notebooks/
│   └── EFT_Pipeline_Razas_Gatos.ipynb
├── resultados/            # Tablas CSV y características exportadas
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 9. Cómo ejecutarlo

### Requisitos

- Python 3.10 o superior (el notebook se ejecutó con Python 3.13 y TensorFlow 2.21).
- Conexión a internet (descarga del dataset y de los pesos de ImageNet).
- Se recomienda GPU para el transfer learning; el entrenamiento completo de MLP y CNN en CPU es costoso (varias horas en total).

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/<usuario>/eft-razas-gatos.git
cd eft-razas-gatos

# 2. (Opcional) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Abrir el notebook y ejecutar todas las celdas en orden
jupyter notebook notebooks/EFT_Pipeline_Razas_Gatos.ipynb
```

También puede abrirse en **Google Colab** o **GitHub Codespaces**.

### Dónde queda cada cosa

- **Dataset:** se descarga a `data/oxford_pets/` (en Colab, a `/content/oxford_pets`). Para cambiar la ubicación, define la variable de entorno `OXFORD_PETS_DIR`.
- **Figuras:** `images/` · **Modelos:** `models/` · **Tablas y características:** `resultados/`.
- **Checkpoint opcional:** si existe uno compatible, el notebook reanuda resultados en lugar de volver a entrenar. Se puede indicar la carpeta con `EP3_BACKUP_DIR`.

### Reproducibilidad

| Elemento | Valor |
|---|---|
| Semilla de partición y de folds | 2604 |
| Semillas de evaluación final | 101, 102, 103, 104, 105 |
| Folds de validación cruzada | 5 (estratificados) |

---

## 10. Dependencias

Ver [`requirements.txt`](requirements.txt): TensorFlow ≥ 2.16, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Seaborn, Pillow e IPython.

---

## 11. Referencias

- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). *Cats and Dogs*. IEEE CVPR. Dataset Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Tan, M., Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- Documentación de TensorFlow / Keras: https://www.tensorflow.org/
