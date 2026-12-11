# Clasificación automática de razas de gatos con redes neuronales: de la MLP y la CNN al transfer learning

**Evaluación Final Transversal · TLY1102 Técnicas Avanzadas de Machine Learning I · Duoc UC**
**Autores:** Karla Hoch y Sebastián Huaiquimilla · **Docente:** Ignacio Meza

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karlahp/eft-razas-gatos/blob/main/notebooks/EFT_Pipeline_Razas_Gatos.ipynb)

Este repositorio contiene un pipeline de aprendizaje profundo que clasifica cinco razas de gatos visualmente parecidas a partir de una fotografía. Compara tres enfoques (una MLP, una CNN y un modelo con transfer learning) con el mismo protocolo de validación.

---

## 1. Descripción del problema de negocio

Una clínica veterinaria quiere agilizar el registro de sus pacientes. A partir de una fotografía de un gato, el sistema propone su **raza** para prellenar la ficha clínica, y el personal confirma o corrige. Es una herramienta de **apoyo con revisión humana obligatoria**, no una decisión automática ni un diagnóstico.

## 2. Objetivos del proyecto

1. Construir un pipeline modular y reproducible: carga de datos, EDA, preprocesamiento, modelos, regularización, validación cruzada, optimización, evaluación final y auditoría.
2. Evaluar cada configuración con validación cruzada estratificada de 5 folds, reportando media ± desviación estándar.
3. Comparar una MLP, una CNN y un modelo con transfer learning (EfficientNetB0), y justificar cuál es el mejor.
4. Evaluar si el transfer learning supera el límite que imponen los pocos datos por raza (unas 125 imágenes de entrenamiento por raza).
5. Analizar los errores del modelo y dejar evidencia de su funcionamiento sobre imágenes de prueba.

## 3. KPIs

| KPI | Meta | Tipo | Origen de la meta |
|---|---|---|---|
| F1 macro en prueba | ≥ 0,40 | Principal | El doble del azar (0,20 con 5 razas balanceadas) |
| Recall de la raza peor reconocida | ≥ 0,20 | Secundario | Nivel del azar para cada raza |
| Accuracy | Sin meta | Complementaria | Referencia |

Las metas son umbrales técnicos de referencia, mantenidos desde las entregas anteriores para poder comparar. No se derivaron de un costo ni de un beneficio medido en la clínica.

## 4. Fuentes de datos

**Oxford-IIIT Pet Dataset** (Parkhi et al., 2012): 7.349 imágenes de 37 razas de perros y gatos, con variabilidad de iluminación, postura y fondo, y máscaras del animal. El notebook lo descarga automáticamente desde el sitio oficial del Oxford VGG (ver `data/README.md`). Los pesos preentrenados de **EfficientNetB0** provienen de ImageNet (incluidos en Keras).

## 5. Preparación y análisis exploratorio de los datos (EDA)

### Variante propia del problema

| Elemento | Decisión |
|---|---|
| Clases | 5 razas de gatos parecidas: Birman, Ragdoll, Siamese, Persian y Maine_Coon |
| Reducción controlada | 184 imágenes por raza, 920 en total |
| Semilla | 2604 para la partición y los folds; semillas 101 a 105 para el entrenamiento final |
| Partición | 138 imágenes de prueba (15%) separadas antes de cualquier análisis; 782 de desarrollo con validación cruzada de 5 folds (≈625 entrenan y ≈157 validan por fold) |
| Evaluación final | 644 entrenamiento, 138 validación (solo para Early Stopping) y 138 prueba |

### Hallazgos del EDA
Clases balanceadas; variaciones de pose, iluminación y fondo; sin imágenes dañadas, duplicados ni datos faltantes.

### Transformaciones
- **MLP y CNN:** redimensionado a 64x64 píxeles RGB y escala 0–1, con estadísticas calculadas solo con el entrenamiento (sin filtración hacia validación ni prueba).
- **Transfer learning:** redimensionado a 224x224 píxeles; EfficientNetB0 incluye su propia normalización.
- **Aumento de datos** (volteos, rotaciones pequeñas y desplazamientos, solo en entrenamiento): se probó en la MLP y la CNN; la CNN final quedó sin aumento. El transfer learning no usa aumento.

## 6. Metodología (CRISP-DM)

| Fase | Qué se hizo | Sección del notebook |
|---|---|---|
| Comprensión del negocio | Problema, objetivos y KPIs | 1 |
| Comprensión de los datos | Carga, balance, ejemplos, calidad y cifras por partición | 2, 5 y 6.1 |
| Preparación de los datos | Muestreo, prueba separada, folds, tensores a 64 px y características a 224 px | 3, 4, 6 y 7b |
| Modelado | MLP, CNN y transfer learning | 7 y 7b |
| Evaluación | Validación cruzada, optimización, prueba final, auditoría, explicabilidad y comparación | 8 a 14 |
| Despliegue (propuesta) | Uso con abstención y revisión humana | 14 a 16 |

![Metodología CRISP-DM](images/06_crisp_dm.png)

## 7. Desarrollo de los modelos

| Modelo | Arquitectura | Parámetros entrenables |
|---|---|---|
| **MLP** | Aplana la imagen (64x64x3 = 12.288 valores) → capa densa de 128 neuronas con ReLU → Dropout 0,3 → salida softmax de 5 razas | 1.573.644 |
| **CNN** | 3 bloques Conv 3x3 + MaxPooling (32, 64 y 128 filtros) → promedio global → capa densa de 64 neuronas → Dropout 0,3 → salida softmax | 101.836 |
| **Transfer learning** | Imagen 224x224 → **EfficientNetB0 congelada** (ImageNet) → vector de 1.280 números → cabeza entrenada: capa de 128 neuronas, Dropout 0,5, L2 de 1e-4 → softmax | 164.613 (solo la cabeza) |

Entrenamiento común: entropía cruzada, optimizador Adam, lotes de 32 imágenes y Early Stopping con restauración de la mejor época. Como la base del transfer learning está congelada, sus características se calculan una sola vez y solo se entrena la cabeza.

![Cómo funciona el transfer learning](images/21_como_funciona_transfer_learning.png)

## 8. Optimización de hiperparámetros y técnicas aplicadas

Se varió **un factor a la vez** y se eligió por F1 medio en validación cruzada (si había configuraciones a menos de 0,01, la de menor desviación).

| Modelo | Factores variados | Configuración elegida | F1 en validación cruzada |
|---|---|---|---|
| MLP | learning rate, neuronas, Dropout, aumento | `MLP_lr1e-3` | 0,407 ± 0,039 |
| CNN | learning rate, Dropout, aumento | `CNN_sin_aumento` | 0,475 ± 0,058 |
| Transfer learning | Dropout y capa oculta | `TL_dropout0.5` | 0,904 ± 0,015 |

### ¿Qué técnica de regularización fue más efectiva?

| Técnica | MLP | CNN | Lectura |
|---|---|---|---|
| Aumento de datos | Ayuda (F1 0,359 → 0,387) | Perjudica (quitarlo sube el F1 de 0,386 a 0,475) | Mayor efecto, pero depende de la arquitectura |
| Early Stopping | Efecto marginal | Útil: evita que la pérdida de validación suba de 1,24 a 1,72 | Más útil en la CNN |
| Dropout | Efecto modesto | Efecto modesto | 0,3 fue el mejor en ambas |
| L2 (1e-4) | +0,013 | +0,009 | Efecto pequeño |
| Batch Normalization | +0,023 | −0,092 | Depende de la arquitectura (resultado exploratorio) |

La mayor mejora de generalización no vino de una técnica de regularización, sino del **transfer learning**: la caída entre validación cruzada y prueba fue de 0,031 en el transfer learning y de 0,099 en la CNN.

## 9. Evaluación de resultados

### Hallazgo central: la CNN rinde igual que la MLP, pero es mucho más inestable

| Validación cruzada (base) | F1 macro |
|---|---|
| MLP | 0,387 ± 0,022 |
| CNN | 0,386 ± 0,079 |

El promedio es el mismo, pero la CNN varía **3,6 veces más** entre folds (de 0,262 a 0,467). En prueba ocurre lo mismo (0,053 contra 0,013). Con unas 125 imágenes por raza, una CNN entrenada desde cero depende demasiado de qué imágenes le tocan.

![Dispersión de los tres modelos](images/09_comparacion_dispersion_tres_modelos.png)

### Resultados en el conjunto de prueba (138 imágenes, 5 semillas)

| Modelo | F1 macro | Accuracy | ROC-AUC | Recall mínimo |
|---|---|---|---|---|
| MLP | 0,376 ± 0,013 | 0,378 ± 0,013 | 0,704 ± 0,018 | 0,259 ± 0,045 |
| CNN | 0,376 ± 0,053 | 0,386 ± 0,046 | 0,742 ± 0,022 | 0,206 ± 0,075 |
| **Transfer learning** | **0,873 ± 0,013** | **0,874 ± 0,013** | **0,984 ± 0,004** | **0,764 ± 0,036** |

El transfer learning cumple ambos KPIs en las 5 semillas. La diferencia de casi 0,50 en F1 es mucho mayor que el error de medición de un test de 138 imágenes (unos 0,03). Los valores de la MLP y la CNN provienen de la corrida completa del EP3 (secciones 9, 10 y 14 del notebook).

### Evidencia de funcionamiento

El prototipo (`predecir_imagen`) recibe una fotografía y devuelve las razas más probables con su probabilidad.

![Predicciones sobre imágenes de prueba](images/10_tl_predicciones_prueba.png)

### Análisis de errores

En la semilla 101 el modelo acierta 123 de 138 imágenes. Los errores se concentran en **Birman, Ragdoll y Siamese** (razas de patrón colorpoint); la confusión más frecuente es Birman con Ragdoll, el mismo grupo que ya confundían la MLP y la CNN. También confunde Maine_Coon naranjas con Persian. Se equivoca con mucha confianza (varios errores sobre 93%).

![Matriz de confusión del transfer learning](images/08_transfer_learning_matriz_confusion.png)

![Errores con mayor confianza](images/11_tl_errores_prueba.png)

## 10. Conclusiones, limitaciones y recomendaciones para el negocio

**Conclusiones.**
1. Con unas 125 imágenes por raza, la MLP y la CNN no alcanzan el KPI (F1 de 0,376); la CNN además es inestable.
2. El transfer learning con EfficientNetB0 llega a un F1 de 0,873 y cumple ambos KPIs en las 5 semillas.

**Recomendación.** Usar el transfer learning con la cabeza `TL_dropout0.5`, **siempre con revisión humana obligatoria**, porque se equivoca con alta confianza.

**Limitaciones.**
- La comparación mezcla arquitectura, resolución (224 contra 64 px) y preentrenamiento.
- El conjunto de prueba es pequeño (138 imágenes) y el transfer learning no usa aumento de datos.
- No se aplicaron Grad-CAM, la prueba de fondo ni la abstención al transfer learning.
- El sistema solo conoce 5 razas y no reconoce gatos mestizos ni de otras razas.
- Los KPIs son umbrales técnicos, no medidos en la clínica.

**Siguientes pasos.** Afinar (*fine-tuning*) las últimas capas de la red preentrenada, aplicar aumento de datos con el modelo preentrenado, auditar con Grad-CAM, calibrar las probabilidades, agregar una clase "otra / mestizo" y evaluar con un conjunto de prueba externo.

## 11. Trazabilidad

| Etapa | Qué se hizo |
|---|---|
| EP1 | MLP sobre 5 razas de gatos balanceadas (línea base) |
| EP2 | CNN comparada con la MLP |
| EP3 | Pipeline integrado: validación cruzada, regularización, auditoría y explicabilidad |
| EFT | Se aplicó la retroalimentación: (1) la dispersión de la CNN al frente de la conclusión, (2) transfer learning con EfficientNetB0, (3) cifras del dataset por partición. Además, predicciones sobre imágenes de prueba y análisis de errores |

## 12. Estructura del repositorio

```
eft-razas-gatos/
├── README.md
├── notebooks/
│   └── EFT_Pipeline_Razas_Gatos.ipynb   # notebook ejecutable con el desarrollo completo
├── data/
│   └── README.md                        # el dataset se descarga automáticamente
├── models/                              # modelos guardados (.keras)
├── images/                              # figuras generadas por el notebook
└── resultados/                          # tablas de resultados (.csv)
```

## 13. Cómo reproducir

1. Abrir el notebook en Google Colab (botón de arriba) con el repositorio como directorio de trabajo.
2. Ejecutar las celdas en orden. El dataset se descarga solo.
3. La corrida completa (validación cruzada y búsquedas de la MLP y la CNN) tarda varias horas en CPU. Las secciones del transfer learning (6.1 y 7b) tardan unos minutos, porque las características de EfficientNetB0 se calculan una sola vez y se guardan en `resultados/`.
4. Los resultados de la MLP y la CNN que se usan en la comparación final se tomaron de la corrida completa del EP3 y están marcados como valores de referencia en el notebook (sección 14.1c).

Entorno de referencia: Python 3.13, TensorFlow 2.21. Semillas fijas (2604 y 101 a 105); otros entornos pueden producir pequeñas variaciones.
