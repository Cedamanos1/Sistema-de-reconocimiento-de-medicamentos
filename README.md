# Modelo estadístico para un sistema de recomendación de medicamentos con preservación de la privacidad 💊🤖

Este repositorio contiene el código, datos y artefactos del proyecto:

> **“Modelo estadístico para un sistema de reconocimiento/recomendación de medicamentos con preservación de la privacidad”**

El objetivo es construir un prototipo de sistema que, a partir de datos clínicos anonimizados, recomiende medicamentos de forma **segura**, **interpretables** y respetando la **privacidad del paciente** mediante técnicas de anonimización (k-anonimidad, l-diversidad) y cifrado básico (hashing).

---

## 1. Objetivos del proyecto

- Desarrollar un **modelo estadístico de recomendación de medicamentos** a partir de un dataset médico.
- Aplicar un **protocolo de anonimización** de datos que reduzca el riesgo de reidentificación.
- Evaluar el **equilibrio privacidad–utilidad**: mantener una exactitud aceptable después de anonimizar los datos.
- Implementar un **prototipo ejecutable** (notebook y scripts Python) que pueda extenderse a una API o app web.

---

## 2. Descripción general del sistema

El sistema sigue un flujo en tres grandes etapas:

1. **Preparación y anonimización de datos**
   - Limpieza de valores nulos (mediana/moda).
   - Normalización de texto (minúsculas, espacios, etc.).
   - Codificación de variables categóricas con `LabelEncoder`.
   - Escalado de variables numéricas con `StandardScaler`.
   - Aplicación de criterios de anonimización (agrupación, generalización, etc.).

2. **Entrenamiento del modelo**
   - Uso de un **Random Forest Classifier** como modelo principal.
   - División del dataset en **train/test** (por ejemplo, 80 % / 20 %).
   - Validación mediante **cross-validation**.
   - Cálculo de métricas de rendimiento (accuracy, precision, recall, F1 por clase).
   - Generación de matriz de confusión e importancia de características.

3. **Predicción y recomendación**
   - Carga del modelo entrenado serializado (`medical_model.pkl`).
   - Ingreso de nuevos datos de paciente.
   - Predicción del medicamento recomendado.
   - Posibilidad de mostrar **probabilidad/confianza** y un **Top-N** de alternativas.

---

## 3. Estructura sugerida del repositorio

> Ajusta esta estructura a cómo tengas organizado tu proyecto.  

```text
.
├── data/
│   ├── medical_data.csv             # Dataset original (anonimizado)
│   └── medical_preprocessed.csv     # Dataset ya preprocesado
├── notebooks/
│   └── ProyectoIA.ipynb             # Notebook completo del proyecto
├── src/
│   ├── preprocesamiento_medical_dataset.py        # Pipeline de limpieza y normalización
│   └── entrenamiento_random_forest_medico.py      # Entrenamiento y evaluación del modelo
├── models/
│   └── medical_model.pkl            # Modelo entrenado serializado
└── README.md
