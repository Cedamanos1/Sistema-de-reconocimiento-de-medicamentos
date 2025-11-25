import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Cargar el dataset desde Google Drive
ruta = r"/content/drive/MyDrive/Data-set/medical data.csv"
df = pd.read_csv(ruta)

print("=" * 60)
print("INFORMACIÓN INICIAL DEL DATASET")
print("=" * 60)
print(f"\nDimensiones: {df.shape}")
print(f"\nColumnas: {df.columns.tolist()}")
print(f"\nPrimeras filas:\n{df.head()}")
print(f"\nInformación del dataset:\n{df.info()}")
print(f"\nValores nulos:\n{df.isnull().sum()}")

# 1. LIMPIEZA DE DATOS
print("\n" + "=" * 60)
print("1. LIMPIEZA DE DATOS")
print("=" * 60)

# Eliminar duplicados
duplicados_antes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Duplicados eliminados: {duplicados_antes}")

# Manejo de valores nulos
print(f"\nValores nulos por columna:")
print(df.isnull().sum())

# Rellenar valores nulos según el tipo de columna
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['float64', 'int64']:
            # Para columnas numéricas, usar la mediana
            df[col].fillna(df[col].median(), inplace=True)
            print(f"  {col}: rellenado con mediana")
        else:
            # Para columnas categóricas, usar la moda
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"  {col}: rellenado con moda")

# 2. NORMALIZACIÓN DE TEXTO
print("\n" + "=" * 60)
print("2. NORMALIZACIÓN DE TEXTO")
print("=" * 60)

# Normalizar columnas de texto (lowercase, strip)
text_columns = df.select_dtypes(include=['object']).columns
for col in text_columns:
    df[col] = df[col].astype(str).str.lower().str.strip()
    print(f"  {col}: normalizado a minúsculas y sin espacios")

# 3. CODIFICACIÓN DE VARIABLES CATEGÓRICAS
print("\n" + "=" * 60)
print("3. CODIFICACIÓN DE VARIABLES CATEGÓRICAS")
print("=" * 60)

df_encoded = df.copy()
label_encoders = {}

categorical_columns = df_encoded.select_dtypes(include=['object']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le
    print(f"  {col}: {len(le.classes_)} clases únicas")
    print(f"    Clases: {le.classes_[:5]}..." if len(le.classes_) > 5 else f"    Clases: {le.classes_}")

# 4. NORMALIZACIÓN DE VARIABLES NUMÉRICAS
print("\n" + "=" * 60)
print("4. NORMALIZACIÓN DE VARIABLES NUMÉRICAS")
print("=" * 60)

# Identificar columnas numéricas
numeric_columns = df_encoded.select_dtypes(include=['int64', 'float64']).columns
numeric_columns = [col for col in numeric_columns if not col.endswith('_encoded')]

if len(numeric_columns) > 0:
    # StandardScaler (media=0, desviación estándar=1)
    scaler_standard = StandardScaler()
    df_standard = df_encoded.copy()
    df_standard[numeric_columns] = scaler_standard.fit_transform(df_encoded[numeric_columns])

    # MinMaxScaler (rango 0-1)
    scaler_minmax = MinMaxScaler()
    df_minmax = df_encoded.copy()
    df_minmax[numeric_columns] = scaler_minmax.fit_transform(df_encoded[numeric_columns])

    print(f"\nColumnas numéricas normalizadas: {numeric_columns.tolist()}")
    print("\nEstadísticas ANTES de normalización:")
    print(df_encoded[numeric_columns].describe())

    print("\nEstadísticas DESPUÉS de StandardScaler:")
    print(df_standard[numeric_columns].describe())

    print("\nEstadísticas DESPUÉS de MinMaxScaler:")
    print(df_minmax[numeric_columns].describe())
else:
    print("No se encontraron columnas numéricas para normalizar")
    df_standard = df_encoded.copy()
    df_minmax = df_encoded.copy()

# 5. GUARDAR DATASET PROCESADO EN GOOGLE DRIVE
print("\n" + "=" * 60)
print("5. GUARDANDO DATASET PROCESADO")
print("=" * 60)

# Definir la ruta de salida en Google Drive
output_path = "/content/drive/MyDrive/Data-set/medical_preprocessed.csv"

# Decidir qué versión guardar (por defecto: con encoding y escalado si hay columnas numéricas)
if len(numeric_columns) > 0:
    # Guardar la versión con StandardScaler (más común en ML)
    df_standard.to_csv(output_path, index=False)
    print(f"✓ Dataset normalizado guardado en: {output_path}")
    print("  Versión: Con codificación categórica y StandardScaler")
else:
    # Si no hay columnas numéricas, guardar solo con encoding
    df_encoded.to_csv(output_path, index=False)
    print(f"✓ Dataset normalizado guardado en: {output_path}")
    print("  Versión: Con codificación categórica")

# 6. RESUMEN FINAL
print("\n" + "=" * 60)
print("6. RESUMEN FINAL")
print("=" * 60)
print(f"\nDimensiones finales: {df_standard.shape if len(numeric_columns) > 0 else df_encoded.shape}")
print(f"Total de filas procesadas: {len(df_standard if len(numeric_columns) > 0 else df_encoded)}")
print(f"Total de columnas: {len(df_standard.columns if len(numeric_columns) > 0 else df_encoded.columns)}")
print(f"Valores nulos restantes: {(df_standard if len(numeric_columns) > 0 else df_encoded).isnull().sum().sum()}")

# Ejemplo de uso para decodificar valores
print("\n" + "=" * 60)
print("EJEMPLO DE USO - DECODIFICAR VALORES")
print("=" * 60)
print("\n# Para decodificar una columna codificada:")
print("# original_value = label_encoders['nombre_columna'].inverse_transform([encoded_value])")

# Mostrar mapeo de algunas categorías
for col in list(categorical_columns)[:3]:
    if col in label_encoders:
        print(f"\nMapeo para '{col}':")
        mapping = dict(zip(label_encoders[col].transform(label_encoders[col].classes_),
                          label_encoders[col].classes_))
        for k, v in list(mapping.items())[:5]:
            print(f"  {k} -> {v}")

print("\n" + "=" * 60)
print("NORMALIZACIÓN COMPLETADA")
print("=" * 60)