import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Cargar el dataset preprocesado
ruta = r"/content/drive/MyDrive/Data-set/medical_preprocessed.csv"
df = pd.read_csv(ruta)

print("=" * 60)
print("ENTRENAMIENTO DEL MODELO DE RECOMENDACIÓN MÉDICA")
print("=" * 60)

print(f"\nDatos cargados: {df.shape}")
print(f"Columnas disponibles: {df.columns.tolist()}")

# Separar características (X) y variable objetivo (y)
# Asumiendo que 'Medicine_encoded' o 'Disease_encoded' es la variable objetivo
# Ajusta según tu dataset
target_column = None
for col in ['Medicine_encoded', 'Disease_encoded', 'medicine_encoded', 'disease_encoded']:
    if col in df.columns:
        target_column = col
        break

if target_column is None:
    print("\nERROR: No se encontró columna objetivo.")
    print("Por favor especifica cuál columna quieres predecir")
else:
    print(f"\nVariable objetivo: {target_column}")

    # Separar X (características) y y (objetivo)
    y = df[target_column]
    X = df.drop(columns=[target_column])

    # Eliminar columnas de texto originales si existen
    text_columns = X.select_dtypes(include=['object']).columns
    if len(text_columns) > 0:
        print(f"\nEliminando columnas de texto: {text_columns.tolist()}")
        X = X.drop(columns=text_columns)

    print(f"\nCaracterísticas (X): {X.shape}")
    print(f"Objetivo (y): {y.shape}")
    print(f"Número de clases a predecir: {y.nunique()}")

    # Verificar distribución de clases
    class_counts = y.value_counts()
    classes_with_one_sample = class_counts[class_counts == 1].count()

    if classes_with_one_sample > 0:
        print(f"\n⚠️  Advertencia: {classes_with_one_sample} clases tienen solo 1 muestra")
        print("Solución: Se usará división sin estratificación")
        use_stratify = False
    else:
        use_stratify = True

    # Dividir en conjunto de entrenamiento y prueba (80-20)
    if use_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    print("\n" + "=" * 60)
    print("DIVISIÓN DE DATOS")
    print("=" * 60)
    print(f"Entrenamiento: {X_train.shape[0]} muestras ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Prueba: {X_test.shape[0]} muestras ({X_test.shape[0]/len(X)*100:.1f}%)")

    # Entrenar el modelo - Random Forest
    print("\n" + "=" * 60)
    print("ENTRENANDO MODELO (Random Forest)")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    print("Entrenando en conjunto de entrenamiento...")
    model.fit(X_train, y_train)
    print("✓ Entrenamiento completado")

    # Cross-Validation
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION (5-Fold)")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)

    print(f"\nPrecisión por fold:")
    for i, score in enumerate(cv_scores, 1):
        print(f"  Fold {i}: {score*100:.2f}%")

    print(f"\nPromedio CV: {cv_scores.mean()*100:.2f}%")
    print(f"Desviación estándar: {cv_scores.std()*100:.2f}%")
    print(f"Rango: [{cv_scores.min()*100:.2f}% - {cv_scores.max()*100:.2f}%]")

    # Realizar predicciones
    print("\n" + "=" * 60)
    print("EVALUACIÓN EN ENTRENAMIENTO Y TEST")
    print("=" * 60)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)

    print(f"\nPrecisión en ENTRENAMIENTO: {train_accuracy*100:.2f}%")
    print(f"Precisión en TEST: {test_accuracy*100:.2f}%")
    print(f"Precisión en CROSS-VALIDATION: {cv_scores.mean()*100:.2f}%")

    # Reporte de clasificación
    print("\nReporte de Clasificación (Conjunto de TEST):")
    print(classification_report(y_test, y_pred_test, zero_division=0))

    # Importancia de características
    print("\n" + "=" * 60)
    print("IMPORTANCIA DE CARACTERÍSTICAS")
    print("=" * 60)

    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nTop 10 características más importantes:")
    print(feature_importance.head(10).to_string(index=False))

    # ============================================================
    # MATRIZ DE CONFUSIÓN MEJORADA
    # ============================================================
    print("\n" + "=" * 60)
    print("MATRIZ DE CONFUSIÓN Y ANÁLISIS DE ERRORES")
    print("=" * 60)

    cm = confusion_matrix(y_test, y_pred_test)
    n_classes = len(np.unique(y_test))

    print(f"\nNúmero de clases: {n_classes}")

    # Calcular métricas adicionales de la matriz de confusión
    total_predictions = cm.sum()
    correct_predictions = np.trace(cm)
    incorrect_predictions = total_predictions - correct_predictions

    print(f"Total de predicciones: {total_predictions}")
    print(f"Predicciones correctas: {correct_predictions} ({correct_predictions/total_predictions*100:.2f}%)")
    print(f"Predicciones incorrectas: {incorrect_predictions} ({incorrect_predictions/total_predictions*100:.2f}%)")

    # Crear visualizaciones según el número de clases
    if n_classes <= 20:
        # CASO 1: Pocas clases - Matriz completa
        print("\nGenerando matrices de confusión completas...")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Subplot 1: Matriz de confusión con números absolutos
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                    cbar_kws={'label': 'Número de predicciones'},
                    linewidths=0.5, linecolor='gray')
        axes[0].set_title('Matriz de Confusión (Valores Absolutos)', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Valor Real', fontsize=12)
        axes[0].set_xlabel('Valor Predicho', fontsize=12)

        # Subplot 2: Matriz de confusión normalizada
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn', ax=axes[1],
                    cbar_kws={'label': 'Porcentaje'},
                    linewidths=0.5, linecolor='gray', vmin=0, vmax=1)
        axes[1].set_title('Matriz de Confusión (Normalizada por Fila)', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Valor Real', fontsize=12)
        axes[1].set_xlabel('Valor Predicho', fontsize=12)

        plt.tight_layout()
        plt.savefig('/content/drive/MyDrive/Data-set/confusion_matrix_complete.png',
                    dpi=300, bbox_inches='tight')
        print("✓ Matriz de confusión completa guardada en: confusion_matrix_complete.png")
        plt.close()

    else:
        # CASO 2: Muchas clases - Visualización resumida
        print(f"\nNota: Muchas clases ({n_classes}) detectadas")
        print("Generando visualización resumida y análisis detallado...")

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))

        # 1. Predicciones correctas vs incorrectas por clase
        ax1 = axes[0, 0]
        diag_cm = np.diag(cm)
        off_diag_cm = cm.sum(axis=1) - diag_cm

        num_classes_to_show = min(n_classes, 30)
        x_pos = np.arange(num_classes_to_show)
        width = 0.35

        ax1.bar(x_pos - width/2, diag_cm[:num_classes_to_show], width,
                label='Correctas', color='#2ecc71', alpha=0.8)
        ax1.bar(x_pos + width/2, off_diag_cm[:num_classes_to_show], width,
                label='Incorrectas', color='#e74c3c', alpha=0.8)
        ax1.set_xlabel('Clase', fontsize=11)
        ax1.set_ylabel('Número de predicciones', fontsize=11)
        ax1.set_title(f'Predicciones Correctas vs Incorrectas\n(Primeras {num_classes_to_show} clases)',
                     fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)

        # 2. Accuracy por clase (mejores y peores)
        ax2 = axes[0, 1]
        class_accuracy = diag_cm / cm.sum(axis=1)
        sorted_indices = np.argsort(class_accuracy)

        # Mostrar las 10 mejores y 10 peores clases
        n_show = min(10, n_classes // 2)
        top_idx = sorted_indices[-n_show:]
        worst_idx = sorted_indices[:n_show]

        combined_idx = np.concatenate([worst_idx, top_idx])
        combined_acc = class_accuracy[combined_idx]

        colors = ['#e74c3c' if acc < 0.7 else '#f39c12' if acc < 0.9 else '#2ecc71'
                  for acc in combined_acc]

        ax2.barh(range(len(combined_idx)), combined_acc, color=colors, alpha=0.8)
        ax2.set_yticks(range(len(combined_idx)))
        ax2.set_yticklabels([f'Clase {i}' for i in combined_idx], fontsize=9)
        ax2.set_xlabel('Accuracy', fontsize=11)
        ax2.set_title(f'Accuracy por Clase\n({n_show} Peores y {n_show} Mejores)',
                     fontsize=12, fontweight='bold')
        ax2.axvline(x=0.7, color='#e74c3c', linestyle='--', alpha=0.5, linewidth=2)
        ax2.axvline(x=0.9, color='#f39c12', linestyle='--', alpha=0.5, linewidth=2)
        ax2.set_xlim(0, 1)
        ax2.grid(axis='x', alpha=0.3)

        # 3. Distribución de accuracy entre clases
        ax3 = axes[1, 0]
        ax3.hist(class_accuracy, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
        mean_acc = class_accuracy.mean()
        median_acc = np.median(class_accuracy)
        ax3.axvline(mean_acc, color='#e74c3c', linestyle='--',
                    linewidth=2, label=f'Media: {mean_acc*100:.1f}%')
        ax3.axvline(median_acc, color='#2ecc71', linestyle='--',
                    linewidth=2, label=f'Mediana: {median_acc*100:.1f}%')
        ax3.set_xlabel('Accuracy por Clase', fontsize=11)
        ax3.set_ylabel('Frecuencia (Número de clases)', fontsize=11)
        ax3.set_title('Distribución de Accuracy entre Clases', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(axis='y', alpha=0.3)

        # 4. Heatmap de muestra (primeras 30x30 clases)
        ax4 = axes[1, 1]
        sample_size = min(30, n_classes)
        cm_sample = cm[:sample_size, :sample_size]
        sns.heatmap(cm_sample, cmap='Blues', ax=ax4,
                    cbar_kws={'label': 'Predicciones'},
                    linewidths=0.1, linecolor='white')
        ax4.set_title(f'Matriz de Confusión\n(Muestra {sample_size}x{sample_size})',
                     fontsize=12, fontweight='bold')
        ax4.set_ylabel('Valor Real', fontsize=11)
        ax4.set_xlabel('Valor Predicho', fontsize=11)

        plt.tight_layout()
        plt.savefig('/content/drive/MyDrive/Data-set/confusion_matrix_summary.png',
                    dpi=300, bbox_inches='tight')
        print("✓ Resumen de matriz de confusión guardado en: confusion_matrix_summary.png")
        plt.close()

    # Análisis de errores más comunes
    print("\n" + "=" * 60)
    print("ANÁLISIS DE ERRORES MÁS COMUNES")
    print("=" * 60)

    # Encontrar las confusiones más frecuentes (excluyendo la diagonal)
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)

    # Top 10 errores más comunes
    if cm_no_diag.sum() > 0:
        top_errors = []
        for i in range(cm_no_diag.shape[0]):
            for j in range(cm_no_diag.shape[1]):
                if cm_no_diag[i, j] > 0:
                    top_errors.append((i, j, cm_no_diag[i, j]))

        top_errors.sort(key=lambda x: x[2], reverse=True)

        print("\nTop 10 confusiones más frecuentes:")
        print(f"{'Real':<10} {'Predicho':<10} {'Frecuencia':<12} {'% del total'}")
        print("-" * 55)

        for i, (real, pred, freq) in enumerate(top_errors[:10], 1):
            pct = freq / total_predictions * 100
            print(f"{real:<10} {pred:<10} {freq:<12} {pct:.2f}%")

        # Calcular tasa de error
        error_rate = cm_no_diag.sum() / total_predictions * 100
        print(f"\nTasa de error total: {error_rate:.2f}%")
    else:
        print("\n¡PERFECTO! No hay errores en las predicciones (100% accuracy).")

    # Métricas detalladas por clase
    print("\n" + "=" * 60)
    print("MÉTRICAS DETALLADAS POR CLASE")
    print("=" * 60)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred_test, average=None, zero_division=0
    )

    metrics_df = pd.DataFrame({
        'Clase': range(len(precision)),
        'Precisión': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Soporte': support
    })

    # Estadísticas generales
    print(f"\n📊 Estadísticas Globales:")
    print(f"  • Promedio de Precisión: {precision.mean()*100:.2f}%")
    print(f"  • Promedio de Recall: {recall.mean()*100:.2f}%")
    print(f"  • Promedio de F1-Score: {f1.mean()*100:.2f}%")
    print(f"  • Desviación estándar F1: {f1.std()*100:.2f}%")

    # Clases con mejor desempeño
    print("\n🏆 Top 5 Clases con MEJOR desempeño (F1-Score):")
    best_classes = metrics_df.nlargest(5, 'F1-Score')[['Clase', 'Precisión', 'Recall', 'F1-Score', 'Soporte']]
    for idx, row in best_classes.iterrows():
        print(f"  Clase {int(row['Clase'])}: F1={row['F1-Score']*100:.1f}% | "
              f"Prec={row['Precisión']*100:.1f}% | Rec={row['Recall']*100:.1f}% | "
              f"Muestras={int(row['Soporte'])}")

    # Clases con peor desempeño
    print("\n⚠️  Top 5 Clases con PEOR desempeño (F1-Score):")
    worst_classes = metrics_df.nsmallest(5, 'F1-Score')[['Clase', 'Precisión', 'Recall', 'F1-Score', 'Soporte']]
    for idx, row in worst_classes.iterrows():
        print(f"  Clase {int(row['Clase'])}: F1={row['F1-Score']*100:.1f}% | "
              f"Prec={row['Precisión']*100:.1f}% | Rec={row['Recall']*100:.1f}% | "
              f"Muestras={int(row['Soporte'])}")

    # Guardar métricas detalladas
    metrics_df.to_csv('/content/drive/MyDrive/Data-set/metrics_per_class.csv', index=False)
    print("\n✓ Métricas detalladas por clase guardadas en: metrics_per_class.csv")

    # Análisis de clases problemáticas
    print("\n" + "=" * 60)
    print("ANÁLISIS DE CLASES PROBLEMÁTICAS")
    print("=" * 60)

    # Clases con bajo soporte
    low_support = metrics_df[metrics_df['Soporte'] < 5]
    if len(low_support) > 0:
        print(f"\n⚠️  {len(low_support)} clases con menos de 5 muestras de prueba:")
        print("   Estas clases pueden tener métricas menos confiables.")

    # Clases con F1 < 0.5
    poor_performance = metrics_df[metrics_df['F1-Score'] < 0.5]
    if len(poor_performance) > 0:
        print(f"\n⚠️  {len(poor_performance)} clases con F1-Score < 50%:")
        print("   Considerar recolectar más datos o features para estas clases.")

    # ============================================================
    # VISUALIZACIÓN DE IMPORTANCIA DE CARACTERÍSTICAS
    # ============================================================
    print("\n" + "=" * 60)
    print("VISUALIZACIÓN DE CARACTERÍSTICAS")
    print("=" * 60)

    plt.figure(figsize=(12, 8))
    top_features = feature_importance.head(20)

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))

    plt.barh(range(len(top_features)), top_features['importance'], color=colors)
    plt.yticks(range(len(top_features)), top_features['feature'], fontsize=10)
    plt.xlabel('Importancia', fontsize=12)
    plt.title('Top 20 Características Más Importantes', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/Data-set/feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Importancia de características guardada en: feature_importance.png")
    plt.close()

    # ============================================================
    # GUARDAR EL MODELO
    # ============================================================
    print("\n" + "=" * 60)
    print("GUARDANDO MODELO Y RESULTADOS")
    print("=" * 60)

    import joblib
    model_path = "/content/drive/MyDrive/Data-set/medical_model.pkl"
    joblib.dump(model, model_path)
    print(f"✓ Modelo guardado en: {model_path}")

    # Guardar también los encoders si existen
    try:
        encoders_path = "/content/drive/MyDrive/Data-set/label_encoders.pkl"
        # Este archivo debería haberse creado en el preprocesamiento
        print(f"  (Nota: Asegúrate de que label_encoders.pkl existe para decodificar predicciones)")
    except:
        pass

    # ============================================================
    # RESUMEN FINAL COMPLETO
    # ============================================================
    print("\n" + "=" * 60)
    print("📊 RESUMEN FINAL DEL ENTRENAMIENTO")
    print("=" * 60)

    print(f"\n🔧 Configuración del Modelo:")
    print(f"  • Algoritmo: Random Forest Classifier")
    print(f"  • Número de árboles: 100")
    print(f"  • Profundidad máxima: 20")
    print(f"  • Min samples split: 5")
    print(f"  • Min samples leaf: 2")

    print(f"\n📈 Datos:")
    print(f"  • Total de muestras: {len(X)}")
    print(f"  • Muestras de entrenamiento: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  • Muestras de prueba: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    print(f"  • Características utilizadas: {X.shape[1]}")
    print(f"  • Clases a predecir: {y.nunique()}")

    print(f"\n🎯 Resultados de Precisión:")
    print(f"  • ENTRENAMIENTO: {train_accuracy*100:.2f}%")
    print(f"  • CROSS-VALIDATION: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%)")
    print(f"  • TEST: {test_accuracy*100:.2f}%")

    print(f"\n📊 Métricas Promedio:")
    print(f"  • Precisión: {precision.mean()*100:.2f}%")
    print(f"  • Recall: {recall.mean()*100:.2f}%")
    print(f"  • F1-Score: {f1.mean()*100:.2f}%")

    # Diagnóstico de overfitting/underfitting
    print(f"\n🔍 Diagnóstico:")
    diff = train_accuracy - test_accuracy
    if diff < 0.05:
        print(f"  ✅ Modelo bien balanceado (diferencia train-test: {diff*100:.2f}%)")
    elif diff < 0.15:
        print(f"  ⚠️  Ligero sobreajuste (diferencia train-test: {diff*100:.2f}%)")
    else:
        print(f"  ❌ Sobreajuste detectado (diferencia train-test: {diff*100:.2f}%)")
        print(f"     Considera: reducir max_depth, aumentar min_samples_leaf, o más datos")

    if test_accuracy < 0.7:
        print(f"  ⚠️  Precisión en test < 70% - Considera:")
        print(f"     • Recolectar más datos")
        print(f"     • Agregar más características relevantes")
        print(f"     • Probar otros algoritmos (XGBoost, SVM, Neural Networks)")

    print(f"\n📁 Archivos Generados:")
    print(f"  • medical_model.pkl - Modelo entrenado")
    print(f"  • confusion_matrix_*.png - Visualización de matriz de confusión")
    print(f"  • feature_importance.png - Importancia de características")
    print(f"  • metrics_per_class.csv - Métricas detalladas por clase")

    print("\n" + "=" * 60)
    print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 60)