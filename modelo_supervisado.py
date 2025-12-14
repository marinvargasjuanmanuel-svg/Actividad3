"""
Modelo de Aprendizaje Supervisado - TransMilenio
Predicción de Puntualidad usando Árbol de Decisión
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree

print("="*60)
print("🚍 MODELO DE PREDICCIÓN DE PUNTUALIDAD - TRANSMILENIO")
print("="*60)

# ----------------------------------------------------------
# 1. CARGAR DATOS
# ----------------------------------------------------------
print("\n📂 Cargando datos...")
df = pd.read_csv('../datos/transmilenio_retrasos.csv')
print(f"✅ Datos cargados: {len(df)} registros")
print(f"\n📊 Primeras filas del dataset:")
print(df.head())

# ----------------------------------------------------------
# 2. PREPROCESAMIENTO
# ----------------------------------------------------------
print("\n🔧 Preprocesamiento de datos...")

# Convertir 'ruta' a números (A=1, B=2, C=3, D=4, E=5, F=6)
df['ruta_num'] = df['ruta'].map({'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6})

# Separar características (X) y variable objetivo (y)
X = df[['hora', 'dia_semana', 'ruta_num', 'lluvia', 'trafico']]
y = df['puntual']

print("✅ Variables predictoras (X):")
print(X.columns.tolist())
print(f"✅ Variable objetivo (y): puntual (0=Retraso, 1=Puntual)")

# ----------------------------------------------------------
# 3. SPLIT DE DATOS (80% entrenamiento, 20% prueba)
# ----------------------------------------------------------
print("\n✂️ Dividiendo datos...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Datos de entrenamiento: {len(X_train)} registros")
print(f"✅ Datos de prueba: {len(X_test)} registros")

# ----------------------------------------------------------
# 4. CREAR Y ENTRENAR MODELO
# ----------------------------------------------------------
print("\n🤖 Entrenando modelo de Árbol de Decisión...")

modelo = DecisionTreeClassifier(
    max_depth=5,           # Profundidad máxima del árbol
    min_samples_split=10,  # Mínimo de muestras para dividir
    random_state=42
)

modelo.fit(X_train, y_train)

print("✅ Modelo entrenado exitosamente!")

# ----------------------------------------------------------
# 5. HACER PREDICCIONES
# ----------------------------------------------------------
print("\n🔮 Realizando predicciones...")

y_pred = modelo.predict(X_test)

# ----------------------------------------------------------
# 6. EVALUAR MÉTRICAS
# ----------------------------------------------------------
print("\n" + "="*60)
print("📊 MÉTRICAS DE EVALUACIÓN")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy (Precisión General): {accuracy:.2%}")

print("\n📈 Reporte de Clasificación:")
print(classification_report(y_test, y_pred, 
                          target_names=['Con Retraso', 'Puntual']))

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("\n📉 Matriz de Confusión:")
print(cm)

# ----------------------------------------------------------
# 7. VISUALIZACIONES
# ----------------------------------------------------------
print("\n🎨 Generando visualizaciones...")

# Crear figura con subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Matriz de Confusión
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Retraso', 'Puntual'],
            yticklabels=['Retraso', 'Puntual'])
axes[0].set_title('Matriz de Confusión', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Valor Real')
axes[0].set_xlabel('Predicción')

# Gráfica 2: Importancia de características
importancias = modelo.feature_importances_
caracteristicas = X.columns
indices = np.argsort(importancias)[::-1]

axes[1].barh(range(len(importancias)), importancias[indices], color='skyblue')
axes[1].set_yticks(range(len(importancias)))
axes[1].set_yticklabels([caracteristicas[i] for i in indices])
axes[1].set_xlabel('Importancia')
axes[1].set_title('Importancia de Características', fontsize=14, fontweight='bold')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('metricas_modelo.png', dpi=300, bbox_inches='tight')
print("✅ Gráfica guardada: metricas_modelo.png")

# Visualizar el árbol de decisión
plt.figure(figsize=(20, 10))
tree.plot_tree(modelo, 
               feature_names=X.columns,
               class_names=['Retraso', 'Puntual'],
               filled=True,
               rounded=True,
               fontsize=10)
plt.title('Árbol de Decisión - Predicción de Puntualidad', fontsize=16, fontweight='bold')
plt.savefig('arbol_decision.png', dpi=300, bbox_inches='tight')
print("✅ Árbol guardado: arbol_decision.png")

# ----------------------------------------------------------
# 8. PRUEBA CON EJEMPLO NUEVO
# ----------------------------------------------------------
print("\n" + "="*60)
print("🧪 PRUEBA CON DATOS NUEVOS")
print("="*60)

# Crear ejemplos de prueba
ejemplos = pd.DataFrame({
    'hora': [8, 14, 18],
    'dia_semana': [1, 3, 5],
    'ruta_num': [1, 3, 5],
    'lluvia': [1, 0, 1],
    'trafico': [3, 1, 3]
})

predicciones = modelo.predict(ejemplos)

print("\nEjemplos de predicción:")
for i, pred in enumerate(predicciones):
    resultado = "✅ PUNTUAL" if pred == 1 else "❌ CON RETRASO"
    print(f"\nEjemplo {i+1}:")
    print(f"  Hora: {ejemplos.iloc[i]['hora']}h, Día: {ejemplos.iloc[i]['dia_semana']}, "
          f"Lluvia: {'Sí' if ejemplos.iloc[i]['lluvia'] == 1 else 'No'}, "
          f"Tráfico: {ejemplos.iloc[i]['trafico']}")
    print(f"  → Predicción: {resultado}")

# ----------------------------------------------------------
# 9. CONCLUSIONES
# ----------------------------------------------------------
print("\n" + "="*60)
print("📝 CONCLUSIONES")
print("="*60)

print(f"""
✅ El modelo de Árbol de Decisión alcanzó una precisión de {accuracy:.2%}

🔍 La característica más importante es: {caracteristicas[indices[0]]}

💡 El modelo puede predecir con {accuracy:.2%} de certeza si un bus
   de TransMilenio llegará puntual basándose en:
   - Hora del día
   - Día de la semana
   - Ruta
   - Condiciones climáticas (lluvia)
   - Nivel de tráfico

📊 Este modelo podría usarse para:
   - Informar a usuarios sobre posibles retrasos
   - Optimizar horarios en horas pico
   - Planificar rutas alternativas
""")

print("="*60)
print("✅ PROCESO COMPLETADO")
print("="*60)