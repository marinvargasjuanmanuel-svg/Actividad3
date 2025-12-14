"""
Generador de Dataset Sintético - TransMilenio
Actividad 3: Predicción de Puntualidad
"""

import pandas as pd
import numpy as np

# Configurar semilla para reproducibilidad
np.random.seed(42)

# Número de registros
n_registros = 500

print("🚍 Generando dataset de TransMilenio...")

# Generar datos aleatorios
datos = {
    'hora': np.random.randint(5, 23, n_registros),  # 5 AM - 10 PM
    'dia_semana': np.random.randint(1, 8, n_registros),  # 1=Lun, 7=Dom
    'ruta': np.random.choice(['A', 'B', 'C', 'D', 'E', 'F'], n_registros),
    'lluvia': np.random.choice([0, 1], n_registros, p=[0.7, 0.3]),  # 30% lluvia
    'trafico': np.random.choice([1, 2, 3], n_registros, p=[0.3, 0.4, 0.3])  # Bajo/Medio/Alto
}

# Crear DataFrame
df = pd.DataFrame(datos)

# LÓGICA PARA DETERMINAR PUNTUALIDAD (reglas realistas)
def calcular_puntualidad(row):
    """
    Determina si el bus es puntual basado en condiciones
    0 = CON RETRASO
    1 = PUNTUAL
    """
    score = 70  # Base: 70% probabilidad de ser puntual
    
    # Hora pico (7-9 AM y 5-7 PM) aumenta retrasos
    if row['hora'] in [7, 8, 9, 17, 18, 19]:
        score -= 30
    
    # Lluvia aumenta retrasos
    if row['lluvia'] == 1:
        score -= 20
    
    # Tráfico alto aumenta retrasos
    if row['trafico'] == 3:
        score -= 25
    elif row['trafico'] == 2:
        score -= 10
    
    # Fin de semana (sábado=6, domingo=7) menos tráfico
    if row['dia_semana'] in [6, 7]:
        score += 20
    
    # Convertir score en probabilidad y decidir
    probabilidad_puntual = max(10, min(90, score)) / 100
    return 1 if np.random.random() < probabilidad_puntual else 0

# Aplicar la función
df['puntual'] = df.apply(calcular_puntualidad, axis=1)

# Guardar CSV
df.to_csv('transmilenio_retrasos.csv', index=False)

# Mostrar información
print(f"✅ Dataset generado exitosamente!")
print(f"📊 Total de registros: {len(df)}")
print(f"\n📈 Distribución de puntualidad:")
print(df['puntual'].value_counts())
print(f"\n🔍 Primeras 10 filas:")
print(df.head(10))
print(f"\n💾 Archivo guardado: transmilenio_retrasos.csv")