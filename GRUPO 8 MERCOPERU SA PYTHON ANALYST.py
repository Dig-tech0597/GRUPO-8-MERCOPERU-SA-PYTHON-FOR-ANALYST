# ============================================
# PROYECTO FINAL - PYTHON PARA ANÁLISIS DE DATOS
# Comercializadora – Optimización de Estrategia de Precios
# ============================================
#INTEGRANTES:
#BALCAZAR ALDRIM
#CHAVEZ DIGNA
#FIGUEROA GIULIANNA
#GUERRA BRYAN

# 1. Importar librerías

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)

# ============================================
# 2. Cargar y preparar los datos
df = pd.read_csv("dataset.csv")
print("\nValores nulos por columna:")
print(df.isnull().sum())
# Limpiar datos
df = df.dropna()
df.info()
df.describe()
##Descripción estadística de las variables
print(df.describe(include="all"))
# Crear columna margen
df["Margen"] = df["Total Price"] - df["Base Price"]

# ============================================
# 3. Gráfico de dispersión: Precio vs Ventas
# ============================================
plt.figure(figsize=(10,6))
plt.scatter(df["Total Price"], df["Units Sold"], alpha=0.5)
plt.title("Relación entre Precio y Unidades Vendidas")
plt.xlabel("Precio Total")
plt.ylabel("Unidades Vendidas")
plt.show()

# ==============================
# 4. Rendimiento tiendas (OBJETIVO 4)
# ==============================
store_performance = df.groupby('Store ID')['Units Sold'].sum().sort_values(ascending=False).head(10)

plt.figure()
store_performance.plot(kind='bar')
plt.xlabel('Tienda')
plt.ylabel('Ventas totales')
plt.title('Objetivo 3: Top 10 tiendas por ventas')
plt.show()

# Promedio de ventas por tienda
store_avg = df.groupby('Store ID')['Units Sold'].mean().sort_values(ascending=False)

# Gráfico
plt.figure(figsize=(12,6))
store_avg.plot(kind='bar')

plt.xlabel('Tienda (Store ID)')
plt.ylabel('Ventas promedio')
plt.title('Ventas promedio por tienda')

plt.xticks(rotation=90)
plt.show()

#  5. Modelo de Regresion (OBJETIVO 1)
X = df[['Total Price']]
y = df['Units Sold']

model = LinearRegression()
model.fit(X, y)

df["Ventas_predictivas"] = model.predict(X)


print("\n=== Evaluación del modelo de regresión ===")
print("Coeficientes:", model.coef_)
print("Intercepto:", model.intercept_)

print("\nVentas reales vs estimadas:")
print(df[["Units Sold", "Ventas_predictivas"]].head())
# Creamos el registro de predicción para el nuevo precio
nueva_fila = pd.DataFrame([[200]], columns=["Total Price"])
prediccion = model.predict(nueva_fila)
print(f"La predicción de ventas para un precio X es: {prediccion[0]:.2f}")
# ==============================
# 6.  OBJETIVO 2 Y 3 (PRECIO CON MAYORES VENTAS Y PRECIO EQUILIBRIO)
# ==============================
price_range = np.linspace(df['Total Price'].min(), df['Total Price'].max(), 100)
price_range_df = pd.DataFrame(price_range, columns=['Total Price'])
predicted_sales = model.predict(price_range_df)

# ==============================
# 7.
# ==============================
optimal_index = np.argmax(predicted_sales)
optimal_price = price_range[optimal_index]
max_sales = predicted_sales[optimal_index]

plt.figure()
plt.plot(price_range, predicted_sales)
plt.scatter(optimal_price, max_sales)
plt.xlabel('Precio')
plt.ylabel('Ventas')
plt.title('Objetivo 2: Precio con mayores ventas')
plt.show()

print("Precio con mayores ventas:", optimal_price)

# Definir umbral de ventas mínimas aceptables (ej. 80% del máximo)
umbral = 0.8 * max_sales

# Filtrar precios donde las ventas se mantienen por encima del umbral
precios_validos = price_range[predicted_sales >= umbral]

# Tomar el precio máximo dentro de ese rango
precio_maximo_sin_afectar = precios_validos.max()

print("Precio máximo sin afectar demasiado las ventas:", precio_maximo_sin_afectar)
