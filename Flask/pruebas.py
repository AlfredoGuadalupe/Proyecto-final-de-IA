import pandas as pd                 # Para la manipulación y análisis de los datos
import numpy as np                  # Para crear vectores y matrices n dimensionales
import matplotlib.pyplot as plt     # Para la generación de gráficas a partir de los datos
from apyori import apriori

# Crear un DataFrame con datos y etiquetas de índice y columna
Nombre=['Alice', 'Bob', 'Charlie']
Edad=[25, 30, 35]
Ciudad=['Nueva York', 'Londres', 'Berlín']
data = {'Nombre': Nombre,'Edad': Edad,'Ciudad':Ciudad}
df = pd.DataFrame(data,index=['A', 'B', 'C'], columns=['Nombre', 'Edad', 'Ciudad'])
df.index.name='Indice'
# Imprimir el DataFrame
print(df)


