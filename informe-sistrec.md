# Informe

| Nombre y apellidos        | Correo UDC       |
| ------------------------- | ---------------- |
| Víctor Jöel Viejo Álvarez | v.j.viejo@udc.es |
| Siyuán He                 | siyuan.he@udc.es |

## Índice

- [Informe](#informe)
  - [Índice](#índice)
  - [Estructura del proyecto](#estructura-del-proyecto)
  - [Entorno y ejecución](#entorno-y-ejecución)
  - [Ejercicio 1](#ejercicio-1)
  - [Ejercicio 2](#ejercicio-2)
  - [Ejercicio 3](#ejercicio-3)
  - [Ejercicio 4](#ejercicio-4)
  - [Ejercicio 5](#ejercicio-5)
  - [Ejercicio 6](#ejercicio-6)
  - [Ejercicio 7](#ejercicio-7)
  - [Ejercicio 8](#ejercicio-8)
  - [Ejercicio 9](#ejercicio-9)
  - [Ejercicio 10](#ejercicio-10)

## Estructura del proyecto

```
.
├── images
│   └── *.png
├── informe-sistrec.pdf
├── ml-latest-small
│   ├── links.csv
│   ├── movies.csv
│   ├── ratings.csv
│   ├── README.txt
│   └── tags.csv
├── ml-latest-small.zip
├── requirements.txt
└── script-sistrec.py
```

> [!IMPORTANT]
>
> - La carpeta `images` contiene las gráficas, histogramas, etc. generadas por el script. Esta carpeta es **autogenerada**.
> - El archivo `requirements.txt` contiene todas las librerías utilizadas para permitir la reproducción total del entorno.

> [!WARNING]
> El script de python `script-sistrec.py` coge los datos de los cvs dentro de la carpeta `ml-latest-small`. Es **obligatorio** respetar la estructura de carpetas para que funcione.

## Entorno y ejecución

> [!WARNING]
> El proyecto se ha desarrollado y probado en **Linux Mint Cinnamon** ([link](https://linuxmint.com/)) con **Python 3.14.10** ([link](https://www.python.org/downloads/release/python-31410/)).

1. Crear un entorno virtual de python y activarlo.

    ```bash
    python3 -m venv .venv
    ```

    ```bash
    source .venv/bin/activate
    ```

2. Actualizar pip:

   ```bash
   pip install --upgrade pip
   ```

3. Instalar las librerías:

   ```bash
   pip install -r requirements.txt
   ```

4. Ejecutar script:

   ```bash
   python script-sistrec.py
   ```

## Ejercicio 1

Establecemos una semilla mediante la macro `SEED` para que todo el código sea reproducible y la aplicamos a las funciones generadoras de valores aleatorios. En nuestro caso hemos establecido su valor en 311.

## Ejercicio 2

Para comenzar, se ha utilizado la biblioteca **pandas** para cargar el fichero `ratings.csv`, perteneciente al conjunto de datos MovieLens Latest Small, y almacenarlo en un DataFrame.

El conjunto de datos contiene las puntuaciones realizadas por diferentes usuarios sobre distintas películas. Cada registro incluye cuatro campos: el identificador del usuario (`userId`), el identificador de la película (`movieId`), la puntuación otorgada (`rating`) y la marca temporal en la que se realizó dicha valoración (`timestamp`). Las puntuaciones se encuentran dentro del intervalo comprendido entre 0,5 y 5.

Una vez cargados los datos, se ha realizado una primera comprobación de su integridad. Para ello, se ha utilizado el método `isna()` de pandas para detectar posibles valores ausentes y el método `duplicated()` para identificar registros duplicados.

Los resultados muestran que ninguna de las cuatro columnas contiene valores ausentes y que tampoco existen registros duplicados. Por tanto, aunque se han aplicado los métodos `dropna()` y `drop_duplicates()` para garantizar la limpieza del conjunto de datos, no ha sido necesario eliminar ninguna fila.

Finalmente, se ha realizado una exploración inicial para conocer las dimensiones del conjunto de datos, obteniéndose los siguientes resultados:

- **Número de usuarios:** 610.
- **Número de películas:** 9.724.
- **Número de puntuaciones:** 100.836.

En conclusión, se dispone inicialmente de un conjunto de datos con 100.836 valoraciones realizadas por 610 usuarios sobre 9.724 películas. Además, las comprobaciones realizadas permiten confirmar que no existen valores ausentes ni registros duplicados, por lo que el DataFrame presenta una estructura adecuada para continuar con los siguientes pasos de la práctica.

## Ejercicio 3

Para reducir el conjunto de datos, primero se han eliminado las películas que tienen menos de 5 puntuaciones. Tras aplicar este filtro, el número de películas se ha reducido a **3.650**.

A continuación, sobre el conjunto de datos resultante, se han eliminado los usuarios que han realizado menos de 15 puntuaciones. Después de aplicar ambos filtros, se obtienen los siguientes resultados:

- **Número de usuarios:** 609.
- **Número de películas:** 3.650.
- **Número de puntuaciones:** 90.262.

De esta forma, se obtiene un conjunto de datos más reducido, eliminando películas con poca información y usuarios con una actividad insuficiente para los siguientes análisis.

## Ejercicio 4

Se ha representado la distribución del número de puntuaciones por usuario y por película mediante dos histogramas. Para ello, se han agrupado las valoraciones por identificador de usuario y de película, contando cuántas puntuaciones tiene cada uno.

En ambos histogramas, el eje X representa el número de puntuaciones y el eje Y indica cuántos usuarios o películas tienen esa cantidad de valoraciones. Se han utilizado 30 intervalos para mostrar la distribución de los datos.

![4-1](./images/4-1_Numero-de-puntuaciones-por-usuario.png)

![4-2](./images/4-2_Numero-de-puntuaciones-por-pelicula.png)

## Ejercicio 5

Se ha calculado la media de las puntuaciones de cada usuario y de cada película, agrupando los registros por sus identificadores y aplicando la función `mean()`.

A partir de estos resultados, se han generado dos histogramas. En el eje X se representan las medias de las puntuaciones y en el eje Y el número de usuarios o películas que tienen cada media. Se han utilizado 30 intervalos.

![5-1](./images/5-1_Media-de-puntuaciones-por-usuario.png)

![5-2](./images/5-2_Media-de-puntuaciones-por-pelicula.png)

## Ejercicio 6

Se ha representado la distribución de las puntuaciones mediante un diagrama de barras. Para ello, se ha contado cuántas veces aparece cada puntuación y se han ordenado los resultados.

En el eje X aparecen las puntuaciones, desde 0,5 hasta 5, y en el eje Y el número de veces que se ha utilizado cada una.

![6](./images/6_Distribucion-de-las-puntuaciones.png)

## Ejercicio 7

Para elegir la mejor combinación de hiperparámetros de KNNBasic, se ha utilizado como criterio el **menor MAE medio obtenido en los cinco procesos de Grid Search**. En el código, primero se define el conjunto de valores que se van a probar en `param_grid` y se ejecuta `GridSearchCV` con `measures=["mae"]` y `cv=3` para cada fold externo. Después, en el bloque **«Selección de una configuración global de KNNBasic»**, se calcula el MAE medio de cada combinación entre los cinco folds y se selecciona la que obtiene el valor más bajo.

La configuración seleccionada ha sido **k = 20**, **min_k = 2**, similitud **cosine** y **min_support = 2**, con un MAE medio de **0,7430**. Esta combinación se ha elegido porque presenta el menor error medio entre todas las configuraciones probadas. Aunque la mejor combinación individual puede variar entre folds, se ha optado por utilizar una única configuración global en todos los conjuntos de test. Así se mantiene el mismo criterio de evaluación en los ejercicios 8 y 9 y se evita utilizar configuraciones diferentes para cada conjunto.

Para comparar los algoritmos, se ha realizado una validación cruzada externa de 5 folds, evaluando NormalPredictor, SVD, KNNBasic con los hiperparámetros seleccionados y KNNBasic con similitud coseno y el resto de parámetros por defecto. Se ha utilizado la métrica **MAE**, que mide el error medio entre las puntuaciones reales y las predichas. Por tanto, cuanto menor sea su valor, mejor será la capacidad de predicción del algoritmo.

Los resultados medios obtenidos han sido los siguientes:

- **NormalPredictor:** 1,1206 (desviación típica: 0,0066).
- **SVD:** 0,6588 (desviación típica: 0,0041).
- **KNNBasic optimizado:** 0,7296 (desviación típica: 0,0049).
- **KNNBasic coseno:** 0,7306 (desviación típica: 0,0044).

El algoritmo que mejor se comporta es **SVD**, ya que obtiene el MAE más bajo, con un valor de 0,6588. Además, consigue el menor error en los cinco folds, por lo que su mejor resultado no depende de una partición concreta de los datos.

KNNBasic optimizado queda en segundo lugar, aunque su error es superior al de SVD. La optimización de sus hiperparámetros mejora ligeramente el resultado de KNNBasic con los valores por defecto, pero la diferencia entre ambos es pequeña. Por último, NormalPredictor presenta un error considerablemente mayor, por lo que es el algoritmo que peor predice las puntuaciones.

En consecuencia, **SVD es la mejor opción para la tarea de predicción de puntuaciones**, al ofrecer el menor error y mantener resultados consistentes entre los distintos folds.

## Ejercicio 8

Para evaluar la tarea de recomendación, se han utilizado los mismos cuatro algoritmos y los mismos cinco folds del ejercicio anterior. Se han considerado listas de recomendación de tamaños **1, 2, 5 y 10**, y se ha establecido que una película es relevante cuando su puntuación real es igual o superior a **4**.

Para calcular las métricas, se han ordenado las películas de cada usuario según la puntuación estimada por el algoritmo. A partir de las primeras \(k\) películas, se han calculado la **precision** y el **recall**. La precision mide la proporción de películas recomendadas que son relevantes, mientras que el recall indica qué proporción de todas las películas relevantes se ha conseguido recomendar. Finalmente, se han calculado los valores medios de los cinco folds.

Los resultados obtenidos son los siguientes:

| Algoritmo           | k   | Precision | Recall |
| ------------------- | --- | --------- | ------ |
| NormalPredictor     | 1   | 0,5322    | 0,0839 |
|                     | 2   | 0,5385    | 0,1461 |
|                     | 5   | 0,5364    | 0,2326 |
|                     | 10  | 0,5356    | 0,2779 |
| SVD                 | 1   | 0,6029    | 0,0869 |
|                     | 2   | 0,5968    | 0,1433 |
|                     | 5   | 0,5897    | 0,2382 |
|                     | 10  | 0,5833    | 0,2949 |
| KNNBasic optimizado | 1   | 0,7061    | 0,1103 |
|                     | 2   | 0,6949    | 0,1817 |
|                     | 5   | 0,6794    | 0,2867 |
|                     | 10  | 0,6689    | 0,3504 |
| KNNBasic coseno     | 1   | 0,6926    | 0,1041 |
|                     | 2   | 0,6836    | 0,1729 |
|                     | 5   | 0,6645    | 0,2661 |
|                     | 10  | 0,6552    | 0,3210 |

A partir de estos resultados, se observa que **KNNBasic optimizado es el algoritmo que mejor se comporta en la tarea de recomendación**. Obtiene los valores más altos tanto de precision como de recall para los cuatro tamaños de lista. Por ejemplo, con listas de tamaño 10 alcanza una precision de 0,6689 y un recall de 0,3504, superando al resto de algoritmos.

También se observa que, al aumentar el tamaño de las listas, el recall aumenta, ya que se incluyen más películas y se consigue recuperar una mayor proporción de las relevantes. Sin embargo, la precision disminuye ligeramente, porque al ampliar las recomendaciones también pueden incorporarse películas menos relevantes.

![8](./images/8_Curvas-precision-recall.png)

En conclusión, **KNNBasic optimizado es la mejor opción para recomendar películas**, ya que mantiene los mejores resultados de precision y recall en todos los tamaños de lista evaluados.

## Ejercicio 9

Al comparar los resultados de los ejercicios 7 y 8, se observa que el algoritmo que mejor funciona depende de la tarea que se quiera resolver.

En el ejercicio 7, dedicado a la predicción de puntuaciones, **SVD obtiene el mejor resultado**, con un MAE medio de 0,6588. Esto indica que sus predicciones son las que más se aproximan a las puntuaciones reales de los usuarios.

Sin embargo, en el ejercicio 8, dedicado a la recomendación de películas, **KNNBasic optimizado obtiene los mejores resultados**, alcanzando los valores más altos de precision y recall para todos los tamaños de lista. Por tanto, aunque SVD predice mejor las puntuaciones, KNNBasic optimizado identifica mejor las películas que pueden resultar relevantes para los usuarios.

Esta diferencia se debe a que ambas tareas evalúan aspectos distintos. El MAE mide la precisión de las puntuaciones estimadas, mientras que precision y recall evalúan la capacidad del sistema para seleccionar y ordenar recomendaciones relevantes. Por ello, un algoritmo que predice mejor las puntuaciones no tiene por qué ser el que genere las mejores recomendaciones.

También resulta interesante comparar las dos versiones de KNNBasic. La optimización de sus hiperparámetros mejora ligeramente los resultados de predicción respecto a la versión con valores por defecto y, además, consigue mejores valores de precision y recall en todos los tamaños de lista.

En definitiva, **SVD es el algoritmo más adecuado para predecir puntuaciones, mientras que KNNBasic optimizado es el más adecuado para recomendar películas**. La elección del algoritmo depende, por tanto, del objetivo concreto del sistema de recomendación.

## Ejercicio 10

Nos hemos apoyado en **ChatGPT** durante la realización de esta práctica en tres aspectos principales:

- **Código:** como no teníamos experiencia previa trabajando con los algoritmos y las librerías utilizadas, nos hemos apoyado en la IA para comprender su funcionamiento y desarrollar el código necesario para realizar los ejercicios. Ayudándonos en el proceso de debugging y en la organizacion del código.

- **Elaboración del informe:** mejorar y perfeccionar la redacción de los textos, buscando que las explicaciones fueran claras y adecuadas a los resultados obtenidos. Evitando así faltas de ortografía y obteniendo una explicación más clara de los resultados.

- **Interpretación de los resultados:** comprender los conceptos relacionados con los sistemas de recomendación, interpretar las métricas obtenidas y aplicarlas para comparar los distintos algoritmos. Además de ampliación de la teoría aprendida en clase y su mejor entendimiento.

Los resultados incluidos en el informe proceden de la ejecución del código.
