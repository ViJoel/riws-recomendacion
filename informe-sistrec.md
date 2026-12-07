# Informe

| Nombre y apellidos        | Correo UDC       |
| ------------------------- | ---------------- |
| Víctor Jöel Viejo Álvarez | v.j.viejo@udc.es |
| Siyuán He                 | siyuan.he@udc.es |

## Índice

## Ejercicio 1

Establecemos una semilla mediante la macro `SEED` para que todo el código sea reproducible y la aplicamos a las funciones generadoras de valores aleatorios.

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

## Ejercicio 8

## Ejercicio 9

## Ejercicio 10
