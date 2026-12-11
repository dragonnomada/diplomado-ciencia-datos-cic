# Construcción de Embeddings de las Reseñas de Usuarios y sus valoraciones para entrenar una Red Neuronal Convolucional

## Teoría

Texto de reseñas -> párrafos o mensajes cortos

> Ejemplo 1: Una reseña de usuario

    Compré hace poco este maquillaje, pero no me gustó el color, es más oscuro del que se ve en las imágenes

    Reseña: 3 estrellas

> Ejemplo 2: Otra reseña de usuario

    Me gustó mucho el color, dura todo el día, aunque es un poco díficil de quitar.

    Reseñar: 4 estrellas

Dos ejes de aprendizaje:

* ¿Qué reseñas son similares? A qué cúster pertencen
* ¿Cuál será la valoración de una reseña? Cuántas estrellas alcanzará

Para el primer eje necesitamos similitud entre textos, dos reseñas son similares si semánticamente hablan de lo mismo, incluída la información de sus valoraciones:

> Ejemplo 3: El clúster 18 de reseñas similares

Clúster | Valoración | Reseña
--- | --- | ---
18 | 4 | Me gustó mucho el color, dura todo el día, aunque es un poco díficil de quitar.
18 | 5 | Lo que más me gustó fue el color, porque si dura todo el día
18 | 3 | A mi si me gustó el color, al principio estaba dudosa ...

> Ejemplo 4: El clúster 15 de reseñas similares

Clúster | Valoración | Reseña
--- | --- | ---
15 | 3 | Llegó roto y tardo el envío
15 | 2 | Me lo entregaron mal y venia roto
15 | 1 | Venía abierto y lo voy devolver

Para el segundo eje se podrían planificar diferentes arquitecturas de redes neuronales para aprender las valoraciones.

> Ejemplo 5: Diferentes redes neuronales que aprenden la valoración

Valoración | Respuestas | Neuronas
--- | --- | ---
0 al 5 | Dummies: y0, y1, y2, y3, y4, y5 | 6 neuronas tipo `softmax` o `sigmoid`
0 al 5 | Estadarización Min-Max: $y \in [0, 1]$ | 1 neurona tipo `sigmoid`
0 al 5 | Polarización Sentimiento: $y \in [-1, 1]$ | 1 neurona tipo `tanh`

Texto -> Token -> Matriz (Sparse) de distancias entre tokens por frecuencia de aparición bajo los mismo contextos

$$
d(token_i, token_j) = w_{ij}
$$

$w_{ij}$ es la distancia inversa promedio ponderada de cuándo aparece el $token_j$ después del $token_i$ en contextos de las siguientes $k$ palabras después del $token_i$

> Ejemplo 6: Distancia entre tokens que son palabras

    <me> <gusto> <mucho> <el> <color><COMA> <dura> <todo> <el> <dia><COMA> <aunque> <es> <un> <poco> <dificil> <de> <quitar>

La distancia entre `<gusto>` y `<color>`

    <gusto> <mucho> <el> <color>
    <gusto> <tambien> <la> <forma> <y> <el> <color>

$$
d(gusto, color) = (1 / 3, 1 / 6, ...)
$$