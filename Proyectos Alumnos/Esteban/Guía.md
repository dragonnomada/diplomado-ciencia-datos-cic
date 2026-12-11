# Red neuronal convolucional para el reconocimiento de prendas de vestir

Imagen -> Tensor de Pixeles -> Filtros -> Convolución -> Operador MaxPooling -> Flatten -> Fully Connected (red neuronal multicapa) -> Etiquetas (tipos de prendas)

> Protocolo

1. Conseguir el conjunto de datos de FashMINST (60k imágenes de entrenamiento y 10k de validación)
2. Obtener la representación en *dummies* de las $y$
3. $X_{train}$, $Y_{train}$
4. Diseñar la red neuronal `Conv2D` con filtros y `MaxPooling`
5. Entrenar la red neuronal (100 épocas / 100 lotes)
6. Gráficas de cómo decae el error y aumenta la exactitud
7. Evaluar el desempeño sobre las imágenes de validación $X_{test}$ y $Y_{test}$
8. Mostrar 20x20 imágenes en azul y rojo cuales fallan
9. Guardar la red neuronal para predicciones abiertas
10. Tomar algunas imágenes reales y reportar predicción