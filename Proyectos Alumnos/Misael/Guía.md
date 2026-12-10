# Reconocimiento de expresiones faciales con una red neuronal convolucional

> Teoría

1. El concepto de neurona/perceptrón/función de activación
2. Red neuronal multicapa
3. Filtros y convolución
4. Operador MaxPooling
5. Red Neuronal Convolucional

> Protocolo

1. Generación del conjunto de rostros:
   1. Abrir un capturador de video de OpenCV
   2. Detectar la pulsación de la tecla `A` y `B`
   3. Recuperar el `frame` cuando se pulsa la tecla `A` o `B`
   4. Encuadrar el `frame` en una escala cuadrada de baja resolución (`1280x720` -> `720x720` -> `256x256`)
   5. Guardar el `frame` como una imagen (opcionalmente en escala de grises)
2. Recuperar las imágenes en un tensor $X$ de `1000x256x256` y sus etiquetas $Y$ de `1000x2` (clase `A` / `B` en *One-Hot*)
3. Crear una arquitectura de red neuronal convolucional `Input(256x256)`, `Conv2D(filters=20, kernels=3)` + `MaxPooling()` + `Flatten()` + `Dense(100, relu)` + `Dense(100, relu)` + `Dense(2, sigmoid)`
4. Compilar y entrenar la red neuronal
5. Métricas: Matriz de confusión entre `A` y `B`, gráficas de error y exactitud
6. Guardar la red neuronal
7. Conectar al capturador de video la red neuronal para que prediga y muestre si decta un rostro y si está en la expresión `A` / `B` / `X`.

> Resultados

1. Captura de pantalla de las imágenes
2. Captura de pantalla o código de tu arquitectura
3. Captura de pantalla o tabla del entramiento de keras
4. Gráficas de error y exactitud (validación cruzada con 5 folds)
5. Gráficas de las métricas de las matrices de confusión
6. Capturas de pantalla de las pruebas en tiempo real