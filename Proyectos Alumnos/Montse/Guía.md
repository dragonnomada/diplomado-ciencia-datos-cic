# Optimizador de Gradiente Descenso para determinar la Supervivencia de Pasajeros del Titanic mediante la Regresión Logística 

Matriz de características numéricas

$$
X \in \mathbb{R}^{n \times k}
$$

Una i-ésima observación en particular tendría la forma de un vector de $k$ características

$$
x^{(i)} = (x_1^{(i)}, x_2^{(i)}, \ldots, x_3^{(i)}) \in \mathbb{R}^{k}
$$

Por ejemplo, los de un pasajero de 23 años, que es mujer ($1$), pagó una tarifa de 17.5 libras: $(23, 1, 17.5, \ldots)$

Predictor lineal, forma una predicción lineal y es la combinación de unos pesos o coeficientes $\beta$ desconocidos inicialmente

$$
z = \beta_0 + \beta_1 \cdot x_1 + \beta_2 \cdot x_2 + \ldots + \beta_k \cdot x_k
$$

Donde $\beta = (\beta_0, \beta_1, \beta_2, \ldots, \beta_k) \in \mathbb{R}^{k + 1}$

La predicción lineal puede predecir cualquier en el espacio, por lo que serviría para respuestas abiertas.

Sin embargo, la respuesta de supervivencia $y \in \{0, 1\}$, por lo que $y \ne z$, ya que $z \in (-\infty, \infty)$

Por lo tanto, el predictor lineal no es bueno para intentar predecir la respuesta cerrada entre 0 y 1 de $y$.

Pero, el modelo $\phi(z)$, que es una curva logística si tiene potencial

$$
\phi(z) = \frac{e^z}{1 + e^z}
$$

Este modelo tiene como límites:

$$
lim_{z \rightarrow -\infty} \phi(z) = lim_{z \rightarrow -\infty} \frac{e^z}{1 + e^z} = \frac{e^{-\infty}}{1 + e^{-\infty}} = \frac{0}{1 + 0} \approx 0
$$

$$
lim_{z \rightarrow \infty} \phi(z) = lim_{z \rightarrow \infty} \frac{e^z}{1 + e^z} = \frac{e^{\infty}}{1 + e^{\infty}} = \frac{\infty}{1 + \infty} \approx 1
$$

Esto significa que el modelo logístico $\phi(z) \in (0, 1)$ que es muy similar a predicciones cerradas $\{0, 1\}$

Por lo tanto, la predicción de $\hat{y} = \phi(z)$ se aproxima a la respuesta de $y$

$$
y \approx \hat{y} = \phi(z)
$$

Resumiendo el modelo:

$$
X \rightarrow y
$$

Para unas $\beta$ óptimas o cualesquiera, podemos determinar la predicción y el error de predicción:

$$
z^{(i)} = \beta_0 + \beta_1 \cdot x_1^{(i)} + \beta_2 \cdot x_2^{(i)} + \ldots + \beta_k \cdot x_k^{(i)}
$$

Luego calculamos la predicción:

$$
\hat{y}^{(i)} = \phi(z^{(i)}) = \frac{e^{z^{(i)}}}{1 + e^{z^{(i)}}}
$$

Calculamos el error en la i-ésima observación:

$$
\varepsilon^{(i)} = y^{(i)} - \hat{y}^{(i)}
$$

Esto generaría una tabla de errores para cada observación:

$x_1$ | $x_2$ | $\ldots$ | $x_k$ | $y$ | $z$ | $\hat{y}$ | $\varepsilon$
--- | --- | --- | --- | --- | --- | --- | ---
23 | 1 | ... | 17.5 | 1 | 82.5 | 0.999 | 0.001
| - | - | - | - | - | - | - | - 
43 | 0 | ... | 8 | 0 | -3 | 0.002 | 0.002

Cada error indica qué tanto se parece el valor real de la predicción y sirve para calcular una pérdida total mediante la **función pérdida**

Pérdida por mínimos cuadrados

$$
L = \frac{1}{n} \sum_{i=1}^n (\varepsilon^{(i)})^2
$$

Pérdida por entropía cruzada binaria

$$
L = - \sum_{i=1}^n [ y \ln(y - \varepsilon) + (1 - y) \ln{(1 - y + \varepsilon)} ]
$$

La pérdida sirve para establecer una función sobre el error, y saber hacía qué dirección se minimiza el error:

$$
-\nabla_{\varepsilon} L
$$

Entonces, queremos mejorar los pesos $\beta$ moviéndonos en esa dirección

$$
\beta^* = \beta - \nabla_{\beta} L
$$

Pero entonces, tenemos que deducir el gradiente de la pérdida respecto a los pesos $\nabla_{\beta} L$ con la información del gradiente respecto al error $\nabla_{\varepsilon} L$, usando la regla de la cadena en derivadas parciales

$$
\nabla_{\beta} L = \frac{\partial}{\partial_{\varepsilon}} L \frac{\partial}{\partial_{\beta}} \varepsilon
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = \frac{\partial}{\partial_{\varepsilon}} - \sum_{i=1}^n [ y \ln(y - \varepsilon) + (1 - y) \ln{(1 - y + \varepsilon)} ]
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = - \sum_{i=1}^n \frac{y}{y - \varepsilon} - \frac{1−y}{1 - y + \varepsilon}
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = - \sum_{i=1}^n \frac{y}{h} - \frac{1−y}{1 - h}
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = - \sum_{i=1}^n \frac{y \, (1−h) - (1 - y) \, h}{h \, (1 - h)}
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = - \sum_{i=1}^n \frac{y − yh - h + yh}{h \, (1 - h)}
$$

$$
\frac{\partial}{\partial_{\varepsilon}} L = - \sum_{i=1}^n \frac{y - h}{h \, (1 - h)}
$$

$$
\frac{\partial}{\partial_{\beta}} \varepsilon = \frac{\partial}{\partial_{\beta}} y - \hat{y}
$$

$$
\frac{\partial}{\partial_{\beta}} \varepsilon = \frac{\partial}{\partial_{\beta}} y - \phi(z)
$$

$$
\frac{\partial}{\partial_{\beta}} \varepsilon = -\frac{\partial}{\partial_{\beta}} \phi(z)
$$

$$
\frac{\partial}{\partial_{\beta}} \varepsilon = -\frac{\partial}{\partial_{z}} \phi(z) \frac{\partial}{\partial_{\beta}} z
$$

$$
\frac{\partial}{\partial_{z}} \phi(z) = \phi(z) \, (1 - \phi(z))
$$

* La demotración quedará en el Anexo A.

$$
\frac{\partial}{\partial_{\beta}} z = \frac{\partial}{\partial_{\beta}} x \cdot \beta = x
$$

Por lo tanto:

$$
\frac{\partial}{\partial_{\beta}} \varepsilon = \phi(z) \, (1 - \phi(z)) \, x
$$

Y además:

$$
\nabla_{\beta} L = - \sum_{i=1}^n \frac{y - h} \phi(z) \, (1 - \phi(z)) \, x
$$

Pero, $h = y - \varepsilon$, entonces $\varepsilon = y - h = y - \phi(z)$, por lo que $h = \phi(z)$

$$
\nabla_{\beta} L = - \sum_{i=1}^n \frac{\varepsilon}{\phi(z) \, (1 - \phi(z))} \phi(z) \, (1 - \phi(z)) \, x
$$

$$
\nabla_{\beta} L = - \sum_{i=1}^n \varepsilon^{(i)} \, x = -\varepsilon \cdot x
$$

Entonces, para optimizar las $\beta$ en la regresión logística tenemos:

$$
\beta^* = \beta + \varepsilon \cdot x
$$

Sin embargo, para que computacionalmente sea estable, usamos un tamaño de paso fijo $\eta$

$$
\beta^* = \beta + \eta \, \varepsilon \cdot x
$$

Algoritmo:

    1. X <- Titanic[K características]
    2. y <- Titanic[Supervivencia]
    3. betas <- normal(0, 1, k + 1)
    4. IMPRIMIR betas
    5. eta <- 0.0001
    6. PARA epoca EN 100:
       1. z <- x • betas
       2. yp <- e^z / (1 + e^z)
       3. e <- y - yp
       4. L <- -[ y ln(y - e) + (1 - y) ln(1 - y + e) ]
       5. betas <- betas + eta * e • x
    7. IMPRIMIR betas

> Protocolo

1. Cargar los datos de Titanic
2. Construir la matriz $X$ de características
3. Construir el vector $y$ con la supervivencia
4. Optimizar las $\beta$
5. Métricas del error y la matriz de confusión
6. Algunas predicciones o supuestos: Cómo disminuye la supervivencia para un pasajero con las mismas características excepto el sexo