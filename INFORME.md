# Trabajo final de Machine Learning

## Predicción orientativa del nivel de rendimiento académico

### 1. Problema y objetivo

La institución descrita en el caso tiene dificultades para identificar con anticipación a estudiantes que podrían presentar bajo rendimiento. Se propone una aplicación que use datos académicos disponibles para estimar el nivel bajo, medio o alto. El resultado busca apoyar el seguimiento pedagógico; no es un diagnóstico definitivo ni debe utilizarse para sancionar o excluir estudiantes.

### 2. Dataset y alcance

Se utiliza únicamente `student-mat.csv`, el conjunto de Matemáticas de Student Performance. Contiene 395 registros de estudiantes de dos escuelas secundarias de Portugal y 33 variables. `G3` es la nota final (escala de 0 a 20) y `absences` es el número de inasistencias, no un porcentaje de asistencia. El análisis no representa automáticamente a otras instituciones o poblaciones.

El conjunto no contiene cantidad de tareas entregadas ni participación en clase. Sí contiene notas de periodos anteriores (`G1`, `G2`), inasistencias, hábitos de estudio y `activities`, que indica participación en actividades extracurriculares.

### 3. Preparación de los datos y variables

El archivo usa punto y coma como separador. El programa comprueba que existan las columnas usadas y resume los valores faltantes; el dataset utilizado no requiere imputación si la ejecución confirma que no presenta nulos.

Las entradas del modelo son `G1`, `G2`, `absences`, `failures`, `studytime`, `schoolsup`, `famsup`, `paid` y `activities`. En el dashboard, `G1` y `G2` se presentan como “Nota 1” y “Nota 2”, conservando sus nombres originales dentro del programa. Las variables categóricas se codifican con One-Hot Encoding. Las variables numéricas se escalan en el pipeline de KNN. El preprocesamiento se ajusta dentro de cada partición de entrenamiento. Se excluyen edad, educación de los padres e intención de cursar estudios superiores porque no son necesarias para la consulta prevista.

`G3` se utiliza únicamente para crear la variable objetivo y nunca se entrega al modelo como entrada. Como `G1` y `G2` sí son entradas, la predicción se realiza cuando esas notas anteriores ya están disponibles.

### 4. Análisis exploratorio

El script genera `reports/analisis_exploratorio.png` y `reports/resumen_exploratorio.json`. Incluye la distribución de `G3`, el número de estudiantes por nivel, la relación visual entre `G1` y `G3`, y la distribución de inasistencias por nivel. También resume las correlaciones de `G1` y `G2` con `G3`.

En la ejecución registrada, la correlación de G1 con G3 fue 0.801 y la de G2 con G3 fue 0.905. Esto muestra una asociación positiva entre notas de periodos anteriores y la nota final, especialmente para G2; no demuestra causalidad. La mediana de inasistencias fue 4 para los grupos bajo y medio, y 2 para el grupo alto. La distribución de niveles quedó desbalanceada: 130 estudiantes bajos, 192 medios y 73 altos.

### 5. Definición de los niveles

Se proponen estos cortes, pendientes de aprobación del docente:

- Bajo: `G3 < 10`.
- Medio: `10 <= G3 < 15`.
- Alto: `G3 >= 15`.

Estos umbrales convierten la nota final en tres clases para el problema de clasificación. Debe indicarse que son los criterios adoptados para el proyecto y confirmarlos con el docente.

### 6. Metodología de entrenamiento y evaluación

Los datos se dividen en 80 % para entrenamiento y 20 % para prueba, con partición estratificada y semilla 42. En los datos de entrenamiento se comparan tres algoritmos de clasificación supervisada: Árbol de Decisión, Random Forest y K-Nearest Neighbors (KNN). Se ajustan hiperparámetros con validación cruzada estratificada de cinco particiones.

Los modelos se comparan mediante Accuracy, Precision, Recall y F1-score, incluyendo métricas por clase y matrices de confusión. El criterio de selección prioriza el Recall de la clase “bajo” en validación cruzada, porque el caso busca detectar estudiantes que podrían necesitar apoyo; F1 macro desempata. La prueba se reserva para comunicar el desempeño final.

### 7. Resultados

La ejecución local con semilla 42 produjo las siguientes métricas en el conjunto de prueba (79 estudiantes). No reutilizar estas cifras si se vuelve a entrenar con otra versión del código o del entorno.

| Modelo | CV Recall bajo | CV F1 macro | Accuracy prueba | Precision macro prueba | Recall macro prueba | F1 macro prueba | Recall de bajo en prueba |
|---|---:|---:|---:|---:|---:|---:|---:|
| Árbol de Decisión | 0.952 | 0.900 | 0.848 | 0.852 | 0.883 | 0.862 | 0.885 |
| Random Forest | 0.933 | 0.879 | 0.848 | 0.852 | 0.883 | 0.862 | 0.885 |
| KNN | 0.740 | 0.812 | 0.772 | 0.815 | 0.757 | 0.768 | 0.577 |

La línea base que siempre predice la clase mayoritaria obtuvo Accuracy 0.481 y F1 macro 0.217. En la evaluación complementaria derivada del nivel predicho, la aprobación obtuvo Accuracy 0.873 y Recall de “no aprobado” 0.885. Las matrices de confusión completas están en `training/resultados_entrenamiento.txt`.

### 8. Selección del modelo

El modelo elegido automáticamente fue el Árbol de Decisión. Obtuvo Recall de “bajo” de 0.952 en validación cruzada, superior a Random Forest (0.933) y KNN (0.740). En la prueba, Árbol y Random Forest empataron en Accuracy (0.848), F1 macro (0.862) y Recall de bajo (0.885), detectando ambos 23 de los 26 casos bajos. Se seleccionó el Árbol por su mejor Recall de bajo en validación cruzada; KNN obtuvo Recall de bajo de 0.577 en la prueba.

### 9. Aplicación y flujo de la solución

La aplicación web usa FastAPI para recibir las variables y cargar el modelo entrenado. La interfaz permite ingresar la información del estudiante y consulta el nivel estimado y sus probabilidades. El modelo se carga desde `models/modelo_nivel.joblib`; la aplicación no asigna el nivel mediante reglas manuales.

La aprobación se presenta como resultado complementario derivado del mismo clasificador: bajo equivale a “no aprobaría”, y medio o alto a “aprobaría”. La probabilidad complementaria de aprobación es la suma de las probabilidades de medio y alto. El umbral es una decisión propuesta y debe confirmarse con el docente. Así se evita que dos clasificadores independientes den resultados categóricos contradictorios.

```text
student-mat.csv
      ↓
Revisión y análisis exploratorio
      ↓
Preparación de variables y creación de niveles desde G3
      ↓
Separación entrenamiento / prueba
      ↓
Árbol de Decisión ─ Random Forest ─ KNN
      ↓
Comparación de métricas y matriz de confusión
      ↓
Selección por Recall de “bajo” en validación cruzada
      ↓
Modelo guardado → API FastAPI → Dashboard de predicción
```

### 10. Evidencias que se deben adjuntar

- Captura del dataset y de su distribución de niveles.
- Gráfico del análisis exploratorio.
- Tabla comparativa de los tres algoritmos y matrices de confusión.
- Captura del dashboard con una predicción.
- Evidencia de una predicción con un registro que no participó en el entrenamiento. El script genera `reports/prediccion_ejemplo_prueba.json`; en esta ejecución, el nivel real y predicho fue “bajo”.
- Si se publica en Vercel, captura de la aplicación desplegada. El despliegue público no es requisito explícito de los lineamientos; una aplicación local funcional también puede presentarse.

### 11. Limitaciones y uso responsable

El conjunto tiene 395 registros de dos escuelas portuguesas, por lo que las métricas de una prueba de 79 casos tienen incertidumbre y no garantizan el mismo desempeño en otros centros. El modelo utiliza notas anteriores, así que no sirve para predecir antes de que se registren `G1` y `G2`. Las predicciones deben orientar una revisión docente y no reemplazar el juicio pedagógico.

Los umbrales de rendimiento y cualquier interpretación del estado de aprobación deben confirmarse con el docente antes de la entrega.
