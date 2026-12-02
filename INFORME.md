# Trabajo final de Machine Learning

## Predicción orientativa del nivel de rendimiento académico

### 1. Problema y objetivo

Se propone una aplicación que estime el nivel académico bajo, medio o alto para ayudar a identificar estudiantes que podrían necesitar seguimiento. El resultado orienta una revisión docente; no es un diagnóstico ni una decisión automática sobre el estudiante.

### 2. Dataset y alcance

Se usa únicamente `student-mat.csv`: 395 registros de dos escuelas secundarias de Portugal y 33 variables. `G3` es la nota final (0 a 20) y `absences` es el número de inasistencias, no un porcentaje. El dataset no incluye tareas entregadas ni participación en clase. `activities` indica actividades extracurriculares.

### 3. Preparación

Las entradas son `G1`, `G2`, `absences`, `failures`, `studytime`, `schoolsup`, `famsup`, `paid` y `activities`. En el dashboard, G1/G2 aparecen como Nota 1/Nota 2. Se excluyen edad, educación de padres e intención de cursar estudios superiores. `G3` nunca es entrada; solo define la clase objetivo. Por eso la predicción se realiza cuando ya se conocen Nota 1 y Nota 2.

Se usan los siguientes cortes propuestos, que deben confirmarse con el docente:

- Bajo: `G3 < 10`.
- Medio: `10 <= G3 < 15`.
- Alto: `G3 >= 15`.

Las categorías se codifican con One-Hot Encoding. Las variables numéricas se escalan para KNN y Regresión Logística. El preprocesamiento forma parte de cada pipeline y se ajusta dentro de la validación para evitar fuga de información.

### 4. Análisis exploratorio

El entrenamiento genera `reports/analisis_exploratorio.png` y `reports/resumen_exploratorio.json`. En esta ejecución no había valores nulos. La distribución fue 130 estudiantes bajos, 192 medios y 73 altos. La correlación de G1 con G3 fue 0.801 y la de G2 con G3 fue 0.905; son asociaciones y no demuestran causalidad.

### 5. Metodología

Se usó una partición estratificada de 80 % entrenamiento y 20 % prueba, con semilla 42 (316 y 79 estudiantes). Los cuatro algoritmos se ajustaron con búsqueda de hiperparámetros y validación cruzada estratificada de cinco particiones. Se reportan Recall de la clase baja y F1 macro en validación, además de Accuracy, Precision macro, Recall macro, F1 macro, métricas por clase y matrices de confusión en la prueba.

Se añadió una Regresión Logística Direccional para que los aportes sean aditivos y respeten las direcciones pedagógicas elegidas para el proyecto. A igualdad de los demás datos, subir G1/G2/estudio o activar apoyo/actividades desplaza la distribución hacia niveles superiores; subir inasistencias/fallos la desplaza hacia niveles inferiores. Estas direcciones son una decisión de diseño, no una relación causal descubierta por el dataset. El modelo proyecta los coeficientes después del ajuste para cumplirlas. Las magnitudes siguen procediendo del ajuste y los aportes se expresan en logits, no en puntos de nota.

### 6. Comparación registrada

Resultados de la ejecución local actual. Al correr el notebook en Colab pueden cambiar por versiones de bibliotecas; el informe final debe usar las cifras de la ejecución que se capture.

| Modelo | CV Recall bajo | CV F1 macro | Accuracy prueba | Precision macro | Recall macro | F1 macro | Recall bajo prueba |
|---|---:|---:|---:|---:|---:|---:|---:|
| Árbol de Decisión | 0.952 | 0.900 | 0.848 | 0.852 | 0.883 | 0.862 | 0.885 |
| Random Forest | 0.933 | 0.879 | 0.848 | 0.852 | 0.883 | 0.862 | 0.885 |
| KNN | 0.740 | 0.812 | 0.772 | 0.815 | 0.757 | 0.768 | 0.577 |
| Regresión Logística Direccional | 0.866 | 0.861 | 0.823 | 0.828 | 0.857 | 0.840 | 0.808 |

La línea base que siempre predice la clase más frecuente obtuvo Accuracy 0.481 y F1 macro 0.217. En la prueba, Árbol y Random Forest empataron con Accuracy 0.848 y F1 macro 0.862. La Regresión Logística Direccional obtuvo menor Accuracy (0.823) y F1 macro (0.840), con Recall de la clase baja 0.808. KNN tuvo el menor Recall bajo (0.577).

### 7. Modelo usado en la aplicación

Se seleccionó Regresión Logística Direccional por su explicación aditiva y por respetar las direcciones pedagógicas establecidas, no porque haya ganado las métricas. En esta prueba tuvo Accuracy 0.823 y F1 macro 0.840, inferiores a Árbol y Random Forest (ambos 0.848 y 0.862). También detectó 21 de los 26 casos bajos (Recall 0.808), frente a 23 de 26 con Árbol y Random Forest (0.885). La elección prioriza una influencia coherente por campo; tiene un costo medible en el rendimiento de esta partición.

Aunque las direcciones ya están controladas, notas muy altas pueden mantener una probabilidad de aprobación muy elevada incluso con inasistencias y fallos, porque sus coeficientes son mucho mayores. La monotonicidad garantiza el sentido del cambio si se modifica un factor manteniendo los demás fijos; no garantiza que cada factor tenga un peso suficiente para cambiar de clase un caso extremo. Si se exige una deducción mínima concreta por inasistencia, apoyo o estudio, el docente debe definir y justificar esos pesos mediante una rúbrica. No debe presentarse una ponderación normativa como si la hubiera descubierto el dataset.

La aprobación se muestra como complemento derivado del nivel: bajo equivale a “no aprobaría”; medio/alto a “aprobaría”. La probabilidad se deriva sumando las probabilidades de medio y alto. Los umbrales son decisiones propuestas y requieren confirmación docente.

### 8. Aplicación

La API FastAPI carga `models/modelo_nivel.joblib`. El dashboard envía las entradas y muestra nivel, probabilidades por nivel y aprobación derivada. No presenta un desglose de aportes en la interfaz. Para ejecutarlo localmente en PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Luego se abre `http://127.0.0.1:8000` en Chrome. En caso de publicar en Vercel, se debe verificar la URL desplegada; la publicación no sustituye la evidencia de entrenamiento.

### 9. Evidencias para entregar

- Dataset, distribución de G3/clases y gráfico exploratorio.
- Tabla con los cuatro algoritmos, métricas y parámetros ajustados.
- Matrices de confusión de la prueba.
- Tabla o visualización de aportes de la Regresión Logística Direccional.
- Captura del dashboard con una predicción.
- Una predicción sobre un caso de prueba que no intervino en el entrenamiento.
- Explicación de elección y limitaciones, aclarando que la Regresión Logística Direccional se eligió por sus aportes aditivos y direcciones establecidas, mientras Árbol/Random Forest ganaron Accuracy/F1 en la ejecución reportada.

El notebook `entrenamiento_colab.ipynb` permite volver a correr el experimento en Google Colab y descargar resultados para las capturas.

### 10. Limitaciones y uso responsable

El conjunto contiene 395 casos de dos centros portugueses; las métricas de 79 casos de prueba tienen incertidumbre y no garantizan el mismo desempeño en otro contexto. G1/G2 hacen que el uso sea posterior a esas evaluaciones. Las variables reflejan asociaciones históricas, no causas. Una predicción no debe ser usada para sancionar, excluir o reemplazar la valoración de un docente.
