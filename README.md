# Predicción del rendimiento académico

Proyecto del trabajo final: prepara el dataset de Matemáticas `student-mat.csv`, compara tres clasificadores supervisados y ofrece una aplicación para estimar el nivel académico bajo, medio o alto.

## Dataset

El proyecto usa únicamente `data/student-mat.csv`, con 395 registros y datos de dos escuelas secundarias de Portugal. El archivo usa `;` como separador. `G3` es la nota final y se utiliza para crear el nivel objetivo; nunca se usa como entrada. `absences` cuenta inasistencias. `activities` indica participación en actividades extracurriculares, no participación en clase ni entrega de tareas.

El formulario se limita a variables académicas y de apoyo: `G1` y `G2` (mostradas como “Nota 1” y “Nota 2”), `absences`, `failures`, `studytime`, `schoolsup`, `famsup`, `paid` y `activities`. Se excluyen edad, educación de los padres e intención de estudiar educación superior.

Los umbrales del proyecto son propuestas que deben confirmarse con el docente:

- Bajo: `G3 < 10`.
- Medio: `10 <= G3 < 15`.
- Alto: `G3 >= 15`.

## Estructura

```text
rendimiento-estudiantes/
├── app/
│   ├── main.py
│   └── static/                 # interfaz del dashboard
├── data/
│   └── student-mat.csv
├── models/                     # artefacto y metadatos generados
├── reports/                    # gráficos y resumen exploratorio generados
├── training/
│   ├── train.py
│   └── resultados_entrenamiento.txt
├── requirements.txt
└── INFORME.md
```

## Entrenar y comparar los modelos

Desde PowerShell, en la carpeta raíz del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe training\train.py
```

El script prepara las variables, crea el target de tres niveles, guarda el análisis exploratorio en `reports/`, compara Árbol de Decisión, Random Forest y KNN mediante validación cruzada estratificada, evalúa el modelo final en una partición de prueba y guarda resultados en `training/resultados_entrenamiento.txt` y `models/metadata.json`.

El criterio de selección prioriza el Recall de la clase `bajo` en validación cruzada y usa F1 macro para desempatar. Esto pone atención en encontrar a los estudiantes que podrían necesitar seguimiento. Las cifras generadas en tu ejecución son las que se deben trasladar al informe; no reutilices métricas de una ejecución anterior si cambiaste código o entorno.

La aplicación carga un solo modelo de tres clases. La etiqueta de aprobación se deriva del nivel predicho (bajo = no aprobaría; medio/alto = aprobaría), para que los dos resultados categóricos no se contradigan. La probabilidad de aprobación es la suma de las probabilidades de medio y alto.

## Ejecutar el dashboard localmente

Después de entrenar y generar `models/modelo_nivel.joblib`:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Abre `http://127.0.0.1:8000` en Chrome. La documentación interactiva de la API queda en `http://127.0.0.1:8000/docs` y el estado del modelo en `http://127.0.0.1:8000/api/health`.

Prueba el formulario con ejemplos y conserva capturas del dashboard, de las métricas, las matrices de confusión y los gráficos de `reports/`. Para demostrar predicciones sobre datos no vistos, usa filas de la partición de prueba o ejemplos independientes; no presentes una predicción sobre una fila de entrenamiento como evidencia de generalización.

## Despliegue opcional en Vercel

Vercel no es requisito explícito del trabajo; la aplicación local puede servir como interfaz funcional para la presentación. Si se desea publicar, primero confirma que el proyecto funciona localmente, entrena el modelo en el entorno que usarás y despliega el código junto con `models/modelo_nivel.joblib` y `models/metadata.json`. Después comprueba la página, `/api/health` y `/api/predict` en la URL desplegada.

## Límites

El conjunto contiene 395 casos de dos escuelas portuguesas. Sus resultados no garantizan el mismo desempeño en otros centros o poblaciones. Las predicciones son orientativas, no un diagnóstico ni un mecanismo automático de sanción o exclusión. Las entradas incluyen G1 y G2, por lo que la predicción solo corresponde a un momento en que esas notas ya existen.
