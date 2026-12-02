"""Entrena y compara clasificadores para el rendimiento académico.

Uso desde la raíz del proyecto:
    python training/train.py

Se comparan cuatro clasificadores. La Regresión Logística se utiliza como
modelo final explicable: aprende pesos aditivos para las entradas. Los otros
modelos se evalúan en la misma partición para contextualizar el desempeño.
"""
import json
import os
import sys
from pathlib import Path

# Matplotlib necesita una caché escribible; mantenerla dentro del proyecto.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent.parent / ".matplotlib-cache"),
)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.modelos import RegresionLogisticaDireccional


CSV = ROOT / "data" / "student-mat.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42

# Umbrales propuestos; confirmar con el docente antes de entregar.
UMBRAL_MEDIO = 10  # bajo: G3 < 10
UMBRAL_ALTO = 15   # medio: 10 <= G3 < 15; alto: G3 >= 15
NIVELES = ["bajo", "medio", "alto"]

# G3 es la nota final que define el target y nunca se utiliza como entrada.
NUM = ["G1", "G2", "absences", "failures", "studytime"]
CAT = ["schoolsup", "famsup", "paid", "activities"]
FEATURES = NUM + CAT


def recall_bajo_scorer(estimator, X, y):
    """Recall de la clase bajo para usarlo como métrica de validación."""
    pred = estimator.predict(X)
    return recall_score(y, pred, labels=["bajo"], average=None, zero_division=0)[0]


def evaluar(y_real, pred, etiquetas):
    reporte = classification_report(
        y_real, pred, labels=etiquetas, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_real, pred)),
        "macro_precision": float(
            precision_score(y_real, pred, labels=etiquetas, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_real, pred, labels=etiquetas, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_real, pred, labels=etiquetas, average="macro", zero_division=0)
        ),
        "por_clase": {
            clase: {
                metrica: float(reporte[clase][metrica])
                for metrica in ("precision", "recall", "f1-score", "support")
            }
            for clase in etiquetas
        },
        "matriz_confusion": confusion_matrix(y_real, pred, labels=etiquetas).tolist(),
    }


def aportes_por_variable(pipeline, fila, clase):
    """Aportes de las entradas al logit de una clase en la Regresión Logística."""
    pre = pipeline.named_steps["pre"]
    clasificador = pipeline.named_steps["modelo"]
    transformada = pre.transform(fila)
    if hasattr(transformada, "toarray"):
        transformada = transformada.toarray()
    transformada = np.asarray(transformada)[0]
    nombres_codificados = pre.get_feature_names_out()
    indice_clase = list(clasificador.classes_).index(clase)
    coeficientes = clasificador.coef_[indice_clase]
    aportes = {}
    for variable in FEATURES:
        posiciones = [
            i for i, nombre in enumerate(nombres_codificados)
            if nombre.startswith(f"numericas__{variable}")
            or nombre.startswith(f"categoricas__{variable}_")
        ]
        aportes[variable] = float(sum(transformada[i] * coeficientes[i] for i in posiciones))
    return aportes


def guardar_eda(df):
    """Guarda tablas y gráficos exploratorios para el informe."""
    REPORTS.mkdir(exist_ok=True)
    conteos = df["nivel"].value_counts().reindex(NIVELES, fill_value=0)

    resumen = {
        "filas": int(len(df)),
        "columnas": int(df.shape[1] - 1),
        "nulos_total": int(df[FEATURES + ["G3"]].isna().sum().sum()),
        "distribucion_nivel": {k: int(v) for k, v in conteos.items()},
        "G3_promedio_por_nivel": {
            k: float(v) for k, v in df.groupby("nivel", observed=False)["G3"].mean().items()
        },
        "inasistencias_mediana_por_nivel": {
            k: float(v) for k, v in df.groupby("nivel", observed=False)["absences"].median().items()
        },
        "correlacion_G1_G3": float(df["G1"].corr(df["G3"])),
        "correlacion_G2_G3": float(df["G2"].corr(df["G3"])),
    }
    (REPORTS / "resumen_exploratorio.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(df["G3"], bins=range(0, 22), edgecolor="white")
    axes[0, 0].set(title="Distribución de la nota final G3", xlabel="G3 (0 a 20)", ylabel="Estudiantes")

    axes[0, 1].bar(conteos.index, conteos.values, color=["#dc6b6b", "#e5b84b", "#4a9b75"])
    axes[0, 1].set(title="Cantidad de estudiantes por nivel", xlabel="Nivel", ylabel="Estudiantes")

    colores = {"bajo": "#dc6b6b", "medio": "#e5b84b", "alto": "#4a9b75"}
    for nivel in NIVELES:
        sub = df[df["nivel"] == nivel]
        axes[1, 0].scatter(sub["G1"], sub["G3"], label=nivel, alpha=0.65, s=22,
                           color=colores[nivel])
    axes[1, 0].set(title="Nota del primer periodo y nota final", xlabel="G1", ylabel="G3")
    axes[1, 0].legend(title="Nivel")

    axes[1, 1].boxplot(
        [df.loc[df["nivel"] == nivel, "absences"] for nivel in NIVELES],
        tick_labels=NIVELES,
    )
    axes[1, 1].set(title="Inasistencias por nivel", xlabel="Nivel", ylabel="Número de inasistencias")

    fig.tight_layout()
    fig.savefig(REPORTS / "analisis_exploratorio.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return resumen


def construir(modelo, escalar):
    """Preprocesamiento dentro del pipeline para evitar fuga entre particiones."""
    pre = ColumnTransformer(
        [
            ("numericas", StandardScaler() if escalar else "passthrough", NUM),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CAT),
        ]
    )
    return Pipeline([("pre", pre), ("modelo", modelo)])


def mostrar(nombre, r):
    print(f"\n=== {nombre} ===")
    print(
        f"Accuracy={r['accuracy']:.3f} | Macro Precision={r['macro_precision']:.3f} | "
        f"Macro Recall={r['macro_recall']:.3f} | Macro F1={r['macro_f1']:.3f}"
    )
    for clase in NIVELES:
        m = r["por_clase"][clase]
        print(
            f"  {clase:<8} Precision={m['precision']:.3f} "
            f"Recall={m['recall']:.3f} F1={m['f1-score']:.3f} n={int(m['support'])}"
        )
    print("Matriz de confusión (filas=real, columnas=predicho; orden:", NIVELES, ")")
    for fila in r["matriz_confusion"]:
        print(" ", fila)


def main():
    if not CSV.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {CSV}")

    df = pd.read_csv(CSV, sep=";")
    faltan = [c for c in FEATURES + ["G3"] if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {faltan}")
    if "G3" in FEATURES:
        raise ValueError("Fuga de información: G3 no debe ser una variable de entrada.")

    # Categorías según los cortes propuestos en el informe.
    df["nivel"] = np.select(
        [df["G3"] < UMBRAL_MEDIO, df["G3"] < UMBRAL_ALTO],
        ["bajo", "medio"],
        default="alto",
    )

    print(f"Filas: {len(df)} | Columnas originales: {df.shape[1] - 1}")
    print(f"Valores nulos en entradas/target: {int(df[FEATURES + ['G3']].isna().sum().sum())}")
    print("Distribución de G3:\n", df["G3"].describe().to_string())
    print("Distribución de nivel:\n", df["nivel"].value_counts().reindex(NIVELES).to_string())
    eda = guardar_eda(df)
    print("\nResumen exploratorio:", json.dumps(eda, indent=2, ensure_ascii=False))
    print(f"Gráfico EDA guardado en: {REPORTS / 'analisis_exploratorio.png'}")

    X = df[FEATURES]
    y = df["nivel"]
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_test = X.loc[idx_train], X.loc[idx_test]
    y_train, y_test = y.loc[idx_train], y.loc[idx_test]
    print(f"\nEntrenamiento: {len(idx_train)} | Prueba: {len(idx_test)}")

    def recall_bajo_cv(estimator, X_cv, y_cv):
        return recall_score(
            y_cv, estimator.predict(X_cv), labels=["bajo"], average=None, zero_division=0
        )[0]

    candidatos = {
        "Árbol de Decisión": (
            DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            False,
            {"modelo__max_depth": [3, 4, 5, 6, None], "modelo__min_samples_leaf": [1, 5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, class_weight="balanced"),
            False,
            {
                "modelo__n_estimators": [200, 400],
                "modelo__max_depth": [4, 8, None],
                "modelo__min_samples_leaf": [1, 3],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            True,
            {"modelo__n_neighbors": [3, 5, 7, 9, 11, 15], "modelo__weights": ["uniform", "distance"]},
        ),
        "Regresión Logística Direccional": (
            RegresionLogisticaDireccional(
                solver="lbfgs", class_weight="balanced", max_iter=4000, random_state=SEED
            ),
            True,
            {"modelo__C": [0.01, 0.1, 1.0, 10.0]},
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"f1_macro": "f1_macro", "recall_bajo": recall_bajo_cv}
    ajustados = {}
    resultados = {}

    for nombre, (modelo, escalar, grilla) in candidatos.items():
        busqueda = GridSearchCV(
            construir(modelo, escalar), grilla, cv=cv, scoring=scoring,
            refit="f1_macro", n_jobs=1,
        )
        busqueda.fit(X_train, y_train)
        i = busqueda.best_index_
        pred = busqueda.best_estimator_.predict(X_test)
        ajustados[nombre] = busqueda
        resultados[nombre] = {
            "mejores_parametros": busqueda.best_params_,
            "cv_f1_macro": float(busqueda.cv_results_["mean_test_f1_macro"][i]),
            "cv_recall_bajo": float(busqueda.cv_results_["mean_test_recall_bajo"][i]),
            "prueba": evaluar(y_test, pred, NIVELES),
        }

    # La aplicación usa la variante direccional para hacer explícitas las
    # expectativas pedagógicas por variable y exponer sus aportes aditivos.
    elegido = "Regresión Logística Direccional"
    criterio_seleccion = (
        "Regresión Logística Direccional elegida para mostrar aportes aditivos y "
        "respetar direcciones pedagógicas explícitas: notas, estudio, apoyos y "
        "actividades favorecen niveles superiores; inasistencias y fallos los reducen. "
        "Las métricas se comparan con Árbol, Random Forest y KNN."
    )

    # Aprobación complementaria derivada del nivel para que ambos resultados
    # categóricos siempre sean coherentes. No se entrena un segundo modelo.
    pred_elegido = ajustados[elegido].best_estimator_.predict(X_test)
    estado_real = np.where(y_test == "bajo", "no_aprobado", "aprobado")
    estado_pred = np.where(pred_elegido == "bajo", "no_aprobado", "aprobado")
    r_estado = evaluar(estado_real, estado_pred, ["no_aprobado", "aprobado"])

    # Ejemplo reproducible de una fila reservada para prueba, no entrenamiento.
    demo_x = X_test.iloc[[0]]
    demo_modelo = ajustados[elegido].best_estimator_
    demo_pred = str(demo_modelo.predict(demo_x)[0])
    demo_probs = demo_modelo.predict_proba(demo_x)[0]
    demo_entrada = {}
    for columna, valor in demo_x.iloc[0].items():
        if pd.isna(valor):
            demo_entrada[columna] = None
        elif isinstance(valor, (np.integer,)):
            demo_entrada[columna] = int(valor)
        elif isinstance(valor, (np.floating,)):
            demo_entrada[columna] = float(valor)
        else:
            demo_entrada[columna] = str(valor)
    demo = {
        "uso": "Ejemplo de una fila del conjunto de prueba; no participó en el entrenamiento.",
        "nivel_real": str(y_test.iloc[0]),
        "nivel_predicho": demo_pred,
        "probabilidades": {
            str(clase): float(prob)
            for clase, prob in zip(demo_modelo.classes_, demo_probs)
        },
        "entrada": demo_entrada,
        "aportes_logit": aportes_por_variable(demo_modelo, demo_x, demo_pred),
    }

    MODELS.mkdir(exist_ok=True)
    joblib.dump(ajustados[elegido].best_estimator_, MODELS / "modelo_nivel.joblib")
    # Evita que un artefacto binario antiguo se incluya por error en el despliegue.
    legado = MODELS / "modelo_aprobado.joblib"
    if legado.exists():
        legado.unlink()

    meta = {
        "features": FEATURES,
        "numericas": NUM,
        "categoricas": CAT,
        "niveles": NIVELES,
        "umbrales": {"medio_desde": UMBRAL_MEDIO, "alto_desde": UMBRAL_ALTO},
        "criterio_seleccion": criterio_seleccion,
        "modelo_elegido": elegido,
        "semilla": SEED,
        "n_total": int(len(df)),
        "n_entrenamiento": int(len(idx_train)),
        "n_prueba": int(len(idx_test)),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "resumen_exploratorio": eda,
        "resultados": resultados,
        "aprobado_derivado": {"metodo": "nivel != bajo", "prueba": r_estado},
    }
    (MODELS / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS / "prediccion_ejemplo_prueba.json").write_text(
        json.dumps(demo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lineabase = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    r_base = evaluar(y_test, lineabase.predict(X_test), NIVELES)
    salida = [
        f"Filas: {len(df)} | Nulos entradas/target: {int(df[FEATURES + ['G3']].isna().sum().sum())}",
        f"Entrenamiento: {len(idx_train)} | Prueba: {len(idx_test)}",
        f"Criterio de selección: {meta['criterio_seleccion']}",
        "\n=== Línea base (clase mayoritaria) ===",
        f"Accuracy={r_base['accuracy']:.3f} | Macro F1={r_base['macro_f1']:.3f}",
    ]
    for nombre in candidatos:
        r = resultados[nombre]
        p = r["prueba"]
        salida.append(
            f"\n[{nombre}] parámetros={r['mejores_parametros']} | "
            f"CV Recall bajo={r['cv_recall_bajo']:.3f} | CV F1 macro={r['cv_f1_macro']:.3f}"
        )
        salida.append(
            f"PRUEBA: Accuracy={p['accuracy']:.3f} | Precision macro={p['macro_precision']:.3f} | "
            f"Recall macro={p['macro_recall']:.3f} | F1 macro={p['macro_f1']:.3f}"
        )
        for clase in NIVELES:
            m = p["por_clase"][clase]
            salida.append(
                f"  {clase}: precision={m['precision']:.3f} recall={m['recall']:.3f} "
                f"f1={m['f1-score']:.3f} n={int(m['support'])}"
            )
        salida.append(f"  Matriz de confusión (orden {NIVELES}): {p['matriz_confusion']}")

    salida.append(f"\nMODELO ELEGIDO: {elegido}")
    salida.append("Aportes de Regresión Logística Direccional al logit de la clase predicha en el ejemplo:")
    for variable, aporte in demo["aportes_logit"].items():
        salida.append(f"  {variable}: {aporte:+.4f}")
    salida.append(
        f"Aprobado derivado (prueba): Accuracy={r_estado['accuracy']:.3f} | "
        f"Recall no aprobado={r_estado['por_clase']['no_aprobado']['recall']:.3f}"
    )
    salida.append(
        f"Ejemplo de prueba no visto: real={demo['nivel_real']} | "
        f"predicho={demo['nivel_predicho']} | entrada en reports/prediccion_ejemplo_prueba.json"
    )
    salida.append(f"Modelo guardado: {MODELS / 'modelo_nivel.joblib'}")
    texto = "\n".join(salida)
    print("\n" + texto)
    (ROOT / "training" / "resultados_entrenamiento.txt").write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
