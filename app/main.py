"""API FastAPI y dashboard estático para la demo de rendimiento académico.

Local:   uvicorn app.main:app --reload
Vercel:  expone la instancia `app` como función Python.
"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"

# El dashboard carga un solo clasificador de tres niveles.
modelo_nivel = joblib.load(ROOT / "models" / "modelo_nivel.joblib")
meta = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))

app = FastAPI(title="Predicción orientativa del rendimiento académico")

class Estudiante(BaseModel):
    """Variables de entrada con los mismos nombres y rangos del dataset."""

    G1: int = Field(ge=0, le=20, description="Nota del primer periodo (0-20)")
    G2: int = Field(ge=0, le=20, description="Nota del segundo periodo (0-20)")
    absences: int = Field(ge=0, le=100, description="Número de inasistencias")
    failures: int = Field(ge=0, le=3, description="Cursos reprobados previamente; 3 representa tres o más")
    studytime: int = Field(ge=1, le=4, description="Horas de estudio semanal codificadas 1-4")
    schoolsup: Literal["yes", "no"]
    famsup: Literal["yes", "no"]
    paid: Literal["yes", "no"]
    activities: Literal["yes", "no"]


@app.get("/api/health")
def health():
    return {"estado": "ok", "modelo_nivel": meta["modelo_elegido"]}


@app.get("/api/info")
def info():
    resultado = meta["resultados"][meta["modelo_elegido"]]["prueba"]
    aprobado = meta["aprobado_derivado"]["prueba"]
    return {
        "modelo_elegido": meta["modelo_elegido"],
        "criterio_seleccion": meta["criterio_seleccion"],
        "umbrales": meta["umbrales"],
        "n_entrenamiento": meta["n_entrenamiento"],
        "n_prueba": meta["n_prueba"],
        "metricas_nivel": resultado,
        "metricas_aprobado_derivado": aprobado,
    }


@app.post("/api/predict")
def predict(est: Estudiante):
    fila = pd.DataFrame([est.model_dump()])[meta["features"]]
    nivel = str(modelo_nivel.predict(fila)[0])
    probabilidades = dict(zip(modelo_nivel.classes_, modelo_nivel.predict_proba(fila)[0]))

    # El corte de aprobación coincide con nivel != bajo. Se deriva del mismo
    # clasificador para evitar que dos modelos independientes se contradigan.
    aprobado = nivel != "bajo"
    prob_aprobado = float(probabilidades.get("medio", 0.0) + probabilidades.get("alto", 0.0))
    caso_limite = aprobado != (prob_aprobado >= 0.5)

    return {
        "nivel": nivel,
        "probabilidades_nivel": {k: round(float(v), 4) for k, v in probabilidades.items()},
        "aprobado": aprobado,
        "probabilidad_aprobado": round(prob_aprobado, 4),
        "caso_limite": caso_limite,
        "aviso": "Resultado orientativo; no reemplaza la evaluación docente.",
    }


@app.get("/")
def inicio():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
