"""Estimadores de aprendizaje usados por la aplicación y el entrenamiento."""
import numpy as np
from sklearn.linear_model import LogisticRegression


NIVELES_ORDENADOS = ["bajo", "medio", "alto"]
NUMERICAS = ["G1", "G2", "absences", "failures", "studytime"]
CATEGORICAS = ["schoolsup", "famsup", "paid", "activities"]


def proyectar_orden(valores, direccion, margen=0.05):
    """Proyecta tres coeficientes para que su orden respete una dirección."""
    vector = np.asarray(valores, dtype=float)
    if direccion < 0:
        vector = -vector
    ajustado = vector - margen * np.arange(len(vector))
    bloques = [[float(v), 1] for v in ajustado]
    i = 0
    while i < len(bloques) - 1:
        if bloques[i][0] > bloques[i + 1][0]:
            peso = bloques[i][1] + bloques[i + 1][1]
            media = (
                bloques[i][0] * bloques[i][1]
                + bloques[i + 1][0] * bloques[i + 1][1]
            ) / peso
            bloques[i:i + 2] = [[media, peso]]
            i = max(0, i - 1)
        else:
            i += 1
    monotono = np.concatenate([np.repeat(media, peso) for media, peso in bloques])
    resultado = monotono + margen * np.arange(len(vector))
    return -resultado if direccion < 0 else resultado


class RegresionLogisticaDireccional(LogisticRegression):
    """Regresión logística aditiva con direcciones pedagógicas explícitas."""

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        orden_clases = [list(self.classes_).index(nivel) for nivel in NIVELES_ORDENADOS]

        for columna, variable in enumerate(NUMERICAS):
            direccion = -1 if variable in ("absences", "failures") else 1
            self.coef_[orden_clases, columna] = proyectar_orden(
                self.coef_[orden_clases, columna], direccion
            )

        # OneHotEncoder ordena las dos categorías como no, yes.
        inicio = len(NUMERICAS)
        for i, _variable in enumerate(CATEGORICAS):
            no_col, yes_col = inicio + 2 * i, inicio + 2 * i + 1
            diferencia = self.coef_[:, yes_col] - self.coef_[:, no_col]
            diferencia = proyectar_orden(diferencia[orden_clases], 1)
            media = (self.coef_[:, yes_col] + self.coef_[:, no_col]) / 2
            self.coef_[orden_clases, no_col] = media[orden_clases] - diferencia / 2
            self.coef_[orden_clases, yes_col] = media[orden_clases] + diferencia / 2
        return self
