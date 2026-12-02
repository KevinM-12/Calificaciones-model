const form = document.getElementById("form");
const NUMERICOS = ["G1", "G2", "absences", "failures", "studytime"];
const COLORES = { bajo: "#e87562", medio: "#d9a43e", alto: "#43a77b" };
const submitButton = form.querySelector(".submit-button");
const submitLabel = submitButton.querySelector("span");

// Valores de muestra para recorrer rápidamente los tres tipos de caso.
const EJEMPLOS = {
  bajo:  { G1: 6,  G2: 5,  absences: 12, failures: 2, studytime: 1, schoolsup: "no", famsup: "no",  paid: "no", activities: "no" },
  medio: { G1: 11, G2: 11, absences: 4,  failures: 0, studytime: 2, schoolsup: "no", famsup: "yes", paid: "no", activities: "yes" },
  alto:  { G1: 16, G2: 17, absences: 2,  failures: 0, studytime: 3, schoolsup: "no", famsup: "yes", paid: "yes", activities: "yes" },
};

document.querySelectorAll("[data-ej]").forEach((button) => {
  button.addEventListener("click", () => {
    const values = EJEMPLOS[button.dataset.ej];
    Object.entries(values).forEach(([key, value]) => {
      form.elements[key].value = value;
    });
    form.elements.G1.focus();
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const datos = Object.fromEntries(new FormData(form).entries());
  NUMERICOS.forEach((key) => { datos[key] = Number(datos[key]); });

  submitButton.disabled = true;
  submitLabel.textContent = "Calculando…";
  document.getElementById("error-state").hidden = true;
  document.getElementById("result-description").textContent = "Procesando tus datos";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(datos),
    });

    if (!response.ok) {
      let detail = "Revisa los datos ingresados e inténtalo de nuevo.";
      try {
        const body = await response.json();
        if (body.detail) detail = Array.isArray(body.detail) ? detail : body.detail;
      } catch (_) { /* Mantener el mensaje general si la respuesta no es JSON. */ }
      throw new Error(detail);
    }

    mostrar(await response.json());
  } catch (error) {
    document.getElementById("result-content").hidden = true;
    document.getElementById("empty-state").hidden = true;
    document.getElementById("error-state").hidden = false;
    document.getElementById("error-state").textContent = error.message || "No se pudo obtener la predicción.";
    document.getElementById("result-description").textContent = "No se pudo completar";
  } finally {
    submitButton.disabled = false;
    submitLabel.textContent = "Ver predicción";
  }
});

function mostrar(resultado) {
  document.getElementById("empty-state").hidden = true;
  document.getElementById("error-state").hidden = true;
  document.getElementById("result-content").hidden = false;
  document.getElementById("result-description").textContent = "Estimación lista";

  const nivelTile = document.getElementById("level-tile");
  nivelTile.className = `result-tile level-tile level-${resultado.nivel}`;
  document.getElementById("nivel").textContent = resultado.nivel;

  const approvalTile = document.getElementById("approval-tile");
  approvalTile.className = `result-tile approval-tile ${resultado.aprobado ? "is-approved" : "is-not-approved"}`;
  document.getElementById("aprobado").textContent = resultado.aprobado ? "Aprobaría" : "No aprobaría";
  document.getElementById("approval-percent").textContent =
    `${Math.round(resultado.probabilidad_aprobado * 100)}% de probabilidad`;

  const aviso = document.getElementById("caso-limite");
  aviso.hidden = !resultado.caso_limite;
  aviso.textContent = resultado.caso_limite
    ? "Resultado cercano al límite. Revisa los datos antes de interpretarlo."
    : "";

  const bars = document.getElementById("barras");
  bars.replaceChildren();
  ["bajo", "medio", "alto"].forEach((clase) => {
    const value = Math.round((resultado.probabilidades_nivel[clase] || 0) * 100);
    const row = document.createElement("div");
    row.className = "prob-row";

    const label = document.createElement("span");
    label.className = "prob-row-label";
    label.textContent = clase;

    const track = document.createElement("div");
    track.className = "prob-track";
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `Probabilidad de nivel ${clase}`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(value));

    const fill = document.createElement("div");
    fill.className = `prob-fill ${clase}`;
    fill.style.width = `${value}%`;
    fill.style.backgroundColor = COLORES[clase];
    track.appendChild(fill);

    const percent = document.createElement("span");
    percent.className = "prob-value";
    percent.textContent = `${value}%`;

    row.append(label, track, percent);
    bars.appendChild(row);
  });

}
