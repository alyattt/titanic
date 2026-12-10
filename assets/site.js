"use strict";

const form = document.querySelector("#simulation");
const model = document.querySelector("#model");
const passengers = document.querySelector("#passengers");
const size = document.querySelector("#size-readout");
const liner = document.querySelector(".liner-size");
const status = document.querySelector("#data-status");
const forecast = document.querySelector("#forecast");
const rocBars = document.querySelector("#roc-bars");
const decimals = new Intl.NumberFormat("ru", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const scores = new Intl.NumberFormat("ru", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const featureNames = { Title: "Обращение в имени", Pclass: "Класс билета", FamilySize: "Размер семьи" };

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function updateSize() {
  size.value = passengers.value;
  const fraction = (passengers.valueAsNumber - 1) / Math.max(1, Number(passengers.max) - 1);
  passengers.style.setProperty("--filled", `${fraction * 100}%`);
  liner.style.setProperty("--size", 0.44 + fraction * 0.56);
}

function showSelection() {
  for (const row of rocBars.children) {
    row.classList.toggle("selected", row.dataset.model === model.value);
  }
}

function barRow(label, score, maximum) {
  const row = document.createElement("li");
  const name = document.createElement("span");
  name.className = "bar-label";
  name.textContent = label;
  const value = document.createElement("span");
  value.className = "bar-value";
  value.textContent = scores.format(score);
  const track = document.createElement("div");
  track.className = "track";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.style.setProperty("--bar-length", `${Math.max(0, score) / maximum * 100}%`);
  track.append(fill);
  row.append(name, track, value);
  return row;
}

function drawCharts(data) {
  for (const [key, { name, rocAuc }] of Object.entries(data.models)) {
    const row = barRow(name, rocAuc, 1);
    row.dataset.model = key;
    rocBars.append(row);
  }
  const importance = document.querySelector("#importance-bars");
  const maximum = Math.ceil(Math.max(...Object.values(data.importance)) * 10) / 10;
  for (const [feature, drop] of Object.entries(data.importance)) {
    importance.append(barRow(featureNames[feature] ?? feature, drop, maximum));
  }
  showSelection();
}

function drawForecast(data) {
  const count = passengers.valueAsNumber;
  const selected = data.models[model.value];
  const survivors = selected.probabilities.slice(0, count).reduce((sum, probability) => sum + probability, 0);
  const actual = data.actual.slice(0, count).reduce((sum, outcome) => sum + outcome, 0);

  setText("forecast-context", `${selected.name} · ${count} чел.`);
  setText("survive", decimals.format(survivors));
  setText("perish", decimals.format(count - survivors));
  setText("actual-outcome", `Факт для этой группы · выжили ${actual} / погибли ${count - actual}`);
  document.querySelector("#survival-bar").style.width = `${survivors / count * 100}%`;
}

async function start() {
  const response = await fetch("assets/results.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();

  passengers.max = data.holdoutRows;
  passengers.value = data.holdoutRows;
  setText("max-passengers", data.holdoutRows);
  setText("dataset-rows", data.datasetRows);
  setText("training-rows", data.trainingRows);
  setText("holdout-rows", data.holdoutRows);
  updateSize();
  drawCharts(data);

  passengers.addEventListener("input", () => {
    updateSize();
    if (!forecast.hidden) drawForecast(data);
  });
  model.addEventListener("change", () => {
    showSelection();
    if (!forecast.hidden) drawForecast(data);
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    drawForecast(data);
    document.querySelector("#forecast-placeholder").hidden = true;
    forecast.hidden = false;
    const heading = document.querySelector("#results-title");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    document.querySelector("#results").scrollIntoView();
  });

  for (const control of form.elements) control.disabled = false;
  status.hidden = true;
}

start().catch((error) => {
  status.textContent = "Не удалось загрузить данные. Обнови страницу, чтобы повторить попытку.";
  console.error(error);
});
