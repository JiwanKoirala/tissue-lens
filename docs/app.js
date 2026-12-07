"use strict";

const report = window.TISSUE_LENS;
const byId = (id) => document.getElementById(id);
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const ranked = (scores) => scores.map((score, label) => ({score, label}))
  .sort((a, b) => b.score - a.score);

if (report) {
  setupExplorer();
  setupEvaluation();
} else {
  byId("load-error").hidden = false;
}

function setupExplorer() {
  const filter = byId("filter");
  const cases = byId("cases");
  const overlay = byId("overlay");
  const modeButtons = [...document.querySelectorAll("[data-mode]")];
  let mode = "color";
  let shown = [];

  function render() {
    const index = cases.selectedIndex;
    byId("previous").disabled = index <= 0;
    byId("next").disabled = index < 0 || index >= shown.length - 1;
    const item = shown[index];
    if (!item) {
      byId("patch").removeAttribute("src");
      byId("patch").alt = "";
      byId("prediction").textContent = "No matching patches";
      byId("status").textContent = "";
      byId("truth").textContent = "";
      byId("scores").replaceChildren();
      byId("paired").textContent = "";
      return;
    }

    const top = ranked(item[mode]).slice(0, 3);
    const correct = top[0].label === item.label;
    const patch = byId("patch");
    patch.src = `assets/${item.id}-${mode}-${overlay.checked ? "cam" : "input"}.png`;
    patch.alt = `Test patch ${item.id}, ${mode === "color" ? "original color" : "grayscale"}${overlay.checked ? ", with Grad-CAM overlay" : ""}`;
    byId("prediction").textContent = report.labels[top[0].label];
    const status = byId("status");
    status.textContent = correct ? "Matches dataset label" : "Incorrect prediction";
    status.className = correct ? "status match" : "status miss";
    byId("truth").textContent = report.labels[item.label];

    byId("scores").replaceChildren(...top.map(({score, label}) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = report.labels[label];
      const value = document.createElement("span");
      value.textContent = percent(score);
      const bar = document.createElement("div");
      bar.className = "bar";
      bar.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.style.width = percent(score);
      bar.append(fill);
      row.append(name, value, bar);
      return row;
    }));

    const color = ranked(item.color)[0];
    const gray = ranked(item.gray)[0];
    byId("paired").textContent = color.label === gray.label
      ? `Top class stays the same in grayscale (${percent(color.score)} → ${percent(gray.score)} softmax score).`
      : `Removing color changes the top class from ${report.labels[color.label]} to ${report.labels[gray.label]}.`;
  }

  function populate() {
    const selected = cases.value;
    shown = report.cases.filter((item) => {
      const colorCorrect = ranked(item.color)[0].label === item.label;
      const grayCorrect = ranked(item.gray)[0].label === item.label;
      if (filter.value === "errors") return !(mode === "color" ? colorCorrect : grayCorrect);
      if (filter.value === "lost") return colorCorrect && !grayCorrect;
      return true;
    });
    cases.replaceChildren(...shown.map((item) =>
      new Option(`#${String(item.id).padStart(4, "0")} · ${report.labels[item.label]}`, item.id)));
    if (shown.some((item) => String(item.id) === selected)) cases.value = selected;
    cases.disabled = shown.length === 0;
    render();
  }

  modeButtons.forEach((button) => button.addEventListener("click", () => {
    mode = button.dataset.mode;
    modeButtons.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    if (filter.value === "errors") populate();
    else render();
  }));
  byId("previous").addEventListener("click", () => { cases.selectedIndex -= 1; render(); });
  byId("next").addEventListener("click", () => { cases.selectedIndex += 1; render(); });
  filter.addEventListener("change", populate);
  cases.addEventListener("change", render);
  overlay.addEventListener("change", render);
  byId("total-cases").textContent = `${report.cases.length} demo cases`;
  byId("lab").hidden = false;
  // Open on a case that demonstrates the color experiment.
  const showcase = report.cases.find((item) => ranked(item.color)[0].label === item.label
    && ranked(item.gray)[0].label !== item.label);
  populate();
  if (showcase) {
    cases.value = String(showcase.id);
    render();
  }
}

function setupEvaluation() {
  const mode = byId("matrix-mode");
  const abbreviations = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"];
  byId("eval-summary").textContent = `Same CNN, same ${report.testCount.toLocaleString()} test patches, with and without color.`;
  const stats = [
    ["Color accuracy", `${(report.color.accuracy * 100).toFixed(2)}%`],
    ["Grayscale accuracy", `${(report.gray.accuracy * 100).toFixed(2)}%`],
    ["Color macro F1", report.color.macroF1.toFixed(3)],
    ["Grayscale macro F1", report.gray.macroF1.toFixed(3)],
    ["Changed predictions", `${report.flipped.toLocaleString()} / ${report.testCount.toLocaleString()}`],
  ];
  byId("stats").replaceChildren(...stats.map(([label, value]) => {
    const stat = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    stat.append(term, detail);
    return stat;
  }));

  function renderMatrix() {
    const evaluation = report[mode.value];
    const table = document.createElement("table");
    table.setAttribute("aria-label", `Confusion matrix, macro F1 ${evaluation.macroF1.toFixed(3)}`);
    const header = table.createTHead().insertRow();
    ["Actual / Predicted", ...abbreviations].forEach((name, index) => {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = name;
      if (index > 0) {
        cell.title = report.labels[index - 1];
        cell.setAttribute("aria-label", cell.title);
      }
      header.append(cell);
    });
    const body = table.createTBody();
    evaluation.confusion.forEach((counts, actual) => {
      const row = body.insertRow();
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = report.labels[actual];
      row.append(label);
      const total = counts.reduce((sum, count) => sum + count, 0);
      counts.forEach((count, predicted) => {
        const cell = row.insertCell();
        cell.textContent = String(count);
        cell.style.backgroundColor = `rgb(174 73 118 / ${total ? .5 * count / total : 0})`;
        cell.title = `Actual ${report.labels[actual]} · Predicted ${report.labels[predicted]} · ${count} patches`;
      });
    });
    byId("matrix").replaceChildren(table);
  }
  mode.addEventListener("change", renderMatrix);
  renderMatrix();
}
