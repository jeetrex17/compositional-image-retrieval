const form = document.querySelector("#search-form");
const input = document.querySelector("#query");
const results = document.querySelector("#results");
const title = document.querySelector("#results-title");
const resultsStatus = document.querySelector("#results-status");
const reset = document.querySelector("#reset");
const reverseQuery = document.querySelector("#reverse-query");
const detail = document.querySelector("#photo-detail");
const detailImage = document.querySelector("#detail-image");
const relationForm = document.querySelector("#relationship-form");
const subject = document.querySelector("#subject");
const relation = document.querySelector("#relation");
const object = document.querySelector("#object");
const relationsMode = new URLSearchParams(location.search).get("mode") === "relations";
const scenesMode = new URLSearchParams(location.search).get("mode") === "scenes";
const positionNames = { left: "left of", right: "right of", above: "above", below: "below" };
let pending;

function textElement(tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function drawEvidence(frame, evidence) {
  frame.querySelector(".box-overlay")?.remove();
  frame.querySelectorAll(".box-tag").forEach(tag => tag.remove());
  if (!evidence) return;
  const ns = "http://www.w3.org/2000/svg";
  const overlay = document.createElementNS(ns, "svg");
  overlay.classList.add("box-overlay");
  overlay.setAttribute("viewBox", "0 0 1 1");
  overlay.setAttribute("preserveAspectRatio", "none");
  overlay.setAttribute("aria-hidden", "true");
  let color = 0;
  for (const [role, entry] of Object.entries(evidence)) {
    const [x, y, right, bottom] = entry.box;
    const rect = document.createElementNS(ns, "rect");
    for (const [name, value] of Object.entries({x, y, width: right - x, height: bottom - y})) {
      rect.setAttribute(name, String(value));
    }
    rect.setAttribute("vector-effect", "non-scaling-stroke");
    rect.classList.add(`evidence-color-${color}`);
    if (role === "subject" || role === "object") rect.classList.add(role);
    overlay.append(rect);
    if (Object.keys(evidence).length > 2) {
      const tag = textElement("span", `${color+1} · ${entry.label}`, `box-tag evidence-color-${color}`);
      tag.style.left = `${Math.min(84, 100 * x)}%`;
      tag.style.top = `${Math.min(90, 100 * y)}%`;
      tag.setAttribute("aria-hidden", "true");
      frame.append(tag);
    }
    color++;
  }
  frame.append(overlay);
}

function showPhoto(result) {
  document.querySelector("#detail-title").textContent = `COCO image ${result.image_id}`;
  const source = document.querySelector("#detail-source");
  const size = document.querySelector("#preview-size");
  const original = document.querySelector("#original-photo");
  source.hidden = !result.original_url;
  detailImage.onload = null;
  original.removeAttribute("href");
  if (result.original_url) {
    original.href = result.original_url;
    size.textContent = "Local preview";
    detailImage.onload = () => {
      size.textContent = `Local preview · ${detailImage.naturalWidth} × ${detailImage.naturalHeight} px`;
    };
  }
  detailImage.src = result.image_url;
  detailImage.alt = result.caption || `COCO image ${result.image_id}`;
  drawEvidence(document.querySelector("#detail-frame"), result.evidence);
  const legend = document.querySelector("#box-legend");
  legend.hidden = !result.evidence;
  if (result.evidence) {
    const colors = ["Yellow", "Blue", "Pink", "Green"];
    legend.textContent = Object.values(result.evidence).map((entry, i) =>
      `${i+1}. ${colors[i]} · ${entry.label}`).join("   /   ");
  }
  document.querySelector("#detail-caption").textContent = result.caption || "No caption is available.";
  document.querySelector("#detail-score").textContent = result.score === null
    ? ""
    : `${result.evidence ? "Relationship score" : "Cosine similarity"} ${result.score.toFixed(3)}`;
  detail.showModal();
}

function photoCard(result, index) {
  const card = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "result-photo";
  button.setAttribute("aria-label", result.caption
    ? `View photo: ${result.caption}`
    : `View photo ${result.image_id}`);
  button.addEventListener("click", () => showPhoto(result));

  const image = document.createElement("img");
  image.alt = "";
  image.loading = "lazy";
  image.decoding = "async";
  image.src = result.image_url;
  if (result.evidence) {
    button.classList.add("grounded");
    const frame = document.createElement("span");
    frame.className = "photo-frame";
    frame.append(image);
    drawEvidence(frame, result.evidence);
    button.append(frame);
  } else {
    button.append(image);
  }

  const label = document.createElement("p");
  label.className = "result-label";
  if (result.score === null) {
    label.append(textElement("span", `COCO ${result.image_id}`));
  } else {
    label.append(
      textElement("span", `Rank ${index + 1}`),
      textElement("span", `${result.evidence ? "Relation" : "Cosine"} ${result.score.toFixed(3)}`),
    );
  }

  card.append(button, label);
  if (result.caption) card.append(textElement("p", result.caption, "result-caption"));
  return card;
}

async function load(query, relationParams) {
  pending?.abort();
  const request = new AbortController();
  pending = request;
  const params = new URLSearchParams({ q: query, k: "12" });
  const endpoint = relationParams ? `/api/relations/search?${relationParams}`
    : query ? `${scenesMode ? "/api/scenes/search" : "/api/search"}?${params}` : scenesMode ? "/api/scenes" : "/api/gallery";

  title.textContent = query ? `Results for “${query}”` : scenesMode ? "Whole-scene search" : "Gallery preview";
  resultsStatus.textContent = query ? "Searching…" : "Loading photos…";
  reset.hidden = !query || relationsMode;
  reverseQuery.hidden = true;
  results.setAttribute("aria-busy", "true");
  results.replaceChildren();
  try {
    const response = await fetch(endpoint, { signal: request.signal });
    const data = await response.json();
    if (!response.ok) {
      if (scenesMode && typeof data.detail === "string") {
        resultsStatus.textContent = data.detail;
        return;
      }
      throw new Error(`Request failed: ${response.status}`);
    }
    if (request.signal.aborted) return;
    results.replaceChildren(...(data.results || []).map(photoCard));
    if (data.relationship) {
      const {subject, relation, object} = data.relationship;
      reverseQuery.dataset.query = `the ${object} ${positionNames[relation]} the ${subject}`;
      reverseQuery.hidden = false;
    }
    if (data.scene) {
      const count = data.results.length;
      const gallery = data.image_count.toLocaleString();
      resultsStatus.textContent = count ? `${count} matches shown · ${gallery} photos searched`
        : `No matching arrangement in ${gallery} photos.`;
    } else if (query) {
      const count = data.results.length;
      resultsStatus.textContent = count ? `${count} ${count === 1 ? "photo" : "photos"}` : relationParams || data.relationship ? "No indexed object pair matches this relationship." : "No photos found.";
    } else {
      resultsStatus.textContent = `${data.image_count.toLocaleString()} indexed photos`;
    }
  } catch (error) {
    if (request.signal.aborted) return;
    resultsStatus.textContent = query ? "Search failed. Please try again." : "Gallery unavailable. Refresh to retry.";
    console.error(error);
  } finally {
    if (!request.signal.aborted) results.removeAttribute("aria-busy");
  }
}

function navigate(query) {
  const location = new URL(window.location);
  if (query) location.searchParams.set("q", query);
  else location.searchParams.delete("q");
  if (location.href !== window.location.href) window.history.pushState(null, "", location);
  input.value = query;
  load(query);
}

function loadUrl() {
  const query = (new URLSearchParams(window.location.search).get("q") || "").trim().slice(0, 300);
  input.value = query;
  load(query);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (query) navigate(query);
  else {
    input.value = "";
    input.reportValidity();
  }
});
document.querySelectorAll("[data-query]").forEach((button) => {
  button.addEventListener("click", () => navigate(button.dataset.query));
});
reverseQuery.addEventListener("click", () => navigate(reverseQuery.dataset.query));
reset.addEventListener("click", () => {
  navigate("");
  input.focus();
});
function selectRelationFromUrl() {
  const params = new URLSearchParams(location.search);
  for (const [select, preferred] of [[subject, "person"], [object, "bicycle"], [relation, "left"]]) {
    const options = Array.from(select.options, option => option.value);
    const value = params.get(select.name);
    select.value = options.includes(value) ? value : options.includes(preferred) ? preferred : options[0];
  }
  searchRelation(false);
}

function searchRelation(updateUrl) {
  const params = new URLSearchParams(new FormData(relationForm));
  if (updateUrl) {
    const next = new URL(location.href);
    next.search = new URLSearchParams({mode: "relations", ...Object.fromEntries(params)});
    if (next.href !== location.href) history.pushState(null, "", next);
  }
  load(`${subject.value} ${positionNames[relation.value]} ${object.value}`, params);
}

async function showRelationshipMode() {
  form.hidden = true;
  document.querySelector("#caption-examples").hidden = true;
  document.querySelector("#caption-mode").removeAttribute("aria-current");
  document.querySelector("#relation-mode").setAttribute("aria-current", "page");
  document.querySelector("#search-hint").textContent = "Choose two objects and their positions. Solid yellow marks the first object and dashed blue marks the second.";
  title.textContent = "Relationship search";
  resultsStatus.textContent = "Loading object categories…";
  try {
    const response = await fetch("/api/relations");
    if (!response.ok) throw new Error("Cannot load the relationship index.");
    const data = await response.json();
    if (!data.available || !data.labels.length) {
      resultsStatus.textContent = "Relationship search is unavailable. You can still search by description.";
      return;
    }
    for (const select of [subject, object]) {
      select.replaceChildren(...data.labels.map(label => new Option(label, label)));
    }
    relationForm.hidden = false;
    selectRelationFromUrl();
    window.addEventListener("popstate", selectRelationFromUrl);
  } catch (error) {
    resultsStatus.textContent = "Relationship index unavailable. Refresh to retry.";
    console.error(error);
  }
}

relationForm.addEventListener("submit", event => {
  event.preventDefault();
  searchRelation(true);
});
document.querySelector("#swap-objects").addEventListener("click", () => {
  [subject.value, object.value] = [object.value, subject.value];
  searchRelation(true);
});
async function showSceneMode() {
  document.querySelector("#caption-mode").removeAttribute("aria-current");
  document.querySelector("#scene-mode").setAttribute("aria-current", "page");
  document.querySelector("#caption-examples").hidden = true;
  document.querySelector("#scene-examples").hidden = false;
  document.querySelector("#search-hint").textContent = "Find a layout with three objects. Numbered boxes show which objects satisfy every part of the query.";
  input.placeholder = "A cup between two bottles";
  try {
    const response = await fetch("/api/scenes");
    if (!response.ok) throw new Error("Scene index unavailable");
    const meta = await response.json();
    if (!meta.available) {
      form.hidden = true;
      document.querySelector("#scene-examples").hidden = true;
      resultsStatus.textContent = "Whole-scene search is unavailable for this gallery.";
      return;
    }
    const start = new URLSearchParams(location.search).get("q");
    if (start) loadUrl();
    else {
      title.textContent = "Whole-scene search";
      resultsStatus.textContent = `${meta.image_count.toLocaleString()} photos indexed`;
    }
    window.addEventListener("popstate", loadUrl);
  } catch (error) {
    resultsStatus.textContent = "Scene index unavailable. Refresh to retry.";
    console.error(error);
  }
}

if (relationsMode) {
  showRelationshipMode();
} else if (scenesMode) {
  showSceneMode();
} else {
  window.addEventListener("popstate", loadUrl);
  loadUrl();
}
