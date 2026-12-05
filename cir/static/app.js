const form = document.querySelector("#search-form");
const input = document.querySelector("#query");
const results = document.querySelector("#results");
const title = document.querySelector("#results-title");
const resultsStatus = document.querySelector("#results-status");
const reset = document.querySelector("#reset");
const similarityLink = document.querySelector("#similarity-link");
const interpretation = document.querySelector("#interpretation");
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

function drawEvidence(frame, evidence, wrist, labelPair) {
  frame.querySelector(".box-overlay")?.remove();
  frame.querySelector(".wrist-marker")?.remove();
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
    if (Object.keys(evidence).length === 2 && (role === "subject" || role === "object")) rect.classList.add(role);
    overlay.append(rect);
    if (labelPair || Object.keys(evidence).length > 2) {
      const tag = textElement("span", `${color+1} · ${entry.label}`, `box-tag evidence-color-${color}`);
      tag.style.left = `${Math.min(84, 100 * x)}%`;
      const tagY = wrist && role === "hand" && bottom < 0.92 ? bottom : y;
      tag.style.top = `${Math.min(90, 100 * tagY)}%`;
      if (wrist && role === "object" && y > 0.08) tag.style.transform = "translateY(-100%)";
      tag.setAttribute("aria-hidden", "true");
      frame.append(tag);
    }
    color++;
  }
  frame.append(overlay);
  if (wrist) {
    const marker = document.createElement("span");
    marker.className = "wrist-marker";
    marker.style.left = `${100 * wrist[0]}%`;
    marker.style.top = `${100 * wrist[1]}%`;
    marker.setAttribute("aria-hidden", "true");
    frame.append(marker);
  }
}

function relationCaption(data) {
  if (data.holding) return "Holding";
  if (data.open_layout?.count) return `${data.open_layout.count} on one ${data.open_layout.support}`;
  const clauses = data.open_layout?.relations || data.scene?.relations || [];
  const relations = data.relationship ? [data.relationship.relation] : clauses.map(clause => clause[1]);
  const words = [...new Set(relations)].map(name => positionNames[name] || name.replaceAll("_", " ")).join(" + ");
  return words ? words[0].toUpperCase() + words.slice(1) : "";
}

function scoreMetrics(result, data) {
  const strip = document.createDocumentFragment();
  function metric(name, value, description) {
    const item = textElement("span", `${name} ${value}`, "score-metric");
    item.title = description;
    strip.append(item, " ");
  }
  if (!Number.isFinite(result.score)) return strip;
  if (result.evidence) {
    let name = "Relation score";
    let meaning = "Score assigned to the selected object boxes by the relationship search.";
    if (data.open_layout?.count) {
      meaning = "Match strength for the requested count on one support, using box positions and detection confidence.";
    } else if (data.holding) {
      name = "Holding score";
      meaning = "Strength of the estimated hand–object match.";
    } else if (data.open_layout || data.scene) {
      name = "Layout score";
      meaning = "Score for the selected boxes under the spatial constraints of the query.";
    } else if (data.object_query) {
      name = "Detection score";
      meaning = "Confidence in the selected object detection.";
    }
    metric(name, result.score.toFixed(3), meaning + " Higher is better.");
  }
  const cosine = result.evidence ? result.similarity_score : result.score;
  if (Number.isFinite(cosine)) {
    const bounded = Math.min(1, Math.max(-1, cosine));
    metric("Cosine", bounded.toFixed(3), "Cosine similarity of the query and whole-image embeddings. Higher is closer.");
    metric("Cosine dist.", (1 - bounded).toFixed(3), "Embedding distance equals one minus cosine similarity. Lower is closer.");
  }
  if (Number.isFinite(result.box_gap_px)) {
    metric("Box gap", `${Number(result.box_gap_px.toFixed(1))} px`, "Shortest edge-to-edge distance between the two boxes in the inspected image. Touching or overlapping boxes have zero gap.");
  }
  return strip;
}

function showPhoto(result, data) {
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
  drawEvidence(document.querySelector("#detail-frame"), result.evidence, result.wrist, Boolean(data.open_layout));
  const legend = document.querySelector("#box-legend");
  legend.hidden = !result.evidence;
  if (result.evidence) {
    const colors = ["Yellow", "Blue", "Pink", "Green", "Purple"];
    legend.textContent = Object.values(result.evidence).map((entry, i) =>
      `${i+1}. ${colors[i]} · ${entry.label}`).join("   /   ") + (result.wrist ? "   /   Dot · wrist" : "");
  }
  document.querySelector("#detail-caption").textContent = result.caption || "No caption is available.";
  const relationName = result.evidence && relationCaption(data);
  const scores = document.querySelector("#detail-score");
  scores.replaceChildren();
  if (relationName) scores.append(textElement("span", relationName, "score-metric"), " ");
  scores.append(scoreMetrics(result, data));
  detail.showModal();
}

function photoCard(result, index, data) {
  const card = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "result-photo";
  button.setAttribute("aria-label", result.caption
    ? `View photo: ${result.caption}`
    : `View photo ${result.image_id}`);
  button.addEventListener("click", () => showPhoto(result, data));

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
    drawEvidence(frame, result.evidence, result.wrist, Boolean(data.open_layout));
    button.append(frame);
  } else {
    button.append(image);
  }

  const label = document.createElement("p");
  label.className = "result-label";
  if (result.score === null) {
    label.append(textElement("span", `COCO ${result.image_id}`));
  } else {
    label.append(textElement("span", `Rank ${index + 1}`));
    const relationName = result.evidence && relationCaption(data);
    if (relationName) label.append(textElement("span", relationName));
  }

  card.append(button, label);
  if (Number.isFinite(result.score)) {
    const metrics = document.createElement("p");
    metrics.className = "result-metrics";
    metrics.append(scoreMetrics(result, data));
    card.append(metrics);
  }
  if (result.caption) card.append(textElement("p", result.caption, "result-caption"));
  return card;
}

async function load(query, relationParams, method = "auto") {
  pending?.abort();
  const request = new AbortController();
  pending = request;
  const params = new URLSearchParams({ q: query, k: "12" });
  if (method === "similarity") params.set("method", method);
  let endpoint = scenesMode ? "/api/scenes" : "/api/gallery";
  if (relationParams) endpoint = `/api/relations/search?${relationParams}`;
  else if (query) endpoint = `/api/search?${params}`;

  title.textContent = query ? `Results for “${query}”` : scenesMode ? "Whole-scene search" : "Gallery preview";
  resultsStatus.textContent = query ? "Searching…" : "Loading photos…";
  reset.hidden = !query || Boolean(relationParams);
  interpretation.hidden = true;
  interpretation.textContent = "";
  reverseQuery.hidden = true;
  similarityLink.hidden = true;
  results.setAttribute("aria-busy", "true");
  results.replaceChildren();
  const slowSearch = setTimeout(() => {
    if (!request.signal.aborted && method !== "similarity" && query) {
      resultsStatus.textContent = "Searching the gallery. Checking new boxes can take a minute…";
    }
  }, 1800);
  try {
    const response = await fetch(endpoint, { signal: request.signal });
    const data = await response.json();
    if (request.signal.aborted) return;
    if (!response.ok) {
      if (response.status === 422 && typeof data.detail === "string") {
        resultsStatus.textContent = data.detail;
        return;
      }
      if (response.status === 503 && query && method !== "similarity" && typeof data.detail === "string") {
        resultsStatus.textContent = data.detail;
        similarityLink.href = searchUrl(query, "similarity");
        similarityLink.hidden = false;
        return;
      }
      throw new Error(`Request failed: ${response.status}`);
    }
    if (data.interpretation && !data.open_layout?.count) {
      interpretation.textContent = data.interpretation;
      interpretation.hidden = false;
    }
    results.replaceChildren(...(data.results || []).map((row, i) => photoCard(row, i, data)));
    if (data.relationship && !relationParams && !data.inferred_categories) {
      const {subject, relation, object} = data.relationship;
      reverseQuery.dataset.query = `the ${object} ${positionNames[relation]} the ${subject}`;
      reverseQuery.hidden = false;
    }
    const count = data.results?.length || 0;
    const gallery = data.image_count.toLocaleString();
    if (Number.isInteger(data.candidate_count)) {
      similarityLink.href = searchUrl(query, "similarity");
      similarityLink.hidden = false;
      const inspected = `${data.candidate_count} candidate photos inspected from ${gallery}`;
      const match = data.holding
        ? (count === 1 ? "possible hold" : "possible holds")
        : (count === 1 ? "layout match" : "layout matches");
      const empty = data.holding ? "No supported hand–object match" : "No matching layout detected";
      resultsStatus.textContent = count
        ? `${count} ${match} shown · ${inspected}`
        : `${empty} · ${inspected}`;
    } else if (data.object_query || data.scene || data.relationship || relationParams) {
      if (!count || data.inferred_categories) {
        similarityLink.href = searchUrl(query, "similarity");
        similarityLink.hidden = false;
      }
      const layout = data.object_query ? "object" : data.scene ? "arrangement" : "object pair";
      resultsStatus.textContent = count
        ? `${count} boxed ${count === 1 ? "match" : "matches"} shown · ${gallery} photos searched`
        : `No matching ${layout} detected in ${gallery} photos.`;
      if (count && data.object_query) resultsStatus.textContent += " · One box per photo";
    } else if (query) {
      resultsStatus.textContent = count
        ? `Image–text similarity · ${count} shown from ${gallery} photos. Positions and actions are unverified.`
        : `No similar photos found in ${gallery} photos.`;
    } else {
      resultsStatus.textContent = scenesMode && !data.available
        ? "You can search this gallery by description."
        : `${gallery} indexed photos`;
    }
  } catch (error) {
    if (request.signal.aborted) return;
    resultsStatus.textContent = query ? "Search failed. Please try again." : "Gallery unavailable. Refresh to retry.";
    console.error(error);
  } finally {
    clearTimeout(slowSearch);
    if (!request.signal.aborted) results.removeAttribute("aria-busy");
  }
}

function searchUrl(query, method = "auto") {
  const location = new URL(window.location);
  for (const field of ["subject", "relation", "object", "method"]) location.searchParams.delete(field);
  if (method === "similarity") location.searchParams.set("method", method);
  if (query) location.searchParams.set("q", query);
  else location.searchParams.delete("q");
  return location.href;
}

function navigate(query) {
  const url = searchUrl(query);
  if (url !== window.location.href) window.history.pushState(null, "", url);
  input.value = query;
  if (relationsMode && !query) selectRelationFromUrl();
  else load(query);
}

function loadUrl() {
  const params = new URLSearchParams(window.location.search);
  const query = (params.get("q") || "").trim().slice(0, 300);
  input.value = query;
  load(query, null, params.get("method"));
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
  if (params.has("q") || relationForm.hidden) {
    loadUrl();
    return;
  }
  input.value = "";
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
    input.value = "";
    const next = new URL(location.href);
    next.search = new URLSearchParams({mode: "relations", ...Object.fromEntries(params)});
    if (next.href !== location.href) history.pushState(null, "", next);
  }
  load(`${subject.value} ${positionNames[relation.value]} ${object.value}`, params);
}

async function showRelationshipMode() {
  document.querySelector("#relation-examples").hidden = false;
  document.querySelector("#caption-examples").hidden = true;
  document.querySelector("#caption-mode").removeAttribute("aria-current");
  document.querySelector("#relation-mode").setAttribute("aria-current", "page");
  document.querySelector("#search-hint").textContent = "Describe a relationship or choose two objects and their positions below.";
  title.textContent = "Relationship search";
  resultsStatus.textContent = "Loading object categories…";
  window.addEventListener("popstate", selectRelationFromUrl);
  if (new URLSearchParams(location.search).has("q")) loadUrl();
  try {
    const response = await fetch("/api/relations");
    if (!response.ok) throw new Error("Cannot load the relationship index.");
    const data = await response.json();
    if (!data.available || !data.labels.length) {
      document.querySelector("#search-hint").textContent = "Type a description to search this gallery.";
      if (!pending) loadUrl();
      return;
    }
    for (const select of [subject, object]) {
      select.replaceChildren(...data.labels.map(label => new Option(label, label)));
    }
    relationForm.hidden = false;
    if (!pending) selectRelationFromUrl();
  } catch (error) {
    document.querySelector("#search-hint").textContent = "The object picker is unavailable. You can still type a query.";
    if (!pending) loadUrl();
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
function showSceneMode() {
  document.querySelector("#caption-mode").removeAttribute("aria-current");
  document.querySelector("#scene-mode").setAttribute("aria-current", "page");
  document.querySelector("#caption-examples").hidden = true;
  document.querySelector("#scene-examples").hidden = false;
  document.querySelector("#search-hint").textContent = "Describe an object layout. “Between” checks the left-to-right order. Boxes mark matched objects.";
  input.placeholder = "A cup between two bottles";
  window.addEventListener("popstate", loadUrl);
  loadUrl();
}

if (relationsMode) {
  showRelationshipMode();
} else if (scenesMode) {
  showSceneMode();
} else {
  window.addEventListener("popstate", loadUrl);
  loadUrl();
}
