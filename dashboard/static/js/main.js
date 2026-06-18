/**
 * CFSS Dashboard — Main JavaScript
 * D3.js interactive DAG + effect chart rendering
 */

// =========================================================================
// State
// =========================================================================
let appState = {
    data: null,
    loading: false,
};

// =========================================================================
// API Calls
// =========================================================================

async function runDemo() {
    showLoading("Running CFSS pipeline on synthetic data...");
    updateSteps(1);
    try {
        const res = await fetch("/api/demo");
        const json = await res.json();
        if (json.status === "success") {
            appState.data = json.data;
            renderResults(json.data);
            completeAllSteps();
        } else {
            alert("Error: " + json.message);
        }
    } catch (e) {
        alert("Connection error: " + e.message);
    }
    hideLoading();
}

async function uploadAndAnalyze() {
    const fileInput = document.getElementById("file-input");
    const targetInput = document.getElementById("target-input");

    if (!fileInput.files.length) {
        alert("Please select a CSV file.");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    if (targetInput.value) {
        formData.append("target", targetInput.value);
    }

    showLoading("Analyzing your dataset...");
    updateSteps(1);
    try {
        const res = await fetch("/api/analyze", { method: "POST", body: formData });
        const json = await res.json();
        if (json.status === "success") {
            appState.data = json.data;
            renderResults(json.data);
            completeAllSteps();
        } else {
            alert("Error: " + json.message);
        }
    } catch (e) {
        alert("Connection error: " + e.message);
    }
    hideLoading();
}

// =========================================================================
// Rendering
// =========================================================================

function renderResults(data) {
    // Stats
    renderStats(data.stats);
    // DAG
    renderDAG(data.graph);
    // Effect Chart
    renderEffectChart(data.ranking);
    // Feature Table
    renderFeatureTable(data.ranking, data.identifiability);
    // Report
    document.getElementById("report-content").textContent = data.report;
    // Show results section
    document.getElementById("results-section").style.display = "block";
}

function renderStats(stats) {
    document.getElementById("stat-total").textContent = stats.total_features;
    document.getElementById("stat-identifiable").textContent = stats.identifiable;
    document.getElementById("stat-selected").textContent = stats.selected;
    document.getElementById("stat-samples").textContent = stats.samples.toLocaleString();
}

// =========================================================================
// D3.js DAG Visualization
// =========================================================================

function renderDAG(graphData) {
    const container = document.getElementById("dag-container");
    container.innerHTML = "";

    const width = container.clientWidth;
    const height = container.clientHeight || 450;

    const svg = d3.select(container).append("svg")
        .attr("viewBox", `0 0 ${width} ${height}`)
        .attr("preserveAspectRatio", "xMidYMid meet");

    // Defs for arrow markers and gradients
    const defs = svg.append("defs");

    defs.append("marker")
        .attr("id", "arrowhead")
        .attr("viewBox", "0 -5 10 10")
        .attr("refX", 22)
        .attr("refY", 0)
        .attr("markerWidth", 8)
        .attr("markerHeight", 8)
        .attr("orient", "auto")
        .append("path")
        .attr("d", "M0,-5L10,0L0,5")
        .attr("fill", "#667eea");

    // Glow filter
    const filter = defs.append("filter").attr("id", "glow");
    filter.append("feGaussianBlur").attr("stdDeviation", "3").attr("result", "blur");
    filter.append("feMerge")
        .selectAll("feMergeNode")
        .data(["blur", "SourceGraphic"])
        .enter()
        .append("feMergeNode")
        .attr("in", d => d);

    // Color mapping
    const colorMap = {
        target: "#f093fb",
        selected: "#00d4aa",
        feature: "#667eea"
    };

    // Force simulation
    const simulation = d3.forceSimulation(graphData.nodes)
        .force("link", d3.forceLink(graphData.links).id(d => d.id).distance(120))
        .force("charge", d3.forceManyBody().strength(-400))
        .force("center", d3.forceCenter(width / 2, height / 2))
        .force("collision", d3.forceCollide().radius(35));

    // Links
    const link = svg.append("g")
        .selectAll("line")
        .data(graphData.links)
        .enter().append("line")
        .attr("stroke", "rgba(102, 126, 234, 0.4)")
        .attr("stroke-width", 2)
        .attr("marker-end", "url(#arrowhead)");

    // Node groups
    const node = svg.append("g")
        .selectAll("g")
        .data(graphData.nodes)
        .enter().append("g")
        .call(d3.drag()
            .on("start", dragstarted)
            .on("drag", dragged)
            .on("end", dragended));

    // Node circles
    node.append("circle")
        .attr("r", d => d.type === "target" ? 22 : 18)
        .attr("fill", d => colorMap[d.type] || colorMap.feature)
        .attr("stroke", "rgba(255,255,255,0.3)")
        .attr("stroke-width", 2)
        .attr("filter", "url(#glow)")
        .style("cursor", "pointer")
        .on("mouseover", function() {
            d3.select(this).transition().duration(200).attr("r", d => (d.type === "target" ? 26 : 22));
        })
        .on("mouseout", function() {
            d3.select(this).transition().duration(200).attr("r", d => (d.type === "target" ? 22 : 18));
        });

    // Node labels
    node.append("text")
        .text(d => d.id.length > 12 ? d.id.slice(0, 10) + "…" : d.id)
        .attr("text-anchor", "middle")
        .attr("dy", d => d.type === "target" ? -30 : -26)
        .attr("fill", "white")
        .attr("font-size", "11px")
        .attr("font-weight", "600")
        .attr("font-family", "Inter, sans-serif");

    // Tick
    simulation.on("tick", () => {
        link
            .attr("x1", d => d.source.x)
            .attr("y1", d => d.source.y)
            .attr("x2", d => d.target.x)
            .attr("y2", d => d.target.y);
        node.attr("transform", d => `translate(${d.x},${d.y})`);
    });

    // Drag functions
    function dragstarted(event) {
        if (!event.active) simulation.alphaTarget(0.3).restart();
        event.subject.fx = event.subject.x;
        event.subject.fy = event.subject.y;
    }
    function dragged(event) {
        event.subject.fx = event.x;
        event.subject.fy = event.y;
    }
    function dragended(event) {
        if (!event.active) simulation.alphaTarget(0);
        event.subject.fx = null;
        event.subject.fy = null;
    }
}

// =========================================================================
// Effect Chart
// =========================================================================

function renderEffectChart(ranking) {
    const container = document.getElementById("effect-chart");
    container.innerHTML = "";

    const allEffects = [
        ...ranking.selected.map(e => ({ ...e, status: "selected" })),
        ...ranking.rejected.map(e => ({ ...e, status: "rejected" })),
    ].sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));

    const maxEffect = Math.max(...allEffects.map(e => Math.abs(e.effect)), 0.1);

    allEffects.forEach(e => {
        const pct = (Math.abs(e.effect) / maxEffect) * 100;
        const group = document.createElement("div");
        group.className = "effect-bar-group";
        group.innerHTML = `
            <div class="effect-bar-label">
                <span class="feature-name">${e.feature}
                    <span class="badge badge-${e.strategy}">${e.strategy}</span>
                    <span class="badge badge-${e.status}">${e.status}</span>
                </span>
                <span class="effect-value">${e.effect >= 0 ? "+" : ""}${e.effect.toFixed(4)}
                    [${e.ci_lower.toFixed(3)}, ${e.ci_upper.toFixed(3)}]</span>
            </div>
            <div class="effect-bar-track">
                <div class="effect-bar-fill ${e.status}" style="width: ${pct}%"></div>
            </div>
        `;
        container.appendChild(group);
    });

    if (ranking.non_identifiable.length > 0) {
        const header = document.createElement("h4");
        header.style.cssText = "color: #ffb347; margin: 16px 0 8px; font-size: 13px;";
        header.textContent = "⚠ Non-identifiable (flagged for review)";
        container.appendChild(header);

        ranking.non_identifiable.forEach(ni => {
            const div = document.createElement("div");
            div.style.cssText = "padding: 8px 12px; background: rgba(255,179,71,0.05); border-radius: 8px; margin-bottom: 6px; font-size: 12px;";
            div.innerHTML = `<strong>${ni.feature}</strong>: <span style="color:#9090b0">${ni.explanation}</span>`;
            container.appendChild(div);
        });
    }
}

// =========================================================================
// Feature Table
// =========================================================================

function renderFeatureTable(ranking, identifiability) {
    const tbody = document.getElementById("feature-tbody");
    tbody.innerHTML = "";

    const allFeatures = [
        ...ranking.selected.map(e => ({ ...e, status: "Selected" })),
        ...ranking.rejected.map(e => ({ ...e, status: "Rejected" })),
    ];

    allFeatures.forEach(f => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td><strong>${f.feature}</strong></td>
            <td class="mono">${f.effect >= 0 ? "+" : ""}${f.effect.toFixed(4)}</td>
            <td class="mono">[${f.ci_lower.toFixed(3)}, ${f.ci_upper.toFixed(3)}]</td>
            <td><span class="badge badge-${f.strategy}">${f.strategy}</span></td>
            <td><span class="badge badge-${f.status.toLowerCase()}">${f.status}</span></td>
        `;
        tbody.appendChild(tr);
    });

    // Add non-identifiable
    if (ranking.non_identifiable) {
        ranking.non_identifiable.forEach(ni => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${ni.feature}</strong></td>
                <td class="mono">—</td>
                <td class="mono">—</td>
                <td><span class="badge badge-none">N/A</span></td>
                <td><span class="badge badge-none">Flagged</span></td>
            `;
            tbody.appendChild(tr);
        });
    }
}

// =========================================================================
// UI Helpers
// =========================================================================

function showLoading(text) {
    document.getElementById("spinner-text").textContent = text || "Processing...";
    document.getElementById("spinner-overlay").classList.add("active");
}

function hideLoading() {
    document.getElementById("spinner-overlay").classList.remove("active");
}

function updateSteps(activeStep) {
    document.querySelectorAll(".step").forEach((el, i) => {
        el.classList.remove("active", "completed");
        if (i + 1 < activeStep) el.classList.add("completed");
        if (i + 1 === activeStep) el.classList.add("active");
    });
    document.querySelectorAll(".step-connector").forEach((el, i) => {
        el.classList.toggle("completed", i + 1 < activeStep);
    });
}

function completeAllSteps() {
    document.querySelectorAll(".step").forEach(el => {
        el.classList.remove("active");
        el.classList.add("completed");
    });
    document.querySelectorAll(".step-connector").forEach(el => {
        el.classList.add("completed");
    });
}

// =========================================================================
// File Upload
// =========================================================================

function initUpload() {
    const area = document.getElementById("upload-area");
    const input = document.getElementById("file-input");

    area.addEventListener("click", () => input.click());
    area.addEventListener("dragover", e => {
        e.preventDefault();
        area.classList.add("dragover");
    });
    area.addEventListener("dragleave", () => area.classList.remove("dragover"));
    area.addEventListener("drop", e => {
        e.preventDefault();
        area.classList.remove("dragover");
        if (e.dataTransfer.files.length) {
            input.files = e.dataTransfer.files;
            area.querySelector("p").textContent = `Selected: ${e.dataTransfer.files[0].name}`;
        }
    });
    input.addEventListener("change", () => {
        if (input.files.length) {
            area.querySelector("p").textContent = `Selected: ${input.files[0].name}`;
        }
    });
}

// =========================================================================
// Init
// =========================================================================

document.addEventListener("DOMContentLoaded", () => {
    initUpload();
});
