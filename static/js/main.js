document.addEventListener("DOMContentLoaded", () => {
    // Dynamic Line -> Station filter sync where STATIONS_BY_LINE is provided
    const stationsByLine = window.STATIONS_BY_LINE || null;
    document.querySelectorAll("[data-line-select]").forEach((lineSelect) => {
        const targetSelector = lineSelect.getAttribute("data-line-select");
        const stationSelect = document.querySelector(targetSelector);
        if (!stationSelect || !stationsByLine) return;

        const allOptions = Array.from(stationSelect.options).map((opt) => ({
            value: opt.value,
            text: opt.text,
        }));

        lineSelect.addEventListener("change", () => {
            const selectedLine = lineSelect.value;
            const currentStation = stationSelect.value;
            const allowed = selectedLine && stationsByLine[selectedLine] ? stationsByLine[selectedLine] : null;

            stationSelect.innerHTML = "";
            allOptions.forEach((opt) => {
                if (!opt.value || !allowed || allowed.includes(opt.value)) {
                    const el = document.createElement("option");
                    el.value = opt.value;
                    el.textContent = opt.text;
                    if (opt.value === currentStation) el.selected = true;
                    stationSelect.appendChild(el);
                }
            });
        });
    });

    // Item detail gallery thumbnail switcher
    const mainImg = document.getElementById("galleryMainImage");
    if (mainImg) {
        document.querySelectorAll(".gallery-thumb-btn").forEach((img) => {
            img.addEventListener("click", () => {
                mainImg.src = img.src;
                document.querySelectorAll(".gallery-thumb-btn").forEach((t) => t.classList.remove("active"));
                img.classList.add("active");
            });
        });
    }

    // Home AI Search Logic
    const searchRoot = document.getElementById("aiSearchRoot");
    if (!searchRoot) return;

    const tabButtons = searchRoot.querySelectorAll(".tab-btn");
    const tabPanels = searchRoot.querySelectorAll(".tab-panel");
    let activeMode = "text";

    const switchTab = (mode) => {
        activeMode = mode;
        tabButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));
        tabPanels.forEach((panel) => panel.classList.toggle("active", panel.dataset.mode === mode));
    };

    tabButtons.forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.mode));
    });

    const textInput = document.getElementById("textQueryInput");
    const textSearchBtn = document.getElementById("textSearchBtn");
    const imageInput = document.getElementById("imageQueryInput");
    const imageSearchBtn = document.getElementById("imageSearchBtn");
    const dropzone = document.getElementById("imageDropzone");
    const previewBox = document.getElementById("imagePreviewBox");
    const previewImg = document.getElementById("imagePreviewThumb");
    const previewName = document.getElementById("imagePreviewName");
    const resultsContainer = document.getElementById("searchResultsSection");
    const resultsGrid = document.getElementById("searchResultsGrid");
    const resultsHeading = document.getElementById("searchResultsHeading");
    const searchStatus = document.getElementById("searchStatusBanner");
    const saveSearchBtn = document.getElementById("saveSearchBtn");

    let lastSearchState = null;

    // Example query chips
    document.querySelectorAll(".example-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            switchTab("text");
            textInput.value = chip.dataset.query || chip.textContent.trim();
            runTextSearch();
        });
    });

    // Dropzone & file preview
    const showPreview = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewName.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
            previewBox.style.display = "flex";
        };
        reader.readAsDataURL(file);
    };

    if (dropzone && imageInput) {
        dropzone.addEventListener("click", () => imageInput.click());
        imageInput.addEventListener("change", () => {
            if (imageInput.files && imageInput.files[0]) showPreview(imageInput.files[0]);
        });
        dropzone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        });
        dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
        dropzone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                imageInput.files = e.dataTransfer.files;
                showPreview(e.dataTransfer.files[0]);
            }
        });
    }

    const getFilters = () => ({
        metro_line: document.getElementById("filterLine")?.value || "",
        station: document.getElementById("filterStation")?.value || "",
        category: document.getElementById("filterCategory")?.value || "",
        date_from: document.getElementById("filterDateFrom")?.value || "",
        date_to: document.getElementById("filterDateTo")?.value || "",
    });

    const escapeHtml = (str) =>
        String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");

    const setLoading = (msg) => {
        resultsContainer.style.display = "block";
        searchStatus.className = "alert alert-info";
        searchStatus.innerHTML = `<span class="spinner"></span> ${escapeHtml(msg)}`;
        resultsGrid.innerHTML = "";
    };

    const renderResults = (data) => {
        resultsContainer.style.display = "block";
        const matches = data.matches || [];
        resultsHeading.textContent =
            data.mode === "image"
                ? `Top ${matches.length} Visual Matches (Image-to-Image CLIP + FAISS)`
                : `Top ${matches.length} Semantic Matches for "${data.query}"`;

        if (matches.length === 0) {
            searchStatus.className = "alert alert-warning";
            searchStatus.textContent =
                "No matching waiting items were found for this query and filter selection. Try broadening filters or saving your search to get notified when a match is logged.";
            resultsGrid.innerHTML = "";
        } else {
            searchStatus.className = "disclaimer-box";
            searchStatus.innerHTML = `<strong>AI Similarity Notice:</strong> ${escapeHtml(
                data.disclaimer || "Similarity scores indicate visual/semantic resemblance, not proof of ownership."
            )}`;

            resultsGrid.innerHTML = matches
                .map((item) => {
                    const imgSrc = item.matched_image || item.primary_image || "";
                    const imgUrl = imgSrc ? `/static/${imgSrc}` : "";
                    return `
                    <article class="item-card">
                        <div class="item-thumb-wrap">
                            ${imgUrl ? `<img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.item_name)}">` : ""}
                            <span class="score-pill">${escapeHtml(item.similarity_percent)}% Match</span>
                        </div>
                        <div class="item-body">
                            <div class="item-meta-row">
                                <span class="badge badge-cyan">${escapeHtml(item.category)}</span>
                                <span class="badge badge-navy">${escapeHtml(item.metro_line)}</span>
                            </div>
                            <h3 class="item-title">${escapeHtml(item.item_name)}</h3>
                            <p class="item-desc">${escapeHtml(item.description)}</p>
                            <div class="item-footer">
                                <span>${escapeHtml(item.station)} &bull; ${escapeHtml(item.date_found)}</span>
                                <a class="btn btn-primary btn-sm" href="/items/${item.id}?similarity=${encodeURIComponent(
                                    item.similarity_percent
                                )}">View &amp; Claim</a>
                            </div>
                        </div>
                    </article>`;
                })
                .join("");
        }

        if (saveSearchBtn) {
            saveSearchBtn.style.display = "inline-flex";
        }
        resultsContainer.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    const runTextSearch = async () => {
        const query = textInput.value.trim();
        if (!query) {
            alert("Please enter a natural-language description of your lost item.");
            return;
        }
        const filters = getFilters();
        setLoading("Generating CLIP text embedding and querying FAISS IndexFlatIP...");
        try {
            const resp = await fetch("/api/search/text", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query, ...filters }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error || "Search failed.");
            lastSearchState = { search_type: "text", search_query: query, filters };
            renderResults(data);
        } catch (err) {
            searchStatus.className = "alert alert-danger";
            searchStatus.textContent = err.message;
        }
    };

    const runImageSearch = async (savedImagePath = null) => {
        const filters = getFilters();
        const formData = new FormData();
        if (savedImagePath) {
            formData.append("saved_image_path", savedImagePath);
        } else {
            if (!imageInput.files || !imageInput.files[0]) {
                alert("Please choose or drop a photograph of your lost item.");
                return;
            }
            formData.append("image", imageInput.files[0]);
        }
        Object.entries(filters).forEach(([k, v]) => {
            if (v) formData.append(k, v);
        });

        setLoading("Generating CLIP image embedding and searching FAISS index...");
        try {
            const resp = await fetch("/api/search/image", {
                method: "POST",
                body: formData,
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error || "Image search failed.");
            lastSearchState = {
                search_type: "image",
                search_query: data.query_image,
                filters,
            };
            renderResults(data);
        } catch (err) {
            searchStatus.className = "alert alert-danger";
            searchStatus.textContent = err.message;
        }
    };

    textSearchBtn?.addEventListener("click", runTextSearch);
    textInput?.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            runTextSearch();
        }
    });
    imageSearchBtn?.addEventListener("click", () => runImageSearch());

    // Save Search button
    saveSearchBtn?.addEventListener("click", async () => {
        if (!lastSearchState) return;
        try {
            const resp = await fetch("/api/saved-searches", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(lastSearchState),
            });
            if (resp.status === 401) {
                window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname);
                return;
            }
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.error || "Could not save search.");
            saveSearchBtn.textContent = "Saved for Alerts ✓";
            saveSearchBtn.disabled = true;
        } catch (err) {
            alert(err.message);
        }
    });

    // Auto-run preloaded saved search (?saved_id=...)
    if (window.PRELOADED_SAVED_SEARCH) {
        const saved = window.PRELOADED_SAVED_SEARCH;
        const f = saved.filters || {};
        if (f.metro_line) document.getElementById("filterLine").value = f.metro_line;
        if (f.station) document.getElementById("filterStation").value = f.station;
        if (f.category) document.getElementById("filterCategory").value = f.category;
        if (f.date_from) document.getElementById("filterDateFrom").value = f.date_from;
        if (f.date_to) document.getElementById("filterDateTo").value = f.date_to;

        if (saved.search_type === "image") {
            switchTab("image");
            runImageSearch(saved.search_query);
        } else {
            switchTab("text");
            textInput.value = saved.search_query;
            runTextSearch();
        }
    }
});
