(function () {
    "use strict";

    const API_URL = "http://127.0.0.1:8000";

    const el = id => document.getElementById(id);
    const fileInput = el("videoFileInput");
    const intervalInput = el("videoFrameInterval");
    const selectedFile = el("videoSelectedFile");
    const runButton = el("videoPredictButton");
    const downloadButton = el("videoDownloadButton");
    const loading = el("videoLoading");
    const errorBox = el("videoError");
    const status = el("videoStatus");
    const resultSection = el("videoResultSection");
    const player = el("videoResultPlayer");
    const statistics = el("videoStatistics");

    const progressPanel = el("videoProgressPanel");
    const progressBar = el("videoProgressBar");
    const progressPercent = el("videoProgressPercent");
    const progressLabel = el("videoProgressLabel");
    const progressFrames = el("videoProgressFrames");
    const progressSpeed = el("videoProgressSpeed");
    const progressElapsed = el("videoProgressElapsed");
    const progressEta = el("videoProgressEta");
    const cancelButton = el("videoCancelButton");

    if (
        !fileInput || !intervalInput || !runButton || !downloadButton ||
        !loading || !errorBox || !status || !resultSection || !player ||
        !progressPanel || !progressBar || !progressPercent ||
        !progressLabel || !progressFrames || !progressSpeed ||
        !progressElapsed || !progressEta || !cancelButton
    ) {
        console.error("Video segmentation interface is incomplete.");
        return;
    }

    let selectedVideo = null;
    let currentVideoId = null;
    let currentObjectUrl = null;
    let polling = false;
    let cancelRequested = false;

    function showError(message) {
        errorBox.textContent = message;
        errorBox.style.display = "block";
    }

    function clearPreviousResult() {
        player.pause();
        player.removeAttribute("src");
        player.load();

        if (currentObjectUrl) {
            URL.revokeObjectURL(currentObjectUrl);
            currentObjectUrl = null;
        }

        currentVideoId = null;
        resultSection.hidden = true;
        statistics.textContent = "";
    }

    function formatTime(seconds) {
        if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) {
            return "Calculating…";
        }
        const value = Math.max(0, Math.round(Number(seconds)));
        const minutes = Math.floor(value / 60);
        const remaining = value % 60;
        return minutes > 0 ? `${minutes} min ${remaining} s` : `${remaining} s`;
    }

    function updateProgress(data) {
        const percent = Math.max(0, Math.min(100, Number(data.progress_percent || 0)));
        progressPanel.hidden = false;
        progressBar.style.width = `${percent}%`;
        progressPercent.textContent = `${percent.toFixed(1)}%`;
        progressLabel.textContent = data.status === "completed"
            ? "Segmentation completed"
            : data.status === "cancelling"
                ? "Cancelling…"
                : data.status === "failed"
                    ? "Processing failed"
                    : data.status === "cancelled"
                        ? "Processing cancelled"
                        : "Segmenting video";

        const processed = Number(data.processed_frames || 0);
        const total = Number(data.total_frames_to_process || 0);
        progressFrames.textContent = total
            ? `${processed} / ${total}`
            : `${processed} / calculating`;

        const speed = Number(data.speed_fps || 0);
        progressSpeed.textContent = speed > 0
            ? `${speed.toFixed(2)} sampled frames/s`
            : "Calculating…";

        progressElapsed.textContent = formatTime(data.elapsed_seconds);
        progressEta.textContent = data.status === "completed"
            ? "0 s"
            : formatTime(data.eta_seconds);

        if (data.message) status.textContent = data.message;
    }

    async function apiJson(url, options) {
        const response = await window.Auth.apiFetch(url, options || {});
        const text = await response.text();
        let data = {};
        try {
            data = text ? JSON.parse(text) : {};
        } catch (_) {
            throw new Error(`Invalid API response: ${text.slice(0, 250)}`);
        }
        if (!response.ok) {
            const detail = typeof data.detail === "string"
                ? data.detail
                : `HTTP ${response.status}`;
            throw new Error(detail);
        }
        return data;
    }

    async function loadCompletedVideo(data) {
        currentVideoId = data.video_id;

        const response = await window.Auth.apiFetch(
            `${API_URL}/video/results/${encodeURIComponent(currentVideoId)}`
        );
        if (!response.ok) {
            throw new Error(`Could not load result video: HTTP ${response.status}`);
        }

        const blob = await response.blob();
        currentObjectUrl = URL.createObjectURL(blob);
        player.src = currentObjectUrl;
        player.load();

        const metadata = data.metadata || {};
        statistics.textContent = [
            `Model: ${metadata.model || "SegFormer-B3"}`,
            `Resolution: ${metadata.width || "—"} × ${metadata.height || "—"}`,
            `Duration: ${metadata.duration_seconds ?? "—"} s`,
            `Source frames: ${metadata.source_frames ?? "—"}`,
            `Processed frames: ${metadata.processed_frames ?? "—"}`,
            `Frame interval: ${metadata.frame_interval ?? "—"}`,
            `Average inference: ${metadata.average_inference_ms ?? "—"} ms/frame`,
            `Total processing time: ${metadata.processing_time_seconds ?? "—"} s`
        ].join(" | ");

        resultSection.hidden = false;
        downloadButton.disabled = false;
        status.textContent = "Video segmentation completed.";
    }

    async function pollJob(videoId) {
        polling = true;
        while (polling) {
            const data = await apiJson(
                `${API_URL}/video/status/${encodeURIComponent(videoId)}`
            );
            updateProgress(data);

            if (data.status === "completed") {
                await loadCompletedVideo(data);
                break;
            }

            if (data.status === "failed") {
                throw new Error(data.error || data.message || "Video processing failed.");
            }

            if (data.status === "cancelled") {
                status.textContent = "Video processing cancelled.";
                break;
            }

            await new Promise(resolve => setTimeout(resolve, 1000));
        }
    }

    fileInput.addEventListener("change", function () {
        const file = fileInput.files && fileInput.files[0];
        selectedVideo = null;
        clearPreviousResult();
        progressPanel.hidden = true;
        errorBox.style.display = "none";
        status.textContent = "";

        if (!file) {
            selectedFile.textContent = "";
            runButton.disabled = true;
            return;
        }

        const extension = file.name.split(".").pop().toLowerCase();
        if (!["mp4", "mov", "avi", "mkv"].includes(extension)) {
            showError("Unsupported format. Select MP4, MOV, AVI or MKV.");
            selectedFile.textContent = "";
            runButton.disabled = true;
            return;
        }

        if (file.size > 200 * 1024 * 1024) {
            showError("Video exceeds the 200 MB upload limit.");
            selectedFile.textContent = "";
            runButton.disabled = true;
            return;
        }

        selectedVideo = file;
        selectedFile.textContent =
            `${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
        runButton.disabled = false;
    });

    runButton.addEventListener("click", async function () {
        if (!selectedVideo || polling) return;

        runButton.disabled = true;
        downloadButton.disabled = true;
        cancelButton.disabled = false;
        loading.style.display = "none";
        errorBox.style.display = "none";
        progressPanel.hidden = false;
        clearPreviousResult();

        progressBar.style.width = "0%";
        progressPercent.textContent = "0%";
        progressLabel.textContent = "Uploading video";
        progressFrames.textContent = "0 / —";
        progressSpeed.textContent = "Calculating…";
        progressElapsed.textContent = "0 s";
        progressEta.textContent = "Waiting for processing";
        status.textContent = "Uploading video…";

        try {
            const formData = new FormData();
            formData.append("file", selectedVideo);
            formData.append("frame_interval", intervalInput.value);

            const upload = await apiJson(`${API_URL}/video/predict`, {
                method: "POST",
                body: formData
            });

            currentVideoId = upload.video_id;
            status.textContent = "Video uploaded. Segmentation started.";
            await pollJob(currentVideoId);

        } catch (error) {
            console.error("Video segmentation failed:", error);
            showError(error.message || String(error));
            status.textContent = "Video processing failed.";
        } finally {
            polling = false;
            runButton.disabled = !selectedVideo;
            cancelButton.disabled = true;
            downloadButton.disabled = !currentVideoId || resultSection.hidden;
        }
    });

    cancelButton.addEventListener("click", async function () {
        if (!currentVideoId || cancelRequested) return;
        cancelRequested = true;
        cancelButton.disabled = true;
        status.textContent = "Cancellation requested…";

        try {
            await apiJson(
                `${API_URL}/video/cancel/${encodeURIComponent(currentVideoId)}`,
                { method: "POST" }
            );
        } catch (error) {
            showError(`Could not cancel processing: ${error.message}`);
        } finally {
            cancelRequested = false;
        }
    });

    downloadButton.addEventListener("click", async function () {
        if (!currentVideoId) return;
        downloadButton.disabled = true;
        try {
            await window.Auth.downloadProtectedFile(
                `${API_URL}/video/results/${encodeURIComponent(currentVideoId)}?download=true`,
                `segmented_${currentVideoId}.mp4`
            );
        } catch (error) {
            showError(`Could not download video: ${error.message || String(error)}`);
        } finally {
            downloadButton.disabled = false;
        }
    });

    window.addEventListener("auth:state-changed", function () {
        selectedVideo = null;
        currentVideoId = null;
        polling = false;
        fileInput.value = "";
        selectedFile.textContent = "";
        runButton.disabled = true;
        downloadButton.disabled = true;
        cancelButton.disabled = true;
        progressPanel.hidden = true;
        clearPreviousResult();
        status.textContent = "";
        errorBox.style.display = "none";
    });

    window.addEventListener("beforeunload", function () {
        polling = false;
        if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
    });

    loading.style.display = "none";
    errorBox.style.display = "none";
    cancelButton.disabled = true;
    downloadButton.disabled = true;
})();
