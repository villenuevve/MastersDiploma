from pathlib import Path
import shutil
import sys

ROOT = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path.cwd().resolve()
FILES = {
    "main": ROOT / "backend" / "main.py",
    "model_js": ROOT / "frontend" / "js" / "segmentationModel.js",
    "app_js": ROOT / "frontend" / "js" / "app.js",
    "view_js": ROOT / "frontend" / "js" / "segmentationView.js",
    "html": ROOT / "frontend" / "index.html",
}
for name, path in FILES.items():
    if not path.is_file():
        raise SystemExit(f"Required file missing ({name}): {path}")

sources = {name: path.read_text(encoding="utf-8") for name, path in FILES.items()}
updated = dict(sources)


def replace_once(name, old, new, label):
    text = updated[name]
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"Patch precondition failed for {label}: expected 1 match, found {count}. No files changed.")
    updated[name] = text.replace(old, new, 1)

# Backend: multipart mode parameter, validated against the supported modes.
replace_once(
    "main",
    "async def predict(\n    file: UploadFile = File(...),\n    current_user: User = Depends(get_current_user),\n    target_dataset_id: Optional[int] = None,\n):\n    request_start = perf_counter()\n    performance = {}\n",
    "async def predict(\n    file: UploadFile = File(...),\n    analysis_mode: str = Form(\"full\"),\n    current_user: User = Depends(get_current_user),\n    target_dataset_id: Optional[int] = None,\n):\n    request_start = perf_counter()\n    performance = {}\n    analysis_mode = (analysis_mode or \"full\").strip().lower()\n    if analysis_mode not in {\"full\", \"semantic\", \"depth\"}:\n        raise HTTPException(\n            status_code=422,\n            detail=\"analysis_mode must be full, semantic or depth.\"\n        )\n",
    "route analysis_mode parameter",
)

# A depth-only request returns before semantic inference and does not create segmentation artifacts.
replace_once(
    "main",
    "    upload_id = uuid.uuid4().hex\n\n    # Run semantic segmentation\n    start_time = perf_counter()\n",
    '''    upload_id = uuid.uuid4().hex

    # Depth-only path: do not load/run the segmentation model or create masks.
    if analysis_mode == "depth":
        depth_start = perf_counter()
        depth_map, depth_stats = predict_depth(image, return_stats=True)
        depth_elapsed_ms = (perf_counter() - depth_start) * 1000
        performance["depth_total_ms"] = round(depth_elapsed_ms, 2)
        performance["total_request_ms"] = round(
            (perf_counter() - request_start) * 1000, 2
        )

        original_name = Path(file.filename or "image").stem
        safe_stem = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in original_name
        ).strip("_") or "image"
        safe_stem = f"{safe_stem}_{upload_id[:8]}"
        depth_path = RESULTS_DIR / f"{safe_stem}_depth.png"
        depth_npy_path = RESULTS_DIR / f"{safe_stem}_depth.npy"
        metadata_path = RESULTS_DIR / f"{safe_stem}_results.json"
        original_extension = Path(file.filename or "").suffix.lower()
        if original_extension not in {".jpg", ".jpeg", ".png"}:
            original_extension = ".img"
        uploaded_path = UPLOADS_DIR / f"{upload_id}{original_extension}"
        created_paths = [depth_path, depth_npy_path, metadata_path, uploaded_path]
        db = None
        try:
            depth_visualization = normalize_depth_for_visualization(depth_map)
            np.save(depth_npy_path, depth_map)
            Image.fromarray(depth_visualization, mode="L").save(depth_path)
            uploaded_path.write_bytes(content)

            db = SessionLocal()
            if target_dataset_id is not None:
                dataset = db.query(Dataset).filter(
                    Dataset.id == target_dataset_id
                ).first()
                if dataset is None:
                    raise HTTPException(status_code=404, detail="Target dataset not found.")
                ensure_dataset_access(dataset, current_user)
            else:
                dataset = db.query(Dataset).filter(
                    Dataset.is_system.is_(True)
                ).first()
                if dataset is None:
                    dataset = Dataset(
                        name="Uploaded images",
                        description="Images uploaded through the web application.",
                        is_system=True,
                    )
                    db.add(dataset)
                    db.flush()

            db_image = DBImage(
                dataset_id=dataset.id,
                filename=file.filename or "image",
                uploaded_by=current_user.id,
                file_path=str(uploaded_path.relative_to(BASE_DIR)),
                width=original_size[0],
                height=original_size[1],
                file_size=len(content),
                has_mask=False,
                mask_path=None,
            )
            db.add(db_image)
            db.flush()
            prediction = Prediction(
                image_id=db_image.id,
                model_name=depth_stats["model"],
                result_path=str(depth_path.relative_to(BASE_DIR)),
                inference_time_ms=round(depth_stats["inference_time_ms"], 2),
                mean_confidence=None,
                low_confidence_percentage=None,
            )
            db.add(prediction)
            db.flush()
            db_image_id = db_image.id
            db_dataset_id = dataset.id
            prediction_id = prediction.id

            response_data = {
                "analysis_mode": "depth",
                "performance": performance,
                "filename": file.filename or "image",
                "image_id": db_image_id,
                "dataset_id": db_dataset_id,
                "prediction_id": prediction_id,
                "upload_id": upload_id,
                "size_bytes": len(content),
                "original_width": original_size[0],
                "original_height": original_size[1],
                "inference_width": depth_stats["width"],
                "inference_height": depth_stats["height"],
                "model": depth_stats["model"],
                "device": depth_stats["device"],
                "inference_time_ms": depth_stats["inference_time_ms"],
                "mask_shape": None,
                "unique_classes": [],
                "detected_classes": [],
                "class_count": 0,
                "mask_file": None,
                "overlay_file": None,
                "depth_model": depth_stats["model"],
                "depth_device": depth_stats["device"],
                "depth_type": depth_stats["depth_type"],
                "depth_inference_time_ms": depth_stats["inference_time_ms"],
                "depth_statistics": depth_stats,
                "depth_file": depth_path.name,
                "depth_url": f"/results/{depth_path.name}",
                "depth_raw_file": depth_npy_path.name,
                "message": "Depth estimation completed successfully",
            }
            metadata = dict(response_data)
            metadata["artifacts"] = {
                "original_image": uploaded_path.name,
                "depth": depth_path.name,
                "depth_raw": depth_npy_path.name,
            }
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            db.commit()
            return JSONResponse(response_data)
        except Exception:
            if db is not None:
                try:
                    db.rollback()
                except Exception:
                    pass
            for artifact_path in reversed(created_paths):
                try:
                    artifact_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            if db is not None:
                db.close()

    # Run semantic segmentation (full and semantic-only modes).
    start_time = perf_counter()
''',
    "depth-only early branch",
)

# Semantic-only skips Depth Anything. Full mode retains the existing behavior.
replace_once(
    "main",
    "    # Estimate relative depth independently of semantic segmentation.\n    depth_start = perf_counter()\n    depth_map, depth_stats = predict_depth(\n        image,\n        return_stats=True\n    )\n    performance[\"depth_total_ms\"] = round(\n        (perf_counter() - depth_start) * 1000, 2\n    )\n",
    '''    # Estimate relative depth only in full mode.
    depth_map = None
    depth_stats = None
    if analysis_mode == "full":
        depth_start = perf_counter()
        depth_map, depth_stats = predict_depth(
            image,
            return_stats=True
        )
        performance["depth_total_ms"] = round(
            (perf_counter() - depth_start) * 1000, 2
        )
    else:
        performance["depth_skipped"] = True
''',
    "semantic-only skip depth inference",
)
replace_once(
    "main",
    "    stage_start = perf_counter()\n    depth_visualization = normalize_depth_for_visualization(depth_map)\n    postprocessing_profile[\"depth_visualization_ms\"] = round(\n        (perf_counter() - stage_start) * 1000, 2\n    )\n",
    '''    if depth_map is not None:
        stage_start = perf_counter()
        depth_visualization = normalize_depth_for_visualization(depth_map)
        postprocessing_profile["depth_visualization_ms"] = round(
            (perf_counter() - stage_start) * 1000, 2
        )
''',
    "conditional depth visualization",
)
replace_once(
    "main",
    "            safe_corridor_path,\n            depth_path,\n            depth_npy_path,\n            uncertainty_path,\n",
    "            safe_corridor_path,\n            uncertainty_path,\n",
    "created_paths base list",
)
replace_once(
    "main",
    "        # Save relative depth data and its display-only visualization.\n        np.save(depth_npy_path, depth_map)\n        Image.fromarray(depth_visualization, mode=\"L\").save(depth_path)\n",
    '''        # Save depth artifacts only when the depth model was run.
        if depth_map is not None:
            created_paths.extend([depth_path, depth_npy_path])
            np.save(depth_npy_path, depth_map)
            Image.fromarray(depth_visualization, mode="L").save(depth_path)
''',
    "conditional depth artifact persistence",
)
replace_once(
    "main",
    '            "depth_model": depth_stats["model"],\n            "depth_device": depth_stats["device"],\n            "depth_type": depth_stats["depth_type"],\n            "depth_inference_time_ms": depth_stats["inference_time_ms"],\n            "depth_statistics": depth_stats,\n            "depth_file": depth_path.name,\n            "depth_url": f"/results/{depth_path.name}",\n            "depth_raw_file": depth_npy_path.name,\n',
    '''            "analysis_mode": analysis_mode,
            "depth_model": depth_stats["model"] if depth_stats else None,
            "depth_device": depth_stats["device"] if depth_stats else None,
            "depth_type": depth_stats["depth_type"] if depth_stats else None,
            "depth_inference_time_ms": depth_stats["inference_time_ms"] if depth_stats else None,
            "depth_statistics": depth_stats,
            "depth_file": depth_path.name if depth_stats else None,
            "depth_url": f"/results/{depth_path.name}" if depth_stats else None,
            "depth_raw_file": depth_npy_path.name if depth_stats else None,
''',
    "conditional depth response fields",
)
replace_once(
    "main",
    '            "depth": depth_path.name,\n            "depth_raw": depth_npy_path.name,\n',
    '            "depth": depth_path.name if depth_stats else None,\n            "depth_raw": depth_npy_path.name if depth_stats else None,\n',
    "conditional depth metadata artifacts",
)

# Frontend sends the selected mode as multipart form data.
replace_once(
    "model_js",
    "    async function predict(file, apiUrl) {\n        const formData = new FormData();\n        formData.append(\"file\", file);\n",
    "    async function predict(file, apiUrl, analysisMode = \"full\") {\n        const formData = new FormData();\n        formData.append(\"file\", file);\n        formData.append(\"analysis_mode\", analysisMode);\n",
    "frontend model mode form field",
)
replace_once(
    "html",
    '        <div class="action-row">\n\n            <button\n                class="predict-button"\n',
    '''        <div class="analysis-mode-control">
            <label for="analysisModeSelect">Analysis mode</label>
            <select id="analysisModeSelect">
                <option value="full" selected>Full (segmentation + depth)</option>
                <option value="semantic">Semantic segmentation only</option>
                <option value="depth">Depth estimation only</option>
            </select>
        </div>

        <div class="action-row">

            <button
                class="predict-button"
''',
    "analysis mode selector markup",
)
replace_once(
    "app_js",
    '    const predictButton =\n        document.getElementById("predictButton");\n',
    '    const predictButton =\n        document.getElementById("predictButton");\n\n    const analysisModeSelect =\n        document.getElementById("analysisModeSelect");\n',
    "analysis mode selector reference",
)
replace_once(
    "app_js",
    '                const data = await window.SegmentationModel.predict(\n                    file,\n                    API_URL\n                );',
    '                const data = await window.SegmentationModel.predict(\n                    file,\n                    API_URL,\n                    analysisModeSelect ? analysisModeSelect.value : "full"\n                );',
    "batch request mode",
)
replace_once(
    "app_js",
    '                const data = await window.SegmentationModel.predict(\n                    filesToProcess[0],\n                    API_URL\n                );',
    '                const data = await window.SegmentationModel.predict(\n                    filesToProcess[0],\n                    API_URL,\n                    analysisModeSelect ? analysisModeSelect.value : "full"\n                );',
    "single request mode",
)

# Depth-only results must not dereference absent overlay/mask fields.
replace_once(
    "app_js",
    '    async function displayPredictionResult(data, sourceFile, savedResult = false) {\n        const requestId = ++displayRequestId;\n        const imageForDisplay = sourceFile || selectedImage;\n        const overlayFilename = data.overlay_file.split("/").pop();\n',
    '''    async function displayPredictionResult(data, sourceFile, savedResult = false) {
        const requestId = ++displayRequestId;
        const imageForDisplay = sourceFile || selectedImage;

        if (data.analysis_mode === "depth") {
            const depthResultUrl = data.depth_url
                ? `${API_URL}${data.depth_url}`
                : (data.depth_file ? `${API_URL}/results/${data.depth_file}` : "");
            if (!depthResultUrl) throw new Error("Depth result URL was not returned by the API.");

            overlayUrl = "";
            maskUrl = "";
            traversabilityUrl = "";
            confidenceUrl = "";
            uncertaintyUrl = "";
            riskMapUrl = "";
            safeCorridorUrl = "";
            depthUrl = depthResultUrl;

            window.SegmentationView.prepareForNewImage(
                originalImage, resultImage, resultSection,
                classesContainer, classCount, imageForDisplay
            );
            window.SegmentationView.showImage(resultImage, depthResultUrl);
            resultTitle.textContent = "Relative Depth Map";
            window.SegmentationView.renderImageInformation(data);
            window.SegmentationView.setText("tensor", "—");
            window.SegmentationView.renderDetectedClasses([], classesContainer, classCount, CITYSCAPES_COLORS);

            depthButton.disabled = false;
            depthButton.classList.add("active");
            overlayButton.classList.remove("active");
            maskButton.classList.remove("active");
            traversabilityButton.classList.remove("active");
            confidenceButton.classList.remove("active");
            riskButton.classList.remove("active");
            safeCorridorButton.classList.remove("active");
            uncertaintyButton.classList.remove("active");
            overlayButton.disabled = true;
            maskButton.disabled = true;
            traversabilityButton.disabled = true;
            confidenceButton.disabled = true;
            riskButton.disabled = true;
            safeCorridorButton.disabled = true;
            uncertaintyButton.disabled = true;

            downloadDepth.style.display = "inline-flex";
            downloadDepth.href = `${depthResultUrl}${depthResultUrl.includes("?") ? "&" : "?"}download=true`;
            downloadDepth.download = data.depth_file || depthResultUrl.split("/").pop();
            downloadOverlay.style.display = "none";
            downloadMask.style.display = "none";
            downloadArchive.style.display = "none";
            confidenceMetrics.style.display = "none";
            traversabilityLegend.style.display = "none";
            riskLegend.style.display = "none";
            riskMetrics.style.display = "none";
            safeCorridorLegend.style.display = "none";
            safeCorridorMetrics.style.display = "none";

            window.SegmentationView.showResultSection(resultSection);
            resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
            return;
        }

        // Restore segmentation controls after switching back from depth-only.
        overlayButton.disabled = false;
        maskButton.disabled = false;
        downloadOverlay.style.display = "inline-flex";
        downloadMask.style.display = "inline-flex";
        traversabilityButton.disabled = false;
        confidenceButton.disabled = false;
        riskButton.disabled = false;
        safeCorridorButton.disabled = false;
        const overlayFilename = data.overlay_file.split("/").pop();
''',
    "depth-only result rendering branch",
)

# Display metadata helper tolerates modes that have no mask.
replace_once(
    "view_js",
    '        setText(\n            "maskResolution",\n            `${data.mask_shape[1]} × ${data.mask_shape[0]}`\n        );\n',
    '''        if (Array.isArray(data.mask_shape) && data.mask_shape.length >= 2) {
            setText(
                "maskResolution",
                `${data.mask_shape[1]} × ${data.mask_shape[0]}`
            );
        } else {
            setText("maskResolution", "Not generated");
        }
''',
    "maskless result information",
)

# Make mode control fit existing form styling without changing other components.
css_path = ROOT / "frontend" / "css" / "style.css"
test_source = Path(__file__).with_name("test_analysis_modes.sh")
test_destination = ROOT / "scripts" / "test_analysis_modes.sh"
if not test_source.is_file():
    raise SystemExit(f"Required companion test file missing: {test_source}")
if test_destination.exists():
    raise SystemExit(f"Refusing to overwrite existing test file: {test_destination}")
css_text = css_path.read_text(encoding="utf-8")
css_marker = "/* ANALYSIS_MODE_CONTROL_PATCH */"
css_addition = '''\n/* ANALYSIS_MODE_CONTROL_PATCH */\n.analysis-mode-control {\n    display: flex;\n    flex-direction: column;\n    gap: 8px;\n    margin: 14px 0;\n    max-width: 420px;\n}\n.analysis-mode-control label {\n    font-size: 14px;\n    font-weight: 600;\n}\n.analysis-mode-control select {\n    width: 100%;\n    padding: 10px 12px;\n    border: 1px solid #d0d5dd;\n    border-radius: 8px;\n    background: #fff;\n    color: #344054;\n    font: inherit;\n}\n'''
if css_marker in css_text:
    raise SystemExit("Patch precondition failed: CSS mode styles already present. No files changed.")
updated_css = css_text + css_addition

# All checks are completed before any file is written. Back up every changed file.
changed = {name: text for name, text in updated.items() if text != sources[name]}
changed_paths = [FILES[name] for name in changed] + [css_path]
for path in changed_paths:
    backup = path.with_suffix(path.suffix + ".before_analysis_modes.bak")
    if backup.exists():
        raise SystemExit(f"Backup already exists; refusing to overwrite: {backup}")

for name in changed:
    path = FILES[name]
    shutil.copy2(path, path.with_suffix(path.suffix + ".before_analysis_modes.bak"))
shutil.copy2(css_path, css_path.with_suffix(css_path.suffix + ".before_analysis_modes.bak"))

for name, text in changed.items():
    FILES[name].write_text(text, encoding="utf-8")
css_path.write_text(updated_css, encoding="utf-8")
test_destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(test_source, test_destination)
test_destination.chmod(0o755)
print("PATCH_APPLIED")
print("Changed files:")
for path in changed_paths:
    print(f" - {path.relative_to(ROOT)}")
print("Backups: *.before_analysis_modes.bak")
