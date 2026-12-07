# Clean Code Structure & Naming Conventions

This guide defines the standard directory layout, naming rules, and simplicity principles for organizing a Python codebase.

---

## 1. Directory Layout

Organize every project into clear, single-purpose top-level folders so entry points, reusable logic, weights, inputs, and documentation stay cleanly separated:

```text
project_root/
├── <concrete_driver_script>.py      # Runnable entry-point script(s)
├── README.md                        # Quick-start overview and usage
├── Helpers/                         # Reusable helper modules
│   ├── __init__.py
│   └── <concrete_module_noun>.py
├── Models/                          # Model checkpoints and weights (.pt, .onnx, etc.)
├── Inputs/                          # Input data, media, and calibration/config assets
│   └── <SourceOrModality>/
└── Docs/                            # General architecture and coding standards
```

- **Root directory**: Keep only top-level README/project files and runnable driver script(s). Never leave checkpoints, datasets, or reusable helper modules loose in the root.
- **`Helpers/`**: All reusable helper scripts live here as a package.
- **`Models/`**: Store all pretrained weights and checkpoints here, never in the root.
- **`Inputs/`**: Group raw test videos, images, sensor configs, and calibration files by source or modality (e.g., `Inputs/Webcam/`, `Inputs/BenchmarkScenes/`).
- **`Docs/`**: Store general design docs, conventions, and developer guides.

---

## 2. File, Module, and Script Naming

### Helper Scripts (`Helpers/`)
- Each helper script contains one (or more) cohesive classes ("modules") inside it.
- **File name and module name must be the exact same name**:
  - **File name**: `snake_case` (e.g., `rgb_image_resolution_adjuster.py`)
  - **Module (class) name**: `PascalCase` (e.g., `RgbImageResolutionAdjuster`)
- **Concrete, specific nouns**: Every module must be named as a **specific noun describing exactly what it does concretely**.
  - **Good**: `RgbImageResolutionAdjuster`, `ConcatenatedVideoFrameViewer`, `PointCloudAndCameraTrajectoryViewer`
  - **Avoid**: `Utils`, `Helpers`, `Manager`, `Processor`, `Viewer`, `Plotter4D`

### Driver Scripts (Project Root)
- Name driver scripts in **`snake_case`** using a specific, concrete description of what the script runs.
  - **Good**: `run_yolo_depth_point_cloud_reconstruction.py`, `evaluate_pose_alignment_accuracy.py`
  - **Avoid**: `main.py`, `run.py`, `app.py`, `test_3d.py`

---

## 3. Function, Variable, and Constant Naming

### Functions & Methods
- Use **`camelCase`** for all function and method names.
- Names must be **specific and concrete** (typically `<verb><ConcreteTarget>[<Context>]`), clearly stating what the function takes, computes, or returns:
  - **Good**: `readRgbImageFromFile(filePath: str)`, `colorizeDepthMapToBgrHeatmap(depthMap)`, `updatePointCloudAndCameraPose(pointCloud, cameraExtrinsicMatrix)`
  - **Avoid**: `process()`, `run()`, `convert()`, `get_data()`, `update()`

### Variables & Parameters
- Use descriptive **`camelCase`** nouns for all parameters, local variables, and attributes.
- Avoid cryptic abbreviations or arbitrary placeholder names:
  - **Good**: `reconstructedFrameQueue`, `pixelSampleStride`, `cameraExtrinsicMatrix`, `validDepthMask`, `latestWebcamBgrFrame`
  - **Avoid**: `outQueue`, `q`, `pts`, `vc`, `opt`, `med`, `data`, `item`, `res`, `tmp`

### Top-Level Configuration Constants
- Use **`UPPER_SNAKE_CASE`** for module-level configuration constants (e.g., `DEPTH_MODEL_PATH`, `POINT_STRIDE`, `INPUT_MODE`).

---

## 4. Minimalism & Simplicity Principles

1. **Keep only active code**: Remove unused functions, dead helper files, unused config flags, and leftover experiment utilities. If nothing calls it, delete it.
2. **Prefer explicit objects over hidden caches**: Load heavy resources (models, calibration/intrinsics dictionaries, configs) **once at startup as plain objects** and pass them explicitly to functions that need them—avoid `@functools.lru_cache`, global mutable singletons, or lazy-init locks unless genuinely required.
3. **Minimize lines and indirection**: Do not wrap 1–2 clear lines in an extra helper class or function just for structure. Inline trivial one-off operations and unify duplicated control paths.
4. **Use concurrency only where needed**: Keep execution single-threaded by default. Introduce background worker threads and bounded queues (e.g., `maxsize=1`) only when blocking inference or I/O would stall interactive UI rendering or cause capture lag, and keep thread handoffs explicit and minimal.
5. **Single source of truth for configuration**: Keep tunable parameters grouped cleanly at the top of the driver script (or in one explicit config structure) without redundant schema-fallback layers for formats you don't use.
