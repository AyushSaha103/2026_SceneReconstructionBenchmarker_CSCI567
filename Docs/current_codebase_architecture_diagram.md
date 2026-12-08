# Current Codebase Architecture Diagram

The implemented code has two entry paths: the existing interactive YOLO pipeline and the offline frame overlap sampler. Both diagrams follow [architecture_diagram_conventions.md](./architecture_diagram_conventions.md):
- **Outer blocks**: Modules (including `run_yolo_depth_point_cloud_reconstruction.py` as the driver module).
- **Zero-gap vertical stacks**: Core functions stacked directly touching each other inside each module, with **important functions highlighted** and minor internal boilerplate (e.g., ground-grid setup, panel padding, window teardown) omitted.
- **Arrows**: One outgoing arrow from each function block to its caller block, labeled with the exact variable(s)/object(s) passed.

![Current Codebase Architecture Diagram](./current_codebase_architecture_diagram.png)

The offline sampler produces an adjusted MP4 plus selection metadata and optional resized calibration. It can feed the existing YOLO driver and the planned VGGT pipeline. See the [feature README](./frame_overlap/README.md) for API and demo instructions.

![Frame overlap sampling architecture](./frame_overlap/architecture_diagram.png)
