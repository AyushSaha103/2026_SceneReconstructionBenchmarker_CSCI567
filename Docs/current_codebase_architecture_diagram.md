# Current Codebase Architecture Diagram

Rendered architecture diagram of the current scene reconstruction pipeline, following [architecture_diagram_conventions.md](./architecture_diagram_conventions.md):
- **Outer blocks**: Modules (including `run_yolo_depth_point_cloud_reconstruction.py` as the driver module).
- **Zero-gap vertical stacks**: Core functions stacked directly touching each other inside each module, with **important functions highlighted** and minor internal boilerplate (e.g., ground-grid setup, panel padding, window teardown) omitted.
- **Arrows**: One outgoing arrow from each function block to its caller block, labeled with the exact variable(s)/object(s) passed.

![Current Codebase Architecture Diagram](./current_codebase_architecture_diagram.png)
