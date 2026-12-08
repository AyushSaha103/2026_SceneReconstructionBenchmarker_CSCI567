# Target System Architecture Diagram (Existing + VGGT Benchmark Pipeline)

The VGGT components below are planned, not implemented in this checkout. The implemented [frame overlap sampler](./frame_overlap/README.md) is an upstream preprocessing step; its selected frames must be preserved by downstream frame sampling.

Full target architecture diagram covering both the existing live/MP4 YOLO depth reconstruction pipeline and all new VGGT sampling, batch reconstruction, SVD alignment, Chamfer evaluation, and multi-extrinsic visualization components requested in [vggt_task_prompt.md](../TeamTaskHandoffs/vggt_task_prompt.md), following [architecture_diagram_conventions.md](./architecture_diagram_conventions.md).

![Target System Architecture Diagram](./target_vggt_benchmark_architecture_diagram.png)
