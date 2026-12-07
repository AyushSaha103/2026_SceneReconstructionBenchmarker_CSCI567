# Architecture Diagram Conventions

Every architecture diagram in this repository follows a uniform block-and-arrow convention so anyone can trace **module ownership**, **call hierarchy**, and **exact data flow** at a glance. Save final diagrams as clean images (`.png`).

---

## Rules

1. **Modules are outer container blocks**
   - Draw each helper module (`PascalCase`) as its own outer block with its file path shown in the header.
   - Treat the **main driver script** (`snake_case.py`) as a module block as well.

2. **Functions are nested blocks stacked directly vertically with zero gap**
   - Inside each module block, stack its functions/methods **directly vertically touching each other (no vertical gap)** so the module reads as one cohesive stack.
   - Use exact `camelCase` function names from the code (e.g., `inferYoloDepthMapFromRgbFrame()`).

3. **Highlight important functions and omit trivial boilerplate**
   - Visually **highlight core/important function blocks** (distinct accent fill/border + legend) so the main pipeline stands out immediately.
   - **Omit unimportant internal helpers** (such as `__init__`, `closeViewerWindow`, ground-grid setup, or internal pixel-padding helpers) so the diagram stays uncluttered.

4. **One outgoing arrow from each function block to its caller block**
   - Draw arrows **from the called function block (callee) to the caller block** (showing what the function produces and hands back to whoever called it).
   - Each function block has **one outgoing arrow** to its primary caller block (except the top-level entry-point function, which has no caller).
   - **Layout**: Place helper/callee modules on the left and the driver/caller module on the right (left-to-right data flow). Route intra-module arrows cleanly around the **outer edge** of their module so they never cross through stacked blocks, and color-code arrows by source module.

5. **Label every arrow with the variable(s) / object(s) passed (use `[]`, never `()`)**
   - Label every arrow with the exact variable(s) or object(s) returned/passed to the caller (e.g., `depthMap`, `pointCloud`, `inputMode, videoCapture, intrinsicsFilePath`).
   - Do **not** use parentheses `()` in arrow variable labels; use square brackets `[]` when grouping fields or qualifiers (e.g., `reconstructedFrameBundle [bgrFrame, depthMap, pointCloud]`, `isWindowOpen [3D]`).

---

## Reference Example

![Reference Architecture Diagram](./current_codebase_architecture_diagram.png)
