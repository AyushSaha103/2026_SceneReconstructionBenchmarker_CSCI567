"""Side-by-side multi-panel OpenCV video frame comparison viewer."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class ConcatenatedVideoFrameViewer:
    """Display named frames side by side with title headers in one OpenCV window."""

    def __init__(self, windowName: str = "Video Comparison", windowSize: Optional[tuple[int, int]] = None) -> None:
        self.windowName, self.windowSize, self.isWindowOpen = windowName, windowSize, False

    @staticmethod
    def _buildTitledFramePanel(panelLabel: str, frame: np.ndarray, panelHeight: int, panelWidth: int) -> np.ndarray:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.rint(np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[:2] != (panelHeight, panelWidth):
            frameHeight, frameWidth = frame.shape[:2]
            fitScaleRatio = min(panelWidth / frameWidth, panelHeight / frameHeight)
            resizedFrame = cv2.resize(
                frame,
                (max(1, round(frameWidth * fitScaleRatio)), max(1, round(frameHeight * fitScaleRatio))),
                interpolation=cv2.INTER_AREA if fitScaleRatio < 1 else cv2.INTER_LINEAR,
            )
            paddedFrame = np.zeros((panelHeight, panelWidth, 3), dtype=np.uint8)
            topOffset = (panelHeight - resizedFrame.shape[0]) // 2
            leftOffset = (panelWidth - resizedFrame.shape[1]) // 2
            paddedFrame[topOffset:topOffset + resizedFrame.shape[0], leftOffset:leftOffset + resizedFrame.shape[1]] = resizedFrame
            frame = paddedFrame
        titleBar = np.full((36, panelWidth, 3), 28, dtype=np.uint8)
        cv2.putText(titleBar, str(panelLabel), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        return np.vstack((titleBar, frame))

    def composeConcatenatedPanelImage(self, namedFrames: dict[str, np.ndarray]) -> np.ndarray:
        """Build a horizontally concatenated labeled image without opening a window."""
        if not namedFrames:
            raise ValueError("Supply at least one named frame.")
        panelHeight, panelWidth = next(iter(namedFrames.values())).shape[:2]
        return np.hstack([
            self._buildTitledFramePanel(panelLabel, frame, panelHeight, panelWidth)
            for panelLabel, frame in namedFrames.items()
        ])

    def displayConcatenatedFrames(self, namedFrames: dict[str, np.ndarray]) -> None:
        """Render named frames side by side in the OpenCV comparison window."""
        compositeFrame = self.composeConcatenatedPanelImage(namedFrames)
        if not self.isWindowOpen:
            cv2.namedWindow(self.windowName, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.windowName, *(self.windowSize or (min(1600, compositeFrame.shape[1]), min(900, compositeFrame.shape[0]))))
            self.isWindowOpen = True
        cv2.imshow(self.windowName, compositeFrame)

    def waitForContinueKeyOrClose(self, delayMs: int = 1) -> bool:
        """Pump window events; return False when Q/Esc is pressed or the window closes."""
        pressedKeyCode = cv2.waitKey(max(1, int(delayMs))) & 0xFF
        isVisible = self.isWindowOpen and cv2.getWindowProperty(self.windowName, cv2.WND_PROP_VISIBLE) >= 1
        return isVisible and pressedKeyCode not in (27, ord("q"), ord("Q"))

    def closeViewerWindow(self) -> None:
        """Close the OpenCV comparison window if open."""
        if self.isWindowOpen:
            try:
                cv2.destroyWindow(self.windowName)
            except cv2.error:
                pass
            self.isWindowOpen = False
