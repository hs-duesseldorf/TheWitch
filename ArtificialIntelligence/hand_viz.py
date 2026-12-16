from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import msgspec
import numpy as np

from shared.events import HandTrigger, Scene

SCAN_DURATION_S = 5.0
SCAN_RUNNING_MAX = 0.99
# Glow goes off this long after the scene 7 sentence becomes audible, so it visibly ends while she speaks
SCAN_RELEASE_DELAY_S = 2.0

RING_RED = "red"
RING_GREEN = "green"
RING_OFF = "off"

# Fog mask cleanup on the PC, so the Jetson stays unchanged
MASK_THRESHOLD = 127
MASK_BLUR_KERNEL = 9
MASK_JPEG_QUALITY = 80
# Blobs below this share of the mask are noise (a fingertip alone is ~0.3 %)
MIN_BLOB_AREA_RATIO = 0.002

HAND_PROMPT_SCENES = frozenset(
    {
        Scene.SCENE_4_AWAITING_HAND,
        Scene.SCENE_5_HANDSCAN,
        Scene.SCENE_6_HAND_DETECTED,
        Scene.DEBUG_HAND_TILTED,
        Scene.DEBUG_WRONG_SIDE,
        Scene.DEBUG_NOT_FULLY_IN_VIEW,
        Scene.DEBUG_HAND_PULLED_AWAY,
        Scene.DEBUG_GASLIGHT,
    }
)
SCANNING_SCENES = frozenset({Scene.SCENE_5_HANDSCAN, Scene.SCENE_6_HAND_DETECTED})


class HandVizFrame(msgspec.Struct):
    """One frame from ImageProcessing on /ws/ip-ai-handviz."""

    trigger: HandTrigger
    points: list[list[float]]


@dataclass
class HandVizComposer:
    """Turns scene + live hand status into the Unreal hand stage message `ring|scan|points`."""

    scan_started_at: float | None = field(default=None)
    voice_audible_at: float | None = field(default=None)

    def compose(
        self,
        scene: Scene,
        trigger: HandTrigger,
        points: list[list[float]],
        now: float,
        voice_audible: bool = False,
    ) -> str:
        hand_ok = trigger is HandTrigger.DETECTED
        ring = self._ring(scene, hand_ok)
        scan = self._scan(scene, now, voice_audible)
        point_text = ";".join(f"{x:.4f},{y:.4f}" for x, y in points) if hand_ok else ""
        return f"{ring}|{scan:.3f}|{point_text}"

    @staticmethod
    def _ring(scene: Scene, hand_ok: bool) -> str:
        # Circle only exists from "Lege deine Hand in den Stein" (end of scene 3) until the witch
        # has finished reading it (end of scene 7); otherwise it shrinks away.
        if scene is Scene.SCENE_7_HANDSCAN_DONE:
            return RING_GREEN
        if scene not in HAND_PROMPT_SCENES:
            return RING_OFF
        return RING_GREEN if hand_ok else RING_RED

    def _scan(self, scene: Scene, now: float, voice_audible: bool) -> float:
        # Scene 7 starts before its sentence is audible (LLM, TTS, prebuffer, speaker delay): stay charged until
        # "nimm deine Hand raus" is heard, then off, so a hand pulled out leaves no orange blocks
        if scene is Scene.SCENE_7_HANDSCAN_DONE:
            self.scan_started_at = None
            if voice_audible and self.voice_audible_at is None:
                self.voice_audible_at = now
            released = self.voice_audible_at is not None and now - self.voice_audible_at >= SCAN_RELEASE_DELAY_S
            return 0.0 if released else 1.0
        self.voice_audible_at = None
        if scene not in SCANNING_SCENES:
            self.scan_started_at = None
            return 0.0
        if self.scan_started_at is None:
            self.scan_started_at = now
        return min(SCAN_RUNNING_MAX, (now - self.scan_started_at) / SCAN_DURATION_S)


def clean_fog_mask(jpeg: bytes) -> bytes:
    """Drops speckles and fills holes in the fog mask JPEG from ImageProcessing, without landmarks."""
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Hand viz fog mask is not a decodable JPEG ({len(jpeg)} bytes)")
    _, binary = cv2.threshold(gray, MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(binary)
    large = [c for c in contours if cv2.contourArea(c) >= MIN_BLOB_AREA_RATIO * binary.size]
    cv2.drawContours(solid, large, -1, 255, cv2.FILLED)
    soft = cv2.GaussianBlur(solid, (MASK_BLUR_KERNEL, MASK_BLUR_KERNEL), 0)
    # 3 channels: Unreal's Import Buffer As Texture 2D handles RGB JPEGs reliably
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(soft, cv2.COLOR_GRAY2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), MASK_JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"Hand viz fog mask JPEG encoding failed for mask shape {soft.shape}")
    return encoded.tobytes()
