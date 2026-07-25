"""
Companion AI — main.py
Task 1: Camera Capture Pipeline

Run:
    python main.py

Controls:
    q  -> quit
    r  -> start recording
    s  -> stop recording
"""
import append
import cv2
import time
import mediapipe as mp
from matplotlib.typing import RGBColorType


class CameraStream:
    """Wraps camera open/read/release so the rest of the app doesn't touch cv2 directly."""

    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera source: {source}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self):
        """Returns (success, frame). Never raises on a bad read — caller decides what to do."""
        return self.cap.read()

    def release(self):
        self.cap.release()


class FPSCounter:
    """Measures real frame-to-frame time rather than trusting the camera's reported FPS."""

    def __init__(self):
        self.prev_time = time.time()
        self.fps = 0.0

    def tick(self):
        curr_time = time.time()
        elapsed = curr_time - self.prev_time
        self.prev_time = curr_time
        if elapsed > 0:
            self.fps = 1 / elapsed
        return self.fps


class ClipRecorder:
    """Handles start/stop recording to an mp4 file without leaking VideoWriter state elsewhere."""

    def __init__(self, frame_size, fps=20.0, output_path="clip.mp4"):
        self.frame_size = frame_size
        self.fps = fps
        self.output_path = output_path
        self.writer = None
        self.is_recording = False

    def start(self):
        if self.is_recording:
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, self.frame_size)
        self.is_recording = True
        print(f"[ClipRecorder] Recording started -> {self.output_path}")

    def write(self, frame):
        if self.is_recording and self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if not self.is_recording:
            return
        self.is_recording = False
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        print(f"[ClipRecorder] Recording stopped, saved to {self.output_path}")

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def main():
    camera = CameraStream(source=0)
    fps_counter = FPSCounter()
    recorder = ClipRecorder(frame_size=(camera.width, camera.height), fps=20.0, output_path="clip.mp4")
    detector = FaceMeshDetector()

    window_name = "Companion AI - Camera Feed"

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("[main] Camera read failed — retrying...")
                time.sleep(0.5)
                continue

            fps = fps_counter.tick()

            #FPS unaffected by drawing
            results = detector.process(frame)

            # Save the CLEAN frame (no overlay) so recorded footage isn't polluted with debug text.
            recorder.write(frame)

            # Build a separate display copy with overlays — never overlay onto the frame you record.
            display_frame = frame.copy()
            cv2.putText(
                display_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            landmark_points = detector.get_landmarks_points(results, camera.width, camera.height)

            if landmark_points is not None:
                for point in landmark_points:
                    cv2.circle(display_frame, point, 1, (0, 255, 0), -1)

            if recorder.is_recording:
                cv2.circle(display_frame, (camera.width - 30, 30), 10, (0, 0, 255), -1)

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                recorder.start()
            elif key == ord("s"):
                recorder.stop()

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        recorder.release()
        camera.release()
        cv2.destroyAllWindows()

class FaceMeshDetector:

    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode = False,
        max_num_faces = 1,
        refine_landmarks = True,
        min_detection_confidence = 0.5)

    def process(self, frame):
        results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return results

    def get_landmarks_points(self, results, frame_width, frame_height):
        if results.multi_face_landmarks:
            landmarks_list = results.multi_face_landmarks[0].landmark
            points = []
            for point in landmarks_list:
                pixel_x = int(point.x * frame_width)
                pixel_y = int(point.y * frame_height)
                points.append([pixel_x, pixel_y])
            return points
        return None


if __name__ == "__main__":
    main()