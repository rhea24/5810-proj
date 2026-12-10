"""omr: deep-learning Optical Music Recognition system (CIS 5810 final project)."""
import os

__version__ = "0.1.0"

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = "runs/reader/best.pt"
DEFAULT_DETECTOR = "runs/detect/runs/yolo_dyn_v2/weights/best.pt"
DEFAULT_TIE_RESCORING = os.path.join(REPO, "assets", "recognizer", "tie_rescoring.json")
