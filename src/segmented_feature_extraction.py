--- segmented_feature_extraction.py (原始)


+++ segmented_feature_extraction.py (修改后)
#!/usr/bin/env python3
"""
Segmented Facial Feature Extraction using MediaPipe Face Mesh

This module extracts geometric features from anatomically defined facial regions
by segmenting the 468 MediaPipe landmarks into distinct groups (e.g., Left Eye,
Right Eye, Nose, Mouth, Outer Contour). Features are computed independently for
each segment and saved to a structured CSV file.

Author: [Your Name]
Affiliation: [Your Institution]
Email: [Your Email]
Date: 2024-01-01
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt

# Configure matplotlib for non-interactive backends if needed
if os.environ.get('DISPLAY') is None:
    plt.switch_backend('Agg')

# -------------------- Constants & Configuration --------------------

# MediaPipe Face Mesh Connections
MP_TESSELATION = mp.solutions.face_mesh.FACEMESH_TESSELATION
MP_CONTOUR = mp.solutions.face_mesh.FACEMESH_CONTOURS
MP_IRISES = mp.solutions.face_mesh.FACEMESH_IRISES

# Anatomical Landmark Groups (based on MediaPipe indices)
# Reference: https://google.github.io/mediapipe/solutions/face_mesh.html
FACIAL_SEGMENTS = {
    "left_eye": [
        33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
    ],
    "right_eye": [
        362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
    ],
    "left_eyebrow": [
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46
    ],
    "right_eyebrow": [
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276
    ],
    "nose": [
        1, 197, 195, 5, 4, 75, 97, 2, 326, 327, 358, 48, 114, 129, 227, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 245, 244, 243, 242, 241, 240, 239, 238, 237, 236, 235, 234, 233, 232, 231, 230, 229, 228, 23, 226, 225, 224, 223, 222, 221, 220, 219, 218, 217, 216, 215, 214, 213, 212, 211, 210, 209, 208, 207, 206, 205, 204, 203, 202, 201, 200, 199, 198
    ],
    "mouth_outer": [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78
    ],
    "mouth_inner": [
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61
    ],
    "face_contour": [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
}

# Colors for visualization (BGR for OpenCV)
SEGMENT_COLORS = {
    "left_eye": (0, 255, 0),      # Green
    "right_eye": (255, 0, 0),     # Blue
    "left_eyebrow": (0, 255, 255),# Yellow
    "right_eyebrow": (255, 255, 0),# Cyan
    "nose": (128, 0, 128),        # Purple
    "mouth_outer": (0, 0, 255),   # Red
    "mouth_inner": (255, 0, 255), # Magenta
    "face_contour": (192, 192, 192)# Gray
}


@dataclass
class SegmentFeatures:
    """Container for features extracted from a single facial segment."""
    segment_name: str
    landmark_count: int
    area: float
    perimeter: float
    centroid_x: float
    centroid_y: float
    width: float
    height: float
    aspect_ratio: float
    mean_edge_length: float
    std_edge_length: float
    min_edge_length: float
    max_edge_length: float
    ipd_normalized: bool


# -------------------- Core Processing Functions --------------------

def extract_landmarks(image_bgr: np.ndarray, face_mesh: mp.solutions.face_mesh.FaceMesh) -> Tuple[np.ndarray, bool]:
    """
    Extract 468 facial landmarks from an input image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR color space.
    face_mesh : mp.solutions.face_mesh.FaceMesh
        Initialized MediaPipe FaceMesh object.

    Returns
    -------
    Tuple[np.ndarray, bool]
        A tuple containing:
        - landmarks: Array of shape (468, 2) with (x, y) coordinates.
        - success: Boolean indicating if a face was detected.
    """
    h, w = image_bgr.shape[:2]
    rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if not results.multi_face_landmarks:
        return np.zeros((468, 2), dtype=np.float32), False

    lm = results.multi_face_landmarks[0].landmark
    pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
    return pts, True


def get_segment_edges(segment_indices: List[int], connectivity: str = "mesh") -> List[Tuple[int, int]]:
    """
    Build a list of edges connecting landmarks within a specific segment.

    Parameters
    ----------
    segment_indices : List[int]
        List of landmark indices belonging to the segment.
    connectivity : str
        Connectivity type: "mesh" (MediaPipe topology) or "fully" (complete graph).

    Returns
    -------
    List[Tuple[int, int]]
        List of edges represented as tuples of landmark indices.
    """
    sel_set = set(segment_indices)
    edges = []

    if connectivity == "fully":
        for i, a in enumerate(segment_indices):
            for b in segment_indices[i + 1:]:
                edges.append((a, b))
    else:  # "mesh"
        for a, b in MP_TESSELATION:
            if a in sel_set and b in sel_set:
                edge = (min(a, b), max(a, b))
                if edge not in edges:
                    edges.append(edge)
        edges.sort()

    return edges


def compute_polygon_area(pts: np.ndarray, indices: List[int]) -> float:
    """
    Compute the area of a polygon defined by landmark points using the Shoelace formula.

    Parameters
    ----------
    pts : np.ndarray
        Array of all landmarks.
    indices : List[int]
        Indices defining the polygon vertices in order.

    Returns
    -------
    float
        Area of the polygon. Returns 0.0 if fewer than 3 points.
    """
    if len(indices) < 3:
        return 0.0

    poly_pts = pts[indices]
    x = poly_pts[:, 0]
    y = poly_pts[:, 1]

    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def compute_perimeter(pts: np.ndarray, indices: List[int]) -> float:
    """
    Compute the perimeter of a polygon defined by landmark points.

    Parameters
    ----------
    pts : np.ndarray
        Array of all landmarks.
    indices : List[int]
        Indices defining the polygon vertices in order.

    Returns
    -------
    float
        Perimeter length.
    """
    if len(indices) < 2:
        return 0.0

    poly_pts = pts[indices]
    diffs = np.diff(poly_pts, axis=0, append=poly_pts[0:1])
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def extract_segment_features(pts: np.ndarray, segment_name: str, indices: List[int],
                             normalize: bool = True) -> SegmentFeatures:
    """
    Extract geometric features for a specific facial segment.

    Features include: Area, Perimeter, Centroid, Bounding Box dimensions,
    Aspect Ratio, and Edge Length statistics.

    Parameters
    ----------
    pts : np.ndarray
        Array of shape (468, 2) containing all facial landmarks.
    segment_name : str
        Name of the facial segment.
    indices : List[int]
        Landmark indices belonging to this segment.
    normalize : bool
        If True, normalize lengths by Inter-Pupillary Distance (IPD).

    Returns
    -------
    SegmentFeatures
        Dataclass containing computed features.
    """
    seg_pts = pts[indices]

    # Basic counts
    n_points = len(indices)

    # Geometric properties
    area = compute_polygon_area(pts, indices)
    perimeter = compute_perimeter(pts, indices)

    # Centroid
    centroid = np.mean(seg_pts, axis=0)
    cx, cy = centroid

    # Bounding box
    x_min, y_min = np.min(seg_pts, axis=0)
    x_max, y_max = np.max(seg_pts, axis=0)
    width = x_max - x_min
    height = y_max - y_min
    aspect_ratio = width / height if height > 1e-6 else 0.0

    # Edge analysis
    edges = get_segment_edges(indices, connectivity="mesh")
    if edges:
        lengths = [np.linalg.norm(pts[a] - pts[b]) for a, b in edges]
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        min_len = np.min(lengths)
        max_len = np.max(lengths)
    else:
        mean_len = std_len = min_len = max_len = 0.0

    # Normalization by IPD (distance between eyes: 33-263)
    ipd_norm = False
    if normalize:
        try:
            ipd = np.linalg.norm(pts[33] - pts[263])
            if ipd > 1e-6:
                area /= (ipd ** 2)
                perimeter /= ipd
                width /= ipd
                height /= ipd
                mean_len /= ipd
                std_len /= ipd
                min_len /= ipd
                max_len /= ipd
                ipd_norm = True
        except IndexError:
            pass  # Skip normalization if indices missing

    return SegmentFeatures(
        segment_name=segment_name,
        landmark_count=n_points,
        area=area,
        perimeter=perimeter,
        centroid_x=cx,
        centroid_y=cy,
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        mean_edge_length=mean_len,
        std_edge_length=std_len,
        min_edge_length=min_len,
        max_edge_length=max_len,
        ipd_normalized=ipd_norm
    )


def process_image_segments(image_path: str, normalize: bool = True,
                           save_vis: Optional[str] = None) -> Dict[str, SegmentFeatures]:
    """
    Process a single image, extracting features for each defined facial segment.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    normalize : bool
        Whether to normalize features by IPD.
    save_vis : Optional[str]
        Path to save visualization image. If None, no visualization is saved.

    Returns
    -------
    Dict[str, SegmentFeatures]
        Dictionary mapping segment names to their feature objects.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        pts, success = extract_landmarks(img, face_mesh)

        if not success:
            raise RuntimeError("No face detected in the image.")

        results = {}
        vis_img = img.copy()

        for seg_name, indices in FACIAL_SEGMENTS.items():
            # Filter indices that exist (safety check)
            valid_indices = [i for i in indices if i < pts.shape[0]]
            if len(valid_indices) < 3:
                continue

            features = extract_segment_features(pts, seg_name, valid_indices, normalize)
            results[seg_name] = features

            # Visualization
            if save_vis:
                color = SEGMENT_COLORS.get(seg_name, (128, 128, 128))
                seg_pts = pts[valid_indices].astype(np.int32)

                # Draw points
                for pt in seg_pts:
                    cv2.circle(vis_img, tuple(pt), 3, color, -1)

                # Draw contour
                hull = cv2.convexHull(seg_pts)
                cv2.polylines(vis_img, [hull], True, color, 1)

        if save_vis:
            # Add labels
            y_offset = 30
            for i, (name, feat) in enumerate(results.items()):
                label = f"{name}: Area={feat.area:.2f}"
                cv2.putText(vis_img, label, (10, y_offset + i * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            cv2.imwrite(save_vis, vis_img)
            print(f"Visualization saved to: {save_vis}")

        return results


def process_dataset_segments(dataset_dir: str, output_csv: str,
                             normalize: bool = True, verbose: bool = True) -> None:
    """
    Process all images in a dataset directory, extracting segmented features.

    The dataset directory should be organized as:
        dataset_dir/
            class_1/
                img1.jpg
                img2.jpg
            class_2/
                img3.jpg

    Parameters
    ----------
    dataset_dir : str
        Root directory of the dataset.
    output_csv : str
        Path to the output CSV file.
    normalize : bool
        Whether to normalize features by IPD.
    verbose : bool
        If True, print progress messages.
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    all_rows = []
    processed_count = 0
    error_count = 0

    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as face_mesh:
        # Sort classes for reproducibility
        classes = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])

        for class_name in classes:
            class_path = dataset_path / class_name
            images = sorted(class_path.glob("*.jpg")) + sorted(class_path.glob("*.png")) + sorted(class_path.glob("*.jpeg"))

            if verbose:
                print(f"Processing class '{class_name}': {len(images)} images")

            for img_path in images:
                try:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        if verbose:
                            print(f"  [WARN] Could not read: {img_path}", file=sys.stderr)
                        continue

                    pts, success = extract_landmarks(img, face_mesh)
                    if not success:
                        if verbose:
                            print(f"  [WARN] No face: {img_path}", file=sys.stderr)
                        continue

                    # Base row info
                    base_row = {
                        "label": class_name,
                        "image": img_path.name,
                        "image_path": str(img_path)
                    }

                    # Extract features for each segment
                    for seg_name, indices in FACIAL_SEGMENTS.items():
                        valid_indices = [i for i in indices if i < pts.shape[0]]
                        if len(valid_indices) < 3:
                            continue

                        feat = extract_segment_features(pts, seg_name, valid_indices, normalize)

                        # Flatten features into row columns
                        prefix = f"{seg_name}_"
                        base_row[f"{prefix}landmark_count"] = feat.landmark_count
                        base_row[f"{prefix}area"] = feat.area
                        base_row[f"{prefix}perimeter"] = feat.perimeter
                        base_row[f"{prefix}centroid_x"] = feat.centroid_x
                        base_row[f"{prefix}centroid_y"] = feat.centroid_y
                        base_row[f"{prefix}width"] = feat.width
                        base_row[f"{prefix}height"] = feat.height
                        base_row[f"{prefix}aspect_ratio"] = feat.aspect_ratio
                        base_row[f"{prefix}mean_edge"] = feat.mean_edge_length
                        base_row[f"{prefix}std_edge"] = feat.std_edge_length
                        base_row[f"{prefix}min_edge"] = feat.min_edge_length
                        base_row[f"{prefix}max_edge"] = feat.max_edge_length

                    all_rows.append(base_row)
                    processed_count += 1

                    if verbose and processed_count % 10 == 0:
                        print(f"  Processed {processed_count} images...")

                except Exception as e:
                    error_count += 1
                    if verbose:
                        print(f"  [ERROR] Processing {img_path}: {e}", file=sys.stderr)

    if not all_rows:
        raise ValueError("No valid images processed. Check input directory and images.")

    df = pd.DataFrame(all_rows)
    df.to_csv(output_csv, index=False)

    if verbose:
        print(f"\n✅ Successfully processed {processed_count} images.")
        print(f"❌ Skipped {error_count} images due to errors.")
        print(f"📊 Output saved to: {output_csv}")
        print(f"📈 Total features per image: {len(df.columns) - 3}")


# -------------------- Main Entry Point --------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract geometric features from segmented facial regions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image inference with visualization
  python segmented_feature_extraction.py -i face.jpg --show

  # Process dataset and save to CSV
  python segmented_feature_extraction.py -d ./Dataset -o features.csv

  # Process without IPD normalization
  python segmented_feature_extraction.py -d ./Dataset -o features.csv --no-normalize
        """
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-i", "--infer", type=str, help="Path to single image for inference")
    group.add_argument("-d", "--dataset", type=str, help="Path to dataset directory")

    parser.add_argument("-o", "--output", type=str, default="segmented_features.csv",
                        help="Output CSV file path (default: segmented_features.csv)")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Disable IPD normalization")
    parser.add_argument("--save-vis", type=str,
                        help="Save visualization to this path (single image mode only)")
    parser.add_argument("--show", action="store_true",
                        help="Display visualization window (single image mode)")

    args = parser.parse_args()

    normalize = not args.no_normalize

    try:
        if args.infer:
            print(f"Running single inference on: {args.infer}")
            results = process_image_segments(
                args.infer,
                normalize=normalize,
                save_vis=args.save_vis
            )

            print("\n--- Extracted Segment Features ---")
            print(f"{'Segment':<15} | {'Area':<10} | {'Perimeter':<10} | {'Aspect Ratio':<12}")
            print("-" * 55)
            for name, feat in results.items():
                print(f"{name:<15} | {feat.area:10.4f} | {feat.perimeter:10.4f} | {feat.aspect_ratio:12.4f}")

            if args.show and args.save_vis is None:
                # Generate temp vis for display if not saved
                temp_vis = "temp_vis.png"
                process_image_segments(args.infer, normalize=normalize, save_vis=temp_vis)
                vis_img = cv2.imread(temp_vis)
                plt.figure(figsize=(12, 12))
                plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.tight_layout()
                plt.show()
                os.remove(temp_vis)

        elif args.dataset:
            print(f"Processing dataset: {args.dataset}")
            process_dataset_segments(
                args.dataset,
                args.output,
                normalize=normalize,
                verbose=True
            )

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()