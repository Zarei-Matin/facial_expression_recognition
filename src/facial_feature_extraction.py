#!/usr/bin/env python3
"""
Facial Landmark Feature Extraction for Biometric Analysis

This module extracts geometric features (edge lengths and angles) from facial
landmarks detected using MediaPipe Face Mesh. The extracted features are
normalized using inter-pupillary distance and exported to Excel format for
subsequent machine learning analysis.

Author: [Your Name]
Affiliation: [Your Institution]
Correspondence: [Your Email]

References:
    - Mediapipe Face Mesh: Lugaresi et al. (2019)
    - Facial landmark normalization methods
"""

import os
import sys
from typing import List, Tuple, Dict, Optional, Set
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


# =============================================================================
# CONSTANTS AND CONFIGURATION
# =============================================================================

# MediaPipe Face Mesh constants
MP_FACE_MESH = mp.solutions.face_mesh
MP_TESSELATION = MP_FACE_MESH.FACEMESH_TESSELATION
NUM_LANDMARKS = 468

# Anatomical reference points for normalization
LEFT_EYE_CORNER = 33   # Left eye inner corner
RIGHT_EYE_CORNER = 263  # Right eye inner corner

# Default landmark indices for feature extraction
DEFAULT_LANDMARK_INDICES = [
    159, 145, 53, 65, 55, 386, 374, 285, 295, 283, 12, 15, 146, 375
]


# =============================================================================
# LANDMARK EXTRACTION FUNCTIONS
# =============================================================================

def extract_landmarks(
    image_bgr: np.ndarray,
    face_mesh: mp.solutions.face_mesh.FaceMesh
) -> Tuple[np.ndarray, bool]:
    """
    Extract 468 facial landmarks from an input image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR color space (OpenCV format).
    face_mesh : mp.solutions.face_mesh.FaceMesh
        Initialized MediaPipe Face Mesh object.

    Returns
    -------
    tuple
        - landmarks (np.ndarray): Array of shape (468, 2) containing (x, y)
          coordinates in pixel space. Returns zeros if no face detected.
        - success (bool): True if face detected, False otherwise.

    Notes
    -----
    Coordinates are scaled from normalized [0, 1] space to image pixel
    coordinates using image dimensions.
    """
    height, width = image_bgr.shape[:2]

    # Convert BGR to RGB for MediaPipe processing
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    # Check if face landmarks were detected
    if not results.multi_face_landmarks:
        return np.zeros((NUM_LANDMARKS, 2), dtype=np.float32), False

    # Extract landmarks for the first detected face
    landmarks = results.multi_face_landmarks[0].landmark
    coordinates = np.array(
        [(landmark.x * width, landmark.y * height) for landmark in landmarks],
        dtype=np.float32
    )

    return coordinates, True


# =============================================================================
# GRAPH CONSTRUCTION FUNCTIONS
# =============================================================================

def build_edges(
    selected_indices: List[int],
    connectivity_mode: str = "mesh"
) -> List[Tuple[int, int]]:
    """
    Construct edge list between selected landmark points.

    Parameters
    ----------
    selected_indices : list of int
        List of landmark indices to include in the graph.
    connectivity_mode : str, optional
        Either "fully" for complete graph connectivity or "mesh" for
        MediaPipe tesselation-based connectivity (default: "mesh").

    Returns
    -------
    list of tuple
        List of edges represented as (index_a, index_b) tuples with
        index_a < index_b for consistency.

    Raises
    ------
    ValueError
        If connectivity_mode is not "fully" or "mesh".
    """
    selected_set: Set[int] = set(selected_indices)
    edges: List[Tuple[int, int]] = []

    if connectivity_mode == "fully":
        # Create complete graph (all-to-all connectivity)
        for i, idx_a in enumerate(selected_indices):
            for idx_b in selected_indices[i + 1:]:
                edges.append((idx_a, idx_b))

    elif connectivity_mode == "mesh":
        # Use MediaPipe facial mesh topology
        for idx_a, idx_b in MP_TESSELATION:
            if idx_a in selected_set and idx_b in selected_set:
                # Ensure consistent ordering (smaller index first)
                edge = (min(idx_a, idx_b), max(idx_a, idx_b))
                edges.append(edge)

        # Remove duplicates and sort for reproducibility
        edges = sorted(set(edges))

    else:
        raise ValueError(
            f"Invalid connectivity_mode: {connectivity_mode}. "
            f"Must be 'fully' or 'mesh'."
        )

    return edges


# =============================================================================
# GEOMETRIC FEATURE COMPUTATION FUNCTIONS
# =============================================================================

def compute_edge_lengths(
    landmarks: np.ndarray,
    edges: List[Tuple[int, int]]
) -> Dict[Tuple[int, int], float]:
    """
    Compute Euclidean distances for all edges in the graph.

    Parameters
    ----------
    landmarks : np.ndarray
        Array of shape (N, 2) containing landmark coordinates.
    edges : list of tuple
        List of edges as (index_a, index_b) tuples.

    Returns
    -------
    dict
        Dictionary mapping edge tuples to their Euclidean lengths.
    """
    lengths: Dict[Tuple[int, int], float] = {}

    for idx_a, idx_b in edges:
        if landmarks.shape[0] > max(idx_a, idx_b):
            diff = landmarks[idx_a] - landmarks[idx_b]
            length = float(np.linalg.norm(diff))
            lengths[(idx_a, idx_b)] = length

    return lengths


def normalize_by_inter_pupillary_distance(
    edge_lengths: Dict[Tuple[int, int], float],
    landmarks: np.ndarray
) -> Dict[Tuple[int, int], float]:
    """
    Normalize edge lengths by inter-pupillary distance (IPD).

    This normalization provides scale invariance to account for variations
    in face-to-camera distance and image resolution.

    Parameters
    ----------
    edge_lengths : dict
        Dictionary of edge lengths to normalize.
    landmarks : np.ndarray
        Array of shape (N, 2) containing landmark coordinates.

    Returns
    -------
    dict
        Dictionary of IPD-normalized edge lengths.

    Notes
    -----
    Uses the distance between left eye inner corner (landmark 33) and
    right eye inner corner (landmark 263) as the normalization factor.
    """
    # Validate landmark array dimensions
    if landmarks.shape[0] <= max(LEFT_EYE_CORNER, RIGHT_EYE_CORNER):
        return edge_lengths

    # Compute inter-pupillary distance
    ipd_vector = landmarks[LEFT_EYE_CORNER] - landmarks[RIGHT_EYE_CORNER]
    ipd = float(np.linalg.norm(ipd_vector))

    # Avoid division by zero
    if ipd < 1e-6:
        return edge_lengths

    # Normalize all edge lengths
    normalized_lengths = {
        edge: length / ipd
        for edge, length in edge_lengths.items()
    }

    return normalized_lengths


def compute_angles_at_vertices(
    landmarks: np.ndarray,
    edges: List[Tuple[int, int]]
) -> Dict[Tuple[int, str, str], float]:
    """
    Compute angles between pairs of edges incident at each vertex.

    Parameters
    ----------
    landmarks : np.ndarray
        Array of shape (N, 2) containing landmark coordinates.
    edges : list of tuple
        List of edges as (index_a, index_b) tuples.

    Returns
    -------
    dict
        Dictionary mapping (vertex, edge1_label, edge2_label) tuples to
        angle values in degrees. Returns NaN for degenerate cases.

    Notes
    -----
    Angles are computed using the dot product formula:
        cos(θ) = (u · v) / (||u|| ||v||)
    """
    # Build adjacency list representation
    adjacency: Dict[int, List[int]] = {}
    for idx_a, idx_b in edges:
        adjacency.setdefault(idx_a, []).append(idx_b)
        adjacency.setdefault(idx_b, []).append(idx_a)

    angles: Dict[Tuple[int, str, str], float] = []

    # Compute angles at each vertex
    for vertex, neighbors in adjacency.items():
        num_neighbors = len(neighbors)

        # Iterate over all pairs of neighbors
        for i in range(num_neighbors):
            for j in range(i + 1, num_neighbors):
                neighbor_a, neighbor_b = neighbors[i], neighbors[j]

                # Compute vectors from vertex to neighbors
                vector_a = landmarks[neighbor_a] - landmarks[vertex]
                vector_b = landmarks[neighbor_b] - landmarks[vertex]

                # Compute vector norms
                norm_a = np.linalg.norm(vector_a)
                norm_b = np.linalg.norm(vector_b)

                # Handle degenerate cases
                if norm_a < 1e-6 or norm_b < 1e-6:
                    angle_deg = np.nan
                else:
                    # Compute angle using dot product
                    dot_product = np.dot(vector_a, vector_b)
                    cos_angle = np.clip(dot_product / (norm_a * norm_b), -1.0, 1.0)
                    angle_deg = float(np.degrees(np.arccos(cos_angle)))

                # Create edge labels for identification
                edge1_label = f"{min(vertex, neighbor_a)}-{max(vertex, neighbor_a)}"
                edge2_label = f"{min(vertex, neighbor_b)}-{max(vertex, neighbor_b)}"

                angles.append(((vertex, edge1_label, edge2_label), angle_deg))

    return dict(angles)


# =============================================================================
# SINGLE IMAGE INFERENCE AND VISUALIZATION
# =============================================================================

def run_single_inference(
    image_path: str,
    landmark_indices: Optional[List[int]] = None,
    connectivity_mode: str = "mesh",
    normalize: bool = True,
    show_plot: bool = True,
    save_path: Optional[str] = None
) -> Dict:
    """
    Perform feature extraction on a single image and visualize results.

    This function is useful for demonstration, debugging, or analyzing
    individual samples. It extracts landmarks, computes geometric features,
    and generates a visualization showing detected landmarks and edges.

    Parameters
    ----------
    image_path : str
        Path to the input image file.
    landmark_indices : list of int, optional
        Indices of landmarks to use. If None, uses all 468 landmarks.
    connectivity_mode : str, optional
        Edge connectivity: "fully" or "mesh" (default: "mesh").
    normalize : bool, optional
        Whether to normalize edge lengths by IPD (default: True).
    show_plot : bool, optional
        Whether to display the visualization (default: True).
    save_path : str, optional
        Path to save the visualization image. If None, not saved.

    Returns
    -------
    dict
        Dictionary containing:
        - 'landmarks': np.ndarray of shape (468, 2) with coordinates
        - 'edges': list of edge tuples
        - 'edge_lengths': dict of normalized edge lengths
        - 'angles': dict of angles at vertices
        - 'success': bool indicating if face was detected

    Raises
    ------
    FileNotFoundError
        If image file does not exist.
    ValueError
        If image cannot be read.

    Examples
    --------
    >>> result = run_single_inference(
    ...     image_path="sample_face.jpg",
    ...     landmark_indices=[159, 145, 53, 65],
    ...     show_plot=True,
    ...     save_path="visualization.png"
    ... )
    >>> if result['success']:
    ...     print(f"Detected {len(result['edges'])} edges")
    ...     print(f"IPD-normalized distances: {list(result['edge_lengths'].values())[:5]}")
    """
    # Validate input file
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Read image
    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    # Set default landmark indices
    if landmark_indices is None or len(landmark_indices) == 0:
        landmark_indices = list(range(NUM_LANDMARKS))

    # Initialize MediaPipe Face Mesh
    with MP_FACE_MESH.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        # Extract landmarks
        landmarks, success = extract_landmarks(image, face_mesh)

        if not success:
            print("Warning: No face detected in the image.", file=sys.stderr)
            return {
                'landmarks': landmarks,
                'edges': [],
                'edge_lengths': {},
                'angles': {},
                'success': False
            }

        # Build graph edges
        edges = build_edges(landmark_indices, connectivity_mode)

        # Compute edge lengths
        edge_lengths = compute_edge_lengths(landmarks, edges)

        # Normalize if requested
        if normalize:
            edge_lengths = normalize_by_inter_pupillary_distance(
                edge_lengths, landmarks
            )

        # Compute angles
        angles = compute_angles_at_vertices(landmarks, edges)

        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 10))

        # Display image (convert BGR to RGB for matplotlib)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image_rgb)

        # Plot all detected landmarks (small gray dots)
        ax.scatter(
            landmarks[:, 0], landmarks[:, 1],
            c='gray', s=5, alpha=0.5, label='All landmarks'
        )

        # Highlight selected landmarks (larger colored dots)
        selected_landmarks = landmarks[landmark_indices]
        ax.scatter(
            selected_landmarks[:, 0], selected_landmarks[:, 1],
            c='red', s=30, alpha=0.8, label='Selected landmarks',
            zorder=5
        )

        # Draw edges between selected landmarks
        for idx_a, idx_b in edges:
            pt_a = landmarks[idx_a]
            pt_b = landmarks[idx_b]

            # Color based on edge length (if normalized)
            length = edge_lengths.get((idx_a, idx_b), 0)

            ax.plot(
                [pt_a[0], pt_b[0]], [pt_a[1], pt_b[1]],
                color='blue', linewidth=1.5, alpha=0.6,
                label=f'Dist {idx_a}-{idx_b}: {length:.3f}' if idx_a == edges[0][0] else ""
            )

        # Add landmark index labels for selected points
        for i, idx in enumerate(landmark_indices):
            pt = landmarks[idx]
            ax.annotate(
                str(idx),
                (pt[0], pt[1]),
                fontsize=8,
                color='white',
                ha='center',
                va='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7),
                zorder=10
            )

        # Configure plot appearance
        ax.set_title(
            f'Facial Landmark Analysis\nEdges: {len(edges)} | Normalized: {normalize}',
            fontsize=14,
            fontweight='bold'
        )
        ax.legend(loc='upper right', fontsize=8)
        ax.axis('off')
        ax.set_aspect('equal')

        plt.tight_layout()

        # Save figure if path provided
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")

        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        # Print summary statistics
        print(f"\n{'='*60}")
        print(f"SINGLE IMAGE INFERENCE RESULTS")
        print(f"{'='*60}")
        print(f"Image: {img_path.name}")
        print(f"Landmarks detected: {NUM_LANDMARKS}")
        print(f"Selected landmarks: {len(landmark_indices)}")
        print(f"Edges constructed: {len(edges)}")
        print(f"Angles computed: {len(angles)}")

        if edge_lengths:
            lengths_values = list(edge_lengths.values())
            print(f"\nEdge Length Statistics (IPD-normalized):")
            print(f"  Mean: {np.mean(lengths_values):.4f}")
            print(f"  Std:  {np.std(lengths_values):.4f}")
            print(f"  Min:  {np.min(lengths_values):.4f}")
            print(f"  Max:  {np.max(lengths_values):.4f}")

        if angles:
            angle_values = [v for v in angles.values() if not np.isnan(v)]
            if angle_values:
                print(f"\nAngle Statistics (degrees):")
                print(f"  Mean: {np.mean(angle_values):.2f}°")
                print(f"  Std:  {np.std(angle_values):.2f}°")
                print(f"  Min:  {np.min(angle_values):.2f}°")
                print(f"  Max:  {np.max(angle_values):.2f}°")

        print(f"{'='*60}\n")

        return {
            'landmarks': landmarks,
            'edges': edges,
            'edge_lengths': edge_lengths,
            'angles': angles,
            'success': True
        }


# =============================================================================
# DATASET PROCESSING FUNCTION
# =============================================================================

def process_dataset(
    dataset_dir: str,
    landmark_indices: Optional[List[int]] = None,
    connectivity_mode: str = "mesh",
    normalize: bool = True,
    output_path: str = "features.xlsx"
) -> pd.DataFrame:
    """
    Process entire dataset and extract facial geometric features.

    Parameters
    ----------
    dataset_dir : str
        Path to directory containing subdirectories for each class label.
    landmark_indices : list of int, optional
        Indices of landmarks to use for feature extraction. If None or empty,
        uses all 468 landmarks (default: None).
    connectivity_mode : str, optional
        Edge connectivity mode: "fully" or "mesh" (default: "mesh").
    normalize : bool, optional
        Whether to normalize edge lengths by IPD (default: True).
    output_path : str, optional
        Path for output Excel file (default: "features.xlsx").

    Returns
    -------
    pd.DataFrame
        DataFrame containing extracted features with columns:
        - label: Class label
        - image: Image filename
        - dist_X-Y: Edge length between landmarks X and Y
        - angle_C_E1_E2: Angle at vertex C between edges E1 and E2

    Raises
    ------
    FileNotFoundError
        If dataset directory does not exist.

    Examples
    --------
    >>> df = process_dataset(
    ...     dataset_dir="Train",
    ...     landmark_indices=[159, 145, 53, 65],
    ...     connectivity_mode="mesh",
    ...     normalize=True,
    ...     output_path="facial_features.xlsx"
    ... )
    """
    # Set default landmark indices
    if landmark_indices is None or len(landmark_indices) == 0:
        landmark_indices = list(range(NUM_LANDMARKS))

    # Validate dataset directory
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Storage for all extracted features
    all_features: List[Dict] = []

    # Initialize MediaPipe Face Mesh
    with MP_FACE_MESH.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:

        # Iterate over class labels (subdirectories)
        for label_dir in sorted(dataset_path.iterdir()):
            if not label_dir.is_dir():
                continue

            label = label_dir.name

            # Process all images in the label directory
            for img_path in sorted(label_dir.glob("*")):
                if not img_path.is_file():
                    continue

                # Read image
                image = cv2.imread(str(img_path))
                if image is None:
                    print(f"Warning: Failed to read image: {img_path}", file=sys.stderr)
                    continue

                # Extract landmarks
                landmarks, success = extract_landmarks(image, face_mesh)
                if not success:
                    print(f"Warning: No face detected in: {img_path}", file=sys.stderr)
                    continue

                # Build graph edges
                edges = build_edges(landmark_indices, connectivity_mode)

                # Compute edge lengths
                edge_lengths = compute_edge_lengths(landmarks, edges)

                # Normalize if requested
                if normalize:
                    edge_lengths = normalize_by_inter_pupillary_distance(
                        edge_lengths, landmarks
                    )

                # Compute angles
                angles = compute_angles_at_vertices(landmarks, edges)

                # Assemble feature vector
                feature_row = {
                    "label": label,
                    "image": img_path.name
                }

                # Add edge length features
                for (idx_a, idx_b), length in edge_lengths.items():
                    feature_name = f"dist_{idx_a}-{idx_b}"
                    feature_row[feature_name] = length

                # Add angle features
                for (vertex, edge1, edge2), angle in angles.items():
                    feature_name = f"angle_{vertex}_{edge1}_{edge2}"
                    feature_row[feature_name] = angle

                all_features.append(feature_row)

    # Create DataFrame and export to Excel
    df = pd.DataFrame(all_features)
    df.to_excel(output_path, index=False)

    print(f"Successfully processed {len(df)} images.")
    print(f"Extracted {len(df.columns) - 2} geometric features.")
    print(f"Output saved to: {output_path}")

    return df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    import argparse

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Facial Landmark Feature Extraction Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run single image inference with visualization
  python facial_feature_extraction.py --infer sample.jpg --show

  # Process entire dataset
  python facial_feature_extraction.py --dataset Train --output features.xlsx

  # Single inference without plot, save visualization
  python facial_feature_extraction.py --infer face.png --save-vis result.png
        """
    )

    parser.add_argument(
        "--infer", "-i",
        type=str,
        help="Path to single image for inference and visualization"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="Train",
        help="Path to dataset directory (default: Train)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="dataset_features.xlsx",
        help="Output Excel file path (default: dataset_features.xlsx)"
    )
    parser.add_argument(
        "--show", "-s",
        action="store_true",
        help="Show visualization plot (for single inference)"
    )
    parser.add_argument(
        "--save-vis",
        type=str,
        help="Save visualization to specified path (for single inference)"
    )
    parser.add_argument(
        "--connectivity", "-c",
        type=str,
        choices=["mesh", "fully"],
        default="mesh",
        help="Edge connectivity mode (default: mesh)"
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable IPD normalization"
    )

    args = parser.parse_args()

    # Default landmark indices
    SELECTED_LANDMARKS = [
        159, 145, 53, 65, 55, 386, 374, 285, 295, 283, 12, 15, 146, 375
    ]

    try:
        # Single image inference mode
        if args.infer:
            print(f"\n{'='*60}")
            print("RUNNING SINGLE IMAGE INFERENCE")
            print(f"{'='*60}\n")

            result = run_single_inference(
                image_path=args.infer,
                landmark_indices=SELECTED_LANDMARKS,
                connectivity_mode=args.connectivity,
                normalize=not args.no_normalize,
                show_plot=args.show,
                save_path=args.save_vis
            )

            if not result['success']:
                print("No face detected in the provided image.")
                sys.exit(1)

            print("Single inference completed successfully.")

        # Dataset processing mode (default)
        else:
            print(f"\n{'='*60}")
            print("PROCESSING ENTIRE DATASET")
            print(f"{'='*60}\n")
            print(f"Dataset directory: {args.dataset}")
            print(f"Output file: {args.output}")
            print(f"Connectivity mode: {args.connectivity}")
            print(f"Normalization: {'enabled' if not args.no_normalize else 'disabled'}")
            print(f"Selected landmarks: {len(SELECTED_LANDMARKS)} points\n")

            features_df = process_dataset(
                dataset_dir=args.dataset,
                landmark_indices=SELECTED_LANDMARKS,
                connectivity_mode=args.connectivity,
                normalize=not args.no_normalize,
                output_path=args.output
            )

            print("\nFeature extraction completed successfully.")
            print(f"DataFrame shape: {features_df.shape}")
            print(f"Total features extracted: {len(features_df.columns) - 2}")
            print(f"Sample columns: {list(features_df.columns)[:10]}...")

    except FileNotFoundError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error during processing: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)