import numpy as np
import cv2

# Convert detected veins into numbers that a rule engine can reason about
def extract_vein_features(skeleton, image_shape):
   
    h, w = image_shape
    num_labels, labels = cv2.connectedComponents(
        skeleton.astype(np.uint8), connectivity=8
    )

    veins = []

    for i in range(1, num_labels):
        coords = np.column_stack(np.where(labels == i))
        if len(coords) < 30:
            continue

        length = len(coords)

        # Bounding box (for position only)
        y_coords, x_coords = coords[:, 0], coords[:, 1]

        # Straightness (approximate)
        p1, p2 = coords[0], coords[-1]
        euclidean = np.linalg.norm(p1 - p2)
        straightness = euclidean / (length + 1e-6)
        
        # Centroid for visualization (y, x format for image coordinates)
        centroid_y = np.mean(y_coords)
        centroid_x = np.mean(x_coords)
        
        # Calculate additional features for better clinical assessment
        # Diameter estimation (average thickness of the vein)
        diameter = estimate_vein_diameter(coords, skeleton)
        
        # Tortuosity (how curved/twisted the vein is)
        tortuosity = calculate_tortuosity(coords)

        veins.append({
            "id": i,
            "length": length,
            "straightness": straightness,
            "x_pos": np.mean(x_coords) / w,
            "y_pos": np.mean(y_coords) / h,
            "centroid": (centroid_y, centroid_x),  # Required for visualization
            "diameter": diameter,  # Useful for clinical decisions
            "tortuosity": tortuosity,  # Lower is better for IV insertion
        })

    return veins


def estimate_vein_diameter(coords, skeleton):

    # Sample a few points along the vein
    if len(coords) < 5:
        return 1.0
    
    sample_indices = np.linspace(0, len(coords)-1, min(10, len(coords)), dtype=int)
    sample_coords = coords[sample_indices]
    
    diameters = []
    for y, x in sample_coords:
        # Check local neighborhood
        y_min, y_max = max(0, y-5), min(skeleton.shape[0], y+6)
        x_min, x_max = max(0, x-5), min(skeleton.shape[1], x+6)
        
        local_region = skeleton[y_min:y_max, x_min:x_max]
        if local_region.size > 0:
            # Count connected pixels in perpendicular direction
            local_diameter = np.sum(local_region) / len(local_region)
            diameters.append(local_diameter)
    
    return np.mean(diameters) if diameters else 1.0


def calculate_tortuosity(coords):

    if len(coords) < 3:
        return 0.0
    
    # Arc length (actual path length)
    distances = np.sqrt(np.sum(np.diff(coords, axis=0)**2, axis=1))
    arc_length = np.sum(distances)
    
    # Chord length (straight-line distance)
    chord_length = np.linalg.norm(coords[0] - coords[-1])
    
    if chord_length < 1e-6:
        return 0.0
    
    # Tortuosity index: (arc_length / chord_length) - 1
    # 0 = straight line, higher values = more tortuous
    tortuosity = (arc_length / chord_length) - 1.0
    
    return tortuosity


def calculate_vein_angle(coords):

    if len(coords) < 2:
        return 0.0
    
    # Use endpoints to determine overall direction
    dy = coords[-1][0] - coords[0][0]
    dx = coords[-1][1] - coords[0][1]
    
    angle = np.degrees(np.arctan2(dy, dx))
    
    # Normalize to 0-180 range
    angle = angle % 180
    
    return angle


def calculate_depth_score(y_pos, straightness, diameter):
    
    # Veins closer to the dorsal surface (middle of hand) tend to be more superficial
    # This is a simplified heuristic
    position_score = 1.0 - abs(y_pos - 0.5) * 2  # Peak at center
    
    # Straighter, thicker veins are often more superficial and visible
    depth_score = 0.4 * position_score + 0.3 * straightness + 0.3 * min(diameter / 3.0, 1.0)
    
    return depth_score