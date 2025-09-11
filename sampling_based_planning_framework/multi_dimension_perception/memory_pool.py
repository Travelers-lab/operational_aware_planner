import matplotlib.pyplot as plt
import copy
from dataclasses import dataclass, field
import numpy as np
from typing import List, Dict, Any, Tuple
from scipy import spatial
import warnings

@dataclass
class Config:
    """Configuration class for object recognition and data storage"""
    work_space: List[List[float]] = field(default_factory=lambda: [[0.30, 0.05], [0.85, 0.6]])
    grid_resolution: int = 100
    contact_threshold: float = 0.005  # 5mm threshold for contact detection
    min_object_points: int = 10  # Minimum points to form an object


class ObjectRecognitionAndStorage:
    """
    A class for object recognition and data storage management.

    This class handles:
    - Coordinate transformation between grid and workspace
    - Tactile data processing and object recognition
    - Object dictionary maintenance and updating
    - Point cloud history management
    - Object contour inference from binary grid maps
    """

    def __init__(self, config: Config):
        """
        Initialize the object recognition and data manager.

        Args:
            config: Configuration object containing workspace and resolution parameters
        """
        self.config = config
        self.work_space = config.workspace_bounds
        self.grid_resolution = config.grid_resolution
        self.contact_threshold = config.contact_threshold

        # Calculate grid parameters
        self.x_min, self.y_min = self.work_space[0]
        self.x_max, self.y_max = self.work_space[1]
        self.x_range = self.x_max - self.x_min
        self.y_range = self.y_max - self.y_min

        self.object_dict = {}

    def coordinate_transform(self,
                             coord: List[float],
                             to_grid: bool = True) -> List[float]:
        """
        Transform coordinates between workspace and grid space.

        Args:
            coord: Input coordinates [x, y] or [grid_x, grid_y]
            to_grid: If True, transform workspace to grid; else grid to workspace

        Returns:
            Transformed coordinates
        """
        if to_grid:
            # Workspace to grid coordinates
            x, y = coord
            grid_x = int((x - self.x_min) / self.x_range * self.grid_resolution)
            grid_y = int((y - self.y_min) / self.y_range * self.grid_resolution)

            # Clamp to grid boundaries
            grid_x = max(0, min(self.grid_resolution - 1, grid_x))
            grid_y = max(0, min(self.grid_resolution - 1, grid_y))

            return [grid_x, grid_y]
        else:
            # Grid to workspace coordinates
            grid_x, grid_y = coord
            x = self.x_min + (grid_x / self.grid_resolution) * self.x_range
            y = self.y_min + (grid_y / self.grid_resolution) * self.y_range

            return [x, y]

    def is_point_in_contour(self,
                            point: List[float],
                            contour_equation: Dict[str, Any]) -> bool:
        """
        Check if a point is inside or near a contour.

        Args:
            point: Point coordinates [x, y]
            contour_equation: Contour equation dictionary

        Returns:
            True if point is inside or near the contour
        """
        shape = contour_equation.get('shape', '')
        params = contour_equation.get('params', {})

        if shape == 'circle':
            center = params.get('center', [0, 0])
            radius = params.get('radius', 0)
            distance = np.sqrt((point[0] - center[0]) ** 2 + (point[1] - center[1]) ** 2)
            return distance <= (radius + self.contact_threshold)

        elif shape == 'square' or shape == 'rectangle':
            center = params.get('center', [0, 0])
            if 'side_length' in params:
                side = params['side_length']
                half_side = side / 2
                x_min, x_max = center[0] - half_side, center[0] + half_side
                y_min, y_max = center[1] - half_side, center[1] + half_side
            else:
                width = params.get('width', 0)
                height = params.get('height', 0)
                half_width, half_height = width / 2, height / 2
                x_min, x_max = center[0] - half_width, center[0] + half_width
                y_min, y_max = center[1] - half_height, center[1] + half_height

            # Check if point is inside expanded bounding box
            expanded_x_min = x_min - self.contact_threshold
            expanded_x_max = x_max + self.contact_threshold
            expanded_y_min = y_min - self.contact_threshold
            expanded_y_max = y_max + self.contact_threshold

            return (expanded_x_min <= point[0] <= expanded_x_max and
                    expanded_y_min <= point[1] <= expanded_y_max)

        elif shape == 'triangle':
            vertices = params.get('vertices', [])
            if len(vertices) < 3:
                return False

            # Simple bounding box check for triangles
            x_coords = [v[0] for v in vertices]
            y_coords = [v[1] for v in vertices]

            expanded_x_min = min(x_coords) - self.contact_threshold
            expanded_x_max = max(x_coords) + self.contact_threshold
            expanded_y_min = min(y_coords) - self.contact_threshold
            expanded_y_max = max(y_coords) + self.contact_threshold

            return (expanded_x_min <= point[0] <= expanded_x_max and
                    expanded_y_min <= point[1] <= expanded_y_max)

        return False



    def object_update(self, contact_data: List[List[float]], grid_map: np.ndarray) -> None:
        """
        Process contact data and update the object dictionary.

        Args:
            contact_data: List of contact points in the format
                         [[x1, y1], [x2, y2], [x3, y3]]
            grid_map: 2D numpy array representing the grid map
        """
        if not contact_data or len(contact_data) < 3:
            warnings.warn("Invalid contact data: insufficient points")
            return

        # Transform contact points to grid coordinates

        grid_point = self.coordinate_transform(contact_data[0], to_grid=True)

        # Use the first contact point as reference for object matching
        reference_point = grid_point

        # Find closest existing object
        closest_object_id = None
        min_distance = float('inf')

        for obj_id, obj_data in self.object_dict.items():
            if 'contour_equation' in obj_data and obj_data['contour_equation'] is not None:
                center = obj_data['contour_equation']['params']['center']
                distance = np.linalg.norm(np.array(contact_data[0]) - np.array(center))

                if distance < min_distance:
                    min_distance = distance
                    closest_object_id = obj_id

        # Check if close to existing object
        if min_distance < 0.01 and closest_object_id is not None:
            # Update existing object
            self._update_existing_object(closest_object_id, contact_data)
        else:
            # Create new object
            self._create_new_object(contact_data, grid_map)

    def _update_existing_object(self, object_id: str, contact_points: List[List[float]]) -> None:
        """
        Update an existing object with new contact points.

        Args:
            object_id: ID of the object to update
            contact_points: List of contact points in grid coordinates
        """
        if object_id in self.object_dict:
            # Add contact points to interaction pairs
            self.object_dict[object_id]['interaction_pairs'].extend(contact_points)
            # Update contact status
            self.object_dict[object_id]['contact_status'] = 'contact'

    def _create_new_object(self, contact_points: List[List[float]], grid_map: np.ndarray) -> None:
        """
        Create a new object based on contact points and grid map analysis.

        Args:
            contact_points: List of contact points in grid coordinates
            grid_map: 2D numpy array representing the grid map
        """
        # Generate new object ID
        object_count = len(self.object_dict)
        new_object_id = f"object{object_count}"

        # Extract region around the first contact point
        region_points = self._extract_region_points(self.coordinate_transform(contact_points[0], to_grid=True), grid_map)

        if len(region_points) < 3:
            # warnings.warn(f"Insufficient points around {reference_point} to determine shape")
            return

        # Determine shape and parameters
        reference_points = [self.coordinate_transform(i, to_grid=False) for i in region_points]
        shape_type, shape_params = self._determine_shape(reference_points)

        # Create new object entry
        self.object_dict[new_object_id] = {
            'material_property': [0.0, 0.0, 0.0],  # Default material properties
            'contour_equation': {
                'shape': shape_type,
                'params': shape_params
            },
            'interaction_pairs': contact_points.copy(),
            'contact_status': 'active'
        }

    def _extract_region_points(self, center_point: List[float], grid_map: np.ndarray, radius: int = 10) -> List[
        List[float]]:
        """
        Extract grid points with value 1 within a radius around the center point.

        Args:
            center_point: [x, y] center point in grid coordinates
            grid_map: 2D numpy array representing the grid map
            radius: Search radius in grid cells

        Returns:
            List of [x, y] coordinates of points with value 1
        """
        cx, cy = center_point
        height, width = grid_map.shape

        region_points = []

        # Define search boundaries
        x_min = max(0, cx - radius)
        x_max = min(width, cx + radius + 1)
        y_min = max(0, cy - radius)
        y_max = min(height, cy + radius + 1)

        # Extract points with value 1 in the region
        for x in range(x_min, x_max):
            for y in range(y_min, y_max):
                if grid_map[y, x] == 1:  # Note: grid_map is [y, x] indexed
                    region_points.append([x, y])

        return region_points

    def _determine_shape(self, points: List[List[float]]) -> Tuple[str, Dict[str, Any]]:
        """
        Determine the shape type (circle, triangle, quadrilateral) from a set of points.

        Args:
            points: List of [x, y] coordinates

        Returns:
            Tuple of (shape_type, shape_parameters)
        """
        points_array = np.array(points)

        # Try to fit a circle first
        try:
            center, radius = self._fit_circle(points_array)
            if radius > 0:
                return 'circle', {'center': center.tolist(), 'radius': float(radius)}
        except:
            pass

        # If circle fitting fails, try polygon shapes
        try:
            # Use convex hull to get boundary points
            hull = spatial.ConvexHull(points_array)
            hull_points = points_array[hull.vertices]

            if len(hull_points) == 3:
                return 'triangle', {'vertices': hull_points.tolist()}
            elif len(hull_points) == 4:
                return 'quadrilateral', {'vertices': hull_points.tolist()}
            else:
                # For complex shapes, return as polygon
                return 'polygon', {'vertices': hull_points.tolist()}

        except:
            # Fallback: use bounding box
            min_x, min_y = np.min(points_array, axis=0)
            max_x, max_y = np.max(points_array, axis=0)
            center = [(min_x + max_x) / 2, (min_y + max_y) / 2]
            return 'rectangle', {'center': center, 'width': max_x - min_x, 'height': max_y - min_y}

    def _fit_circle(self, points: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Fit a circle to a set of points using least squares method.

        Args:
            points: Nx2 numpy array of [x, y] coordinates

        Returns:
            Tuple of (center, radius)
        """
        # Center of mass as initial guess
        center = np.mean(points, axis=0)

        # Calculate distances from center
        distances = np.linalg.norm(points - center, axis=1)
        radius = np.mean(distances)

        return center, radius

    def get_object_info(self, object_id: str) -> Dict[str, Any]:
        """
        Get information for a specific object.

        Args:
            object_id: ID of the object

        Returns:
            Object information dictionary
        """
        return self.object_dict.get(object_id, {})

    def get_all_objects(self) -> Dict[str, Dict[str, Any]]:
        """
        Get the complete object dictionary.

        Returns:
            Complete object dictionary
        """
        return self.object_dict.copy()


    def process_tactile_data(self,
                             tactile_data: Dict[str, Any],
                             history_point_cloud: List[List[float]],
                             grid_map: np.ndarray,
                             object_dict: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[List[float]]]:
        """
        Process tactile data and update object dictionary and point cloud history.

        Args:
            tactile_data: Tactile perception data
            history_point_cloud: Historical point cloud data
            grid_map: Binary occupancy grid map
            object_dict: Object dictionary

        Returns:
            Updated object dictionary and point cloud history
        """
        # Create deep copies to avoid modifying inputs
        self.object_dict = copy.deepcopy(object_dict)
        updated_history_point_cloud = copy.deepcopy(history_point_cloud)

        # Initialize object counter if not exists
        if not any('object' in key for key in self.object_dict.keys()):
            object_counter = 0
        else:
            object_counter = max([int(key.replace('object', ''))
                                  for key in self.object_dict.keys()
                                  if key.startswith('object')], default=-1) + 1

        # Process contact data if available
        contact_data = tactile_data.get('contact_data', [])
        for contact_entry in contact_data:
            if len(contact_entry) < 2:
                continue

            contact_position = contact_entry[0]
            contact_information_i = contact_entry[1] if len(contact_entry) > 1 else []
            if contact_information_i:
                self.object_update(contact_information_i, grid_map)
            else:
                pass


        # Process approaching data
        approaching_data = tactile_data.get('approaching_data', [])
        for point in approaching_data:
            point_near_object = False

            # Check if point is near any existing object
            for obj_data in self.object_dict.values():
                contour_eq = obj_data.get('contour_equation', {})
                if self.is_point_in_contour(point, contour_eq):
                    point_near_object = True
                    break

            # Add to history if not near any object
            if not point_near_object:
                updated_history_point_cloud.append(point)

        # Update contact status for all objects
        contact_positions = [entry[0] for entry in contact_data if len(entry) > 0]

        for obj_id, obj_data in self.object_dict.items():
            contour_eq = obj_data.get('contour_equation', {})
            has_contact = False

            # Check if any contact position is near this object
            for contact_pos in contact_positions:
                if self.is_point_in_contour(contact_pos, contour_eq):
                    has_contact = True
                    break

            # Update contact status
            obj_data['contact_status'] = has_contact

        # Clean up history point cloud (remove duplicates and limit size)
        updated_history_point_cloud = self._clean_point_cloud(updated_history_point_cloud)

        return self.object_dict, updated_history_point_cloud

    def _clean_point_cloud(self, point_cloud: List[List[float]],
                           max_points: int = 1000) -> List[List[float]]:
        """
        Clean and deduplicate point cloud data.

        Args:
            point_cloud: Input point cloud
            max_points: Maximum number of points to keep

        Returns:
            Cleaned point cloud
        """
        if not point_cloud:
            return []

        # Remove duplicates using tolerance
        unique_points = []
        tolerance = self.contact_threshold / 2

        for point in point_cloud:
            is_duplicate = False
            for unique_point in unique_points:
                if (abs(point[0] - unique_point[0]) < tolerance and
                        abs(point[1] - unique_point[1]) < tolerance):
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_points.append(point)

        # Limit size
        if len(unique_points) > max_points:
            unique_points = unique_points[-max_points:]

        return unique_points

    def visualize_objects(self,
                          object_dict: Dict[str, Dict[str, Any]],
                          history_point_cloud: List[List[float]] = None,
                          title: str = "Object Recognition Results"):
        """
        Visualize objects and point cloud.

        Args:
            object_dict: Object dictionary to visualize
            history_point_cloud: Point cloud history to visualize
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plot workspace boundaries
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_xlabel('X Coordinate (m)')
        ax.set_ylabel('Y Coordinate (m)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Plot objects
        colors = plt.cm.tab10.colors
        for i, (obj_id, obj_data) in enumerate(object_dict.items()):
            color = colors[i % len(colors)]
            contour_eq = obj_data.get('contour_equation', {})
            shape = contour_eq.get('shape', '')
            params = contour_eq.get('params', {})

            if shape == 'circle':
                center = params.get('center', [0, 0])
                radius = params.get('radius', 0)
                circle = plt.Circle(center, radius, fill=False, color=color, linewidth=2)
                ax.add_patch(circle)
                ax.plot(center[0], center[1], 'o', color=color, markersize=4)

            elif shape in ['square', 'rectangle']:
                center = params.get('center', [0, 0])
                if 'side_length' in params:
                    side = params['side_length']
                    half_side = side / 2
                    x_min, x_max = center[0] - half_side, center[0] + half_side
                    y_min, y_max = center[1] - half_side, center[1] + half_side
                else:
                    width = params.get('width', 0)
                    height = params.get('height', 0)
                    half_width, half_height = width / 2, height / 2
                    x_min, x_max = center[0] - half_width, center[0] + half_width
                    y_min, y_max = center[1] - half_height, center[1] + half_height

                rect = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                     fill=False, color=color, linewidth=2)
                ax.add_patch(rect)
                ax.plot(center[0], center[1], 'o', color=color, markersize=4)

            elif shape == 'triangle':
                vertices = params.get('vertices', [])
                if len(vertices) >= 3:
                    triangle = plt.Polygon(vertices[:3], fill=False, color=color, linewidth=2)
                    ax.add_patch(triangle)
                    center = np.mean(vertices[:3], axis=0)
                    ax.plot(center[0], center[1], 'o', color=color, markersize=4)

            # Add object ID label
            if 'center' in locals():
                ax.text(center[0], center[1] + 0.01, obj_id,
                        fontsize=8, ha='center', color=color)

        # Plot history point cloud
        if history_point_cloud:
            points_array = np.array(history_point_cloud)
            if len(points_array) > 0:
                ax.scatter(points_array[:, 0], points_array[:, 1],
                           s=10, alpha=0.6, color='gray', label='History Points')

        ax.legend()
        plt.tight_layout()
        return fig, ax


# Example usage
if __name__ == "__main__":
    # Initialize configuration
    config = Config(
        work_space=[[0.30, 0.05], [0.85, 0.6]],
        grid_resolution=100,
        contact_threshold=0.005
    )

    # Initialize object recognition manager
    manager = ObjectRecognitionAndStorage(config)

    # Example grid map (binary occupancy)
    grid_map = np.zeros((100, 100))
    # Add some obstacles
    grid_map[30:50, 40:60] = 1  # Square obstacle
    grid_map[70:80, 20:40] = 1  # Rectangular obstacle

    # Example tactile data
    tactile_data = {
        'approaching_data': [
            [0.4, 0.3],
            [0.5, 0.4],
            [0.6, 0.5]
        ],
        'contact_data': [
            [[0.45, 0.35], [[0.45, 0.35], [0.1, 0.1], [5.0, 3.0]]],
            [[0.75, 0.3], [[0.75, 0.3], [0.2, -0.1], [7.0, 4.0]]]
        ]
    }

    # Initialize empty object dictionary and point cloud
    object_dict = {}
    history_point_cloud = []

    # Process tactile data
    updated_objects, updated_point_cloud = manager.process_tactile_data(
        tactile_data, history_point_cloud, grid_map, object_dict
    )

    print(f"Detected objects: {list(updated_objects.keys())}")
    print(f"Updated point cloud size: {len(updated_point_cloud)}")

    # Visualize results
    fig, ax = manager.visualize_objects(updated_objects, updated_point_cloud)
    plt.show()