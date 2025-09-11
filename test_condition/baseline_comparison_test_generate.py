import numpy as np
import os
import csv
import json
from itertools import product
import random


def generate_obstacle_coords(num_obj):
    x_min, x_max = 0.6, 0.9
    y_min, y_max = 0.1, 0.5
    num_points_x = 4
    num_points_y = 5

    x = np.linspace(x_min, x_max, num_points_x)
    y = np.linspace(y_min, y_max, num_points_y)
    X, Y = np.meshgrid(x, y)
    grid_coords = np.column_stack((X.ravel(), Y.ravel()))

    forbidden_points = np.array([[0.6, 0.1], [0.75, 0.35], [0.6, 0.55]])
    min_distance = 0.05

    distances = np.sqrt(
        (grid_coords[:, 0, np.newaxis] - forbidden_points[:, 0]) ** 2 +
        (grid_coords[:, 1, np.newaxis] - forbidden_points[:, 1]) ** 2
    )


    valid_mask = np.all(distances >= min_distance, axis=1)
    valid_coords = grid_coords[valid_mask]


    if len(valid_coords) < num_obj:
        raise ValueError(f" {num_obj} points are needed，only {len(valid_coords)} points are available.")


    selected_indices = np.random.choice(valid_coords.shape[0], size=num_obj, replace=False)
    return valid_coords[selected_indices].tolist()

if __name__ == "__main__":
    test_data = []
    num_obstacles_options = [1, 2, 3, 4]
    fixed_probability_options = [0.2]
    target_points = [[0.75, 0.35]]

    for num_obstacles, fixed_prob, target_squeue in product([0, 1, 2, 3], [0], [0]):
        success_count = 0
        attempt_count = 0
        max_attempts = 1000

        while success_count < 200 and attempt_count < max_attempts:
            try:
                coords = generate_obstacle_coords(num_obstacles_options[num_obstacles])

                suffix = "obstacle" if num_obstacles_options[num_obstacles] == 1 else "obstacles"
                test_condition = f"{num_obstacles_options[num_obstacles]}_{suffix}_{int(fixed_probability_options[fixed_prob] * 100)}%"
                test_environments = []
                for coord in coords:
                    fixed_base = 1 if random.random() < fixed_probability_options[fixed_prob]else 0
                    coord.append(fixed_base)
                    test_environments.append(coord)
                test_data.append({
                    "test_condition": test_condition,
                    "num_obstacles": num_obstacles_options[num_obstacles],
                    "fixed_probability": fixed_probability_options[fixed_prob],
                     "test_environments": json.dumps(test_environments),
                    "target_points": target_points[: target_squeue+1],
                })
                success_count += 1
            except ValueError as e:
                print(f"retrying: {str(e)}")
                attempt_count += 1
                continue

    file_path = '../test_condition/baseline_comparison_test_conditions.csv'
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['test_condition', 'num_obstacles',
                                                     'fixed_probability',"test_environments", "target_points"])
        writer.writeheader()
        writer.writerows(test_data)

    print("Baseline comparison tests has been generated in .test_condition/baseline_comparison_test_conditions.csv")