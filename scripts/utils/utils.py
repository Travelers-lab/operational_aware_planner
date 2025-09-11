import csv
import os
import time
from typing import Dict, Any
from datetime import datetime
from os.path import dirname, join, abspath


def record_test_result(result: Dict[str, Any], csv_file: str = "../assets.experiment_results.csv"):
    """
    Record test results to a CSV file. Appends results to existing file or creates new one.

    Args:
        result: Dictionary containing test results with keys:
                - test_id: identifier for the test
                - planning_success: boolean indicating planning success
                - task_condition: string describing test conditions
        csv_file: Path to the CSV file for storing results
    """
    # Check if file exists to determine if header needs to be written
    file_exists = os.path.isfile(csv_file)

    with open(csv_file, 'a', newline='', encoding='utf-8') as file:
        fieldnames = ['test_id', 'planning_success', 'task_condition']
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        # Write header if file doesn't exist
        if not file_exists:
            writer.writeheader()

        # Write the result row
        writer.writerow(result)

    print(f"Result recorded: {result}")

def write_data_to_csv(test_condition, planner, evaluate_metrics):
    file_path = join(dirname(dirname(abspath(__file__))), f'data/baseline_comparison_{planner}.csv')
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'a', newline='') as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["test_condition", "planner",  'mission_success'])
        writer.writerow([str(test_condition), planner, str(evaluate_metrics['mission_success'])])

def check_time_difference(start_time):

    current_time = time.time()
    if isinstance(start_time, datetime):
        start_time = start_time.timestamp()
    time_diff = current_time - start_time

    return time_diff <= 180