import numpy as np
import pybullet as p
import pybullet_data as pd
import time
import json
import csv
from os.path import join, dirname, abspath
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import random
from dataclasses import dataclass

from test_condition.stress_test_generation import fixed_prob
from .utils.utils import record_test_result

from robot_environment.robot_environment import Robot
from sampling_based_planning_framework.interactive_planning_pipeline import IntegratedMotionPlanningPipeline
from sampling_based_planning_framework.complaint_controller.impedance_controller import TwoDImpedanceController


@dataclass
class TestResult:
    """Data class to store test results"""
    test_id: str
    planning_success: bool
    execution_success: bool
    planning_time: float
    path_length: int
    path_cost: float
    start_position: List[float]
    target_position: List[float]
    obstacles_count: int
    final_error: float


class RobotPlanningTester:
    """
    A class for testing robot motion planning algorithms using PyBullet.

    This class provides functionality to:
    - Load robot simulation environment
    - Generate test tasks
    - Initialize key variables
    - Execute test tasks
    - Save simulation results
    """

    def __init__(self,config):
        """
        Initialize the robot planning tester.

        Args:
            results_dir: Directory to save test results
            workspace_bounds: Workspace boundaries [[x_min, y_min], [x_max, y_max]]
            grid_resolution: Resolution for grid mapping
        """
        self.config = config
        self.assets_path = join(dirname(dirname(abspath(__file__))), "assets")
        self.results_dir = Path(self.assets_path)
        self.results_dir.mkdir(exist_ok=True)
        self.teme_step = 1/200.0
        self.workspace_bounds = config.perception_config.workspace_bounds
        self.robot_env = None
        self.planning_pipeline = None
        self.impedance_controller = None

        self.client1 = None
        self.client2 = None

        # Initialize key variables
        self.objects_dict = {}
        self.history_point_cloud = []
        self.grid_map = np.zeros((100, 100))
        self.test_results = []

    def run_test(self, test_id, test_environments, fix_prob, target_point)-> Dict[str, Any]:
        """
        Running simulation tests.
        :return:
        """
        self.load_environment(test_environments)
        self.init_planning_component()
        motion_mission = self.create_motion_mission(target_point)
        should_execute = True
        motion_success = 0
        while should_execute:
            planning_results = self.plan_motion(motion_mission)
            # Evaluate planning result
            should_execute = self.evaluate_planning_result(planning_results, motion_mission)

            if should_execute and planning_results.get('planned_path'):
                # Execute planned motion
                should_execute = self.execute_planned_motion(
                    planning_results['planned_path']
                )
            if should_execute == False:
                motion_success = 1

            motion_mission = self.create_motion_mission(target_point)
        p.disconnect(self.client1)
        test_result = {"test_id":test_id,
                       "planning_success": motion_success,
                       "task_condition": f"object_num_{len(test_environments)}_fix_prob_{fix_prob}"}
        # self.test_results.append(test_result)

        return test_result


    def load_environment(self, test_environments) -> None:
        """
        Load the robot simulation environment with obstacles.
        """
        print("Loading robot environment...")
        self.client1 = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pd.getDataPath())
        p.setPhysicsEngineParameter(numSolverIterations=50)
        p.setGravity(0, 0, -9.8, physicsClientId=self.client1)
        p.setTimeStep(self.teme_step)

        # Initialize robot environment
        self.robot_env = Robot(p, self.config.simulation_test_config.robot_urdf_path, self.client1)

        # Load environment with obstacles
        self.robot_env.load_environment(test_environments)

    def init_planning_component(self):
        """
           Initialize pipeline component for motion planning.
        """
        self.planning_pipeline = IntegratedMotionPlanningPipeline(config=self.config,
                                                                  sensor_transform_matrix=self.robot_env.transformMatrix(self.config.perception_config.body_link),
                                                                  robots=self.robot_env.robot,
                                                                  objectsId=self.robot_env.object)
        self.impedance_controller = TwoDImpedanceController()
        self.impedance_controller.initialize_position_control(self.config.motion_planning_config.position_K)

    def _generate_obstacle_positions(self,
                                     count: int,
                                     min_distance: float) -> List[List[float]]:
        """
        Generate random obstacle positions within workspace.

        Args:
            count: Number of obstacles to generate
            min_distance: Minimum distance between obstacles

        Returns:
            List of obstacle positions [x, y, z]
        """
        positions = []
        attempts = 0
        max_attempts = 100

        while len(positions) < count and attempts < max_attempts:
            # Generate random position within workspace
            x = random.uniform(0.6, 0.8)
            y = random.uniform(0.2, 0.5)
            z = 0.0  # Assuming obstacles are on table surface

            new_pos = [x, y, z]

            # Check minimum distance from existing obstacles
            valid_position = True
            for existing_pos in positions:
                distance = np.sqrt((new_pos[0] - existing_pos[0]) ** 2 +
                                   (new_pos[1] - existing_pos[1]) ** 2)
                if distance < min_distance:
                    valid_position = False
                    break

            if valid_position:
                positions.append(new_pos)

            attempts += 1

        return positions

    def generate_test_task(self) -> List[float]:
        """
        Generate a random target point within the workspace.

        Returns:
            Target position in workspace coordinates [x, y, z]
        """
        x = random.uniform(self.workspace_bounds[0][0], self.workspace_bounds[1][0])
        y = random.uniform(self.workspace_bounds[0][1], self.workspace_bounds[1][1])
        x= 0.7
        y = 0.4

        return [x, y]

    def get_robot_state(self) -> Dict[str, List[float]]:
        """
        Get the current robot effector state.

        Returns:
            Dictionary containing position and velocity
        """
        if self.robot_env is None:
            raise RuntimeError("Robot environment not loaded")

        return self.robot_env.get_effector_states()

    def create_motion_mission(self, target_position: List[float]) -> Dict[str, Any]:
        """
        Create a motion mission dictionary from target position.

        Args:
            target_position: Target position in workspace coordinates

        Returns:
            Motion mission dictionary
        """
        robot_state = self.get_robot_state()
        current_pos = list(robot_state["pos"][:2])  # Use only x, y coordinates

        motion_mission = {
            'start_position': current_pos,
            'target_position': target_position,
            'mission_type': 'navigation',
            'constraints': {
                'max_velocity': 2.0,
                'max_acceleration': 5.0,
                'timeout': 30.0
            }
        }

        return motion_mission

    def plan_motion(self, motion_mission: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute motion planning pipeline.

        Args:
            motion_mission: Motion mission specification

        Returns:
            Planning results dictionary
        """
        if self.planning_pipeline is None:
            self.planning_pipeline = IntegratedMotionPlanningPipeline(config=self.config,
                                                                  sensor_transform_matrix=self.robot_env.transformMatrix(self.config.perception_config.body_link),
                                                                  robots=self.robot_env.robot,
                                                                  objectsId=self.robot_env.object)

        # Run planning pipeline
        results, self.grid_map = self.planning_pipeline.run_full_pipeline(
            motion_mission=motion_mission
        )

        return results

    def evaluate_planning_result(self,
                                 results: Dict[str, Any],
                                 motion_mission: Dict[str, Any]) -> bool:
        """
        Evaluate planning results and decide whether to execute.

        Args:
            results: Planning results
            motion_mission: Motion mission

        Returns:
            True if planning is successful and should be executed
        """
        if not results.get('planning_success', False):
            print("Planning failed - stopping execution")
            return False

        # Check if start and target are too close
        start_pos = motion_mission['start_position']
        target_pos = motion_mission['target_position']
        distance = np.sqrt((target_pos[0] - start_pos[0]) ** 2 +
                           (target_pos[1] - start_pos[1]) ** 2)

        if distance < 2:  # Less than 2 grid cells
            print("Start and target are too close - planning successful")
            return False

        return True

    def execute_planned_motion(self,
                               planned_path: List[List[float]],
                               max_points: int = 50) -> bool:
        """
        Execute the planned motion using impedance control.

        Args:
            planned_path: Planned path in grid coordinates
            max_points: Maximum number of trajectory points to execute

        Returns:
            True if execution was successful
        """
        if self.impedance_controller is None:
            self.impedance_controller = TwoDImpedanceController()
            self.impedance_controller.initialize_position_control(K=[100.0, 100.0])

        should_execute = True

        for i, target_point in enumerate(planned_path[:max_points]):
            # Get current robot state
            robot_state = self.get_robot_state()
            current_pos = robot_state["pos"][:2]  # Use only x, y

            # Compute control force
            force = self.impedance_controller.compute_force(current_pos, target_point)

            # Apply control force
            self.robot_env.torque_control_step(force)

            self.planning_pipeline.run_perception_pipeline()

            # Small delay for simulation stability
            p.stepSimulation(physicsClientId=self.client1)
            time.sleep(self.teme_step)

            # Check if we're close to target
            if i == max_points - 1:
                final_error = np.sqrt((current_pos[0] - target_point[0]) ** 2 +
                                      (current_pos[1] - target_point[1]) ** 2)
                if final_error <= 0.01:  # 5mm error threshold
                    should_execute = False
                    print("Movement task completed successfully！")

        # except Exception as e:
        #     print(f"Error during motion execution: {e}")
        #     should_execute = False

        return should_execute

    def _save_test_result(self, test_result: TestResult) -> None:
        """
        Save individual test result to file.

        Args:
            test_result: Test result to save
        """
        result_file = self.results_dir / f"{test_result.test_id}.json"

        result_dict = {
            'test_id': test_result.test_id,
            'planning_success': test_result.planning_success,
            'planning_time': test_result.planning_time,
            'path_length': test_result.path_length,
        }

        with open(result_file, 'w') as f:
            json.dump(result_dict, f, indent=2)

    def run_test_suite(self, test_file, result_file) -> None:
        """
        Run a suite of tests.

        Args:
            num_tests: Number of tests to run
        """
        task_num = 0
        with open(test_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                test_environments = json.loads(row['test_environments'])
                fix_prob = float(row["fixed_prob"])
                target_points = [0.75, 0.35]
                task_num += 1
                test_results = self.run_test(test_id=task_num,
                              test_environments=test_environments,
                              target_point=target_points,
                              fix_prob=fix_prob)
                record_test_result(test_results, result_file)
        return

    def run_comparison_suite(self, test_file, result_file, writer) -> None:
        """
        Run a suite of tests.

        Args:
            num_tests: Number of tests to run
        """
        task_num = 0
        with open(test_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                test_environments = json.loads(row['test_environments'])
                fix_prob = float(row['fixed_probability'])
                target_points = [0.75, 0.35]
                task_num += 1
                test_results = self.run_test(test_id=task_num,
                              test_environments=test_environments,
                              target_point=target_points,
                              fix_prob=fix_prob)
                writer(row['test_condition'], 'operational_aware_based', test_results["planning_success"])
        return


    def _generate_summary_report(self) -> None:
        """
        Generate a summary report of all test results.
        """
        if not self.test_results:
            return

        summary = {
            'total_tests': len(self.test_results),
            'planning_success_rate': sum(1 for r in self.test_results if r.planning_success) / len(self.test_results),
            'execution_success_rate': sum(1 for r in self.test_results if r.execution_success) / len(self.test_results),
            'avg_planning_time': np.mean([r.planning_time for r in self.test_results]),
            'avg_execution_time': np.mean([r.execution_time for r in self.test_results]),
            'avg_final_error': np.mean([r.final_error for r in self.test_results]),
            'test_results': [r.__dict__ for r in self.test_results]
        }

        summary_file = self.results_dir / "test_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Summary report saved to {summary_file}")

    def cleanup(self) -> None:
        """
        Clean up resources and close simulation.
        """
        if self.robot_env:
            self.robot_env.close()
        print("Simulation cleanup completed")


# Example usage
if __name__ == "__main__":
    # Initialize tester
    tester = RobotPlanningTester(results_dir="test_results")

    try:
        # Load environment (replace with actual URDF paths)
        tester.load_environment(
            robot_urdf_path="path/to/robot.urdf",
            table_urdf_path="path/to/table.urdf",
            obstacle_count=3
        )

        # Run test suite
        tester.run_test_suite(num_tests=5)

    except Exception as e:
        print(f"Error during testing: {e}")

    finally:
        # Cleanup
        tester.cleanup()

