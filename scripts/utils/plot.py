import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re


def visualize_experiment_results(csv_file: str = "experiment_results.csv",
                                 output_image: str = "success_rate_analysis.png"):
    """
    Visualize experiment results with bar chart showing success rates.

    Args:
        csv_file: Path to the CSV file containing experiment results
        output_image: Path to save the output visualization image
    """
    # Read data from CSV
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: File {csv_file} not found.")
        return

    # Extract obstacle number and fix probability from task_condition
    df['obstacle_num'] = df['task_condition'].apply(
        lambda x: int(re.search(r'object_num_(\d+)', x).group(1)) if re.search(r'object_num_(\d+)', x) else 0
    )

    df['fix_prob'] = df['task_condition'].apply(
        lambda x: float(re.search(r'fix_prob_([\d.]+)', x).group(1)) if re.search(r'fix_prob_([\d.]+)', x) else 0.0
    )

    # Calculate success rates for each condition
    success_rates = df.groupby(['obstacle_num', 'fix_prob'])['planning_success'].mean().reset_index()

    # Pivot table for plotting
    pivot_table = success_rates.pivot(index='obstacle_num', columns='fix_prob', values='planning_success')

    # Create figure with specified size
    plt.figure(figsize=(3.7, 2.7))

    # Get unique fix_prob values and obstacle numbers
    fix_probs = sorted(df['fix_prob'].unique())
    obstacle_nums = sorted(df['obstacle_num'].unique())

    # Set bar width and positions
    bar_width = 0.8 / len(fix_probs)
    x_positions = np.arange(len(obstacle_nums))

    # Create bars for each fix_prob
    colors = plt.cm.Set3(np.linspace(0, 1, len(fix_probs)))

    for i, fix_prob in enumerate(fix_probs):
        success_data = []
        for obstacle_num in obstacle_nums:
            mask = (success_rates['obstacle_num'] == obstacle_num) & (success_rates['fix_prob'] == fix_prob)
            if mask.any():
                success_data.append(success_rates.loc[mask, 'planning_success'].values[0])
            else:
                success_data.append(0)

        plt.bar(x_positions + i * bar_width - (len(fix_probs) - 1) * bar_width / 2,
                success_data,
                width=bar_width,
                label=f'fix_prob={fix_prob}',
                color=colors[i],
                alpha=0.8)

    # Customize plot
    plt.xlabel('Number of Obstacles')
    plt.ylabel('Success Rate')
    plt.title('Planning Success Rate by Obstacle Number and Fix Probability')
    plt.xticks(x_positions, obstacle_nums)
    plt.ylim(0, 1.05)
    plt.legend(title='Fix Probability', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Add grid for better readability
    plt.grid(True, alpha=0.3, axis='y')

    # Adjust layout to prevent legend cutoff
    plt.tight_layout()

    # Save figure
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Visualization saved as {output_image}")


# Additional function to show summary statistics
def show_summary_statistics(csv_file: str = "experiment_results.csv"):
    """
    Display summary statistics of experiment results.

    Args:
        csv_file: Path to the CSV file containing experiment results
    """
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: File {csv_file} not found.")
        return

    # Extract parameters
    df['obstacle_num'] = df['task_condition'].apply(
        lambda x: int(re.search(r'object_num_(\d+)', x).group(1)) if re.search(r'object_num_(\d+)', x) else 0
    )
    df['fix_prob'] = df['task_condition'].apply(
        lambda x: float(re.search(r'fix_prob_([\d.]+)', x).group(1)) if re.search(r'fix_prob_([\d.]+)', x) else 0.0
    )

    # Overall success rate
    overall_success = df['planning_success'].mean()
    print(f"Overall Success Rate: {overall_success:.3f}")

    # Success rate by obstacle number
    print("\nSuccess Rate by Obstacle Number:")
    for obstacle_num in sorted(df['obstacle_num'].unique()):
        subset = df[df['obstacle_num'] == obstacle_num]
        success_rate = subset['planning_success'].mean()
        count = len(subset)
        print(f"  Obstacles {obstacle_num}: {success_rate:.3f} ({count} tests)")

    # Success rate by fix probability
    print("\nSuccess Rate by Fix Probability:")
    for fix_prob in sorted(df['fix_prob'].unique()):
        subset = df[df['fix_prob'] == fix_prob]
        success_rate = subset['planning_success'].mean()
        count = len(subset)
        print(f"  Fix Prob {fix_prob}: {success_rate:.3f} ({count} tests)")


# Example usage
if __name__ == "__main__":
    # Visualize results
    visualize_experiment_results("experiment_results.csv", "success_analysis.png")

    # Show statistics
    show_summary_statistics("experiment_results.csv")