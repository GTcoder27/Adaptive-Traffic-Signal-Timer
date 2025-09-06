# Training Configuration and Utilities for Traffic RL System
# This file contains configuration classes and training utilities

import json
import numpy as np
from typing import Dict, List, Tuple
import os

# Handle matplotlib backend issues
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    print("Matplotlib not available. Plotting features disabled.")
    MATPLOTLIB_AVAILABLE = False

class TrafficRLConfig:
    """Configuration class for Traffic RL training"""
    
    def __init__(self):
        # Network parameters
        self.state_size = 17  # Updated to match the state vector size
        self.action_size = 4  # Four possible signal directions
        self.hidden_size = 128
        
        # Training parameters
        self.learning_rate = 0.001
        self.batch_size = 32
        self.memory_size = 10000
        self.target_update_freq = 100
        
        # Exploration parameters
        self.epsilon_start = 1.0
        self.epsilon_end = 0.01
        self.epsilon_decay = 0.995
        
        # Reward parameters
        self.reward_vehicle_crossed = 5.0
        self.reward_queue_reduction = 10.0
        self.penalty_long_queue = 2.0
        self.penalty_queue_variance = 0.5
        self.max_queue_threshold = 20
        
        # Traffic simulation parameters
        self.default_green = 20
        self.default_yellow = 5
        self.default_red = 150
        self.min_green = 10
        self.max_green = 60
        
        # Training episodes
        self.episodes = 1000
        self.episode_length = 300  # seconds
        
        # Saving parameters
        self.save_frequency = 100
        self.model_save_path = "models/"
        self.log_save_path = "logs/"
        
    def save_config(self, filepath: str):
        """Save configuration to JSON file"""
        config_dict = {k: v for k, v in self.__dict__.items() 
                      if not k.startswith('_')}
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=4)
    
    @classmethod
    def load_config(cls, filepath: str):
        """Load configuration from JSON file"""
        config = cls()
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        for key, value in config_dict.items():
            setattr(config, key, value)
        
        return config

class TrainingLogger:
    """Logger for training metrics and visualization"""
    
    def __init__(self, log_dir: str = "logs/"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.total_vehicles_passed = []
        self.average_waiting_times = []
        self.queue_lengths = []
        self.exploration_rates = []
        
    def log_episode(self, episode: int, reward: float, vehicles_passed: int, 
                   avg_waiting_time: float, max_queue_length: int, epsilon: float):
        """Log metrics for an episode"""
        self.episode_rewards.append(reward)
        self.total_vehicles_passed.append(vehicles_passed)
        self.average_waiting_times.append(avg_waiting_time)
        self.queue_lengths.append(max_queue_length)
        self.exploration_rates.append(epsilon)
        
        # Print progress
        if episode % 50 == 0:
            print(f"Episode {episode}: Reward={reward:.2f}, "
                  f"Vehicles={vehicles_passed}, Avg Wait={avg_waiting_time:.2f}, "
                  f"Max Queue={max_queue_length}, Epsilon={epsilon:.3f}")
    
    def plot_training_progress(self, save_path: str = None):
        """Plot training progress charts"""
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available. Cannot plot training progress.")
            print("Install matplotlib with: pip install matplotlib")
            return
        
        try:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Traffic RL Training Progress', fontsize=16)
            
            episodes = range(len(self.episode_rewards))
            
            # Reward plot
            axes[0, 0].plot(episodes, self.episode_rewards)
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Total Reward')
            axes[0, 0].grid(True)
            
            # Vehicles passed plot
            axes[0, 1].plot(episodes, self.total_vehicles_passed, 'g-')
            axes[0, 1].set_title('Vehicles Passed per Episode')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Total Vehicles')
            axes[0, 1].grid(True)
            
            # Average waiting time plot
            axes[0, 2].plot(episodes, self.average_waiting_times, 'r-')
            axes[0, 2].set_title('Average Waiting Time')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Avg Wait Time (steps)')
            axes[0, 2].grid(True)
            
            # Queue length plot
            axes[1, 0].plot(episodes, self.queue_lengths, 'm-')
            axes[1, 0].set_title('Maximum Queue Length')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Max Queue Length')
            axes[1, 0].grid(True)
            
            # Exploration rate plot
            axes[1, 1].plot(episodes, self.exploration_rates, 'c-')
            axes[1, 1].set_title('Exploration Rate (Epsilon)')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Epsilon')
            axes[1, 1].grid(True)
            
            # Moving average reward
            if len(self.episode_rewards) > 10:
                window = min(50, len(self.episode_rewards) // 4)
                moving_avg = np.convolve(self.episode_rewards, 
                                       np.ones(window)/window, mode='valid')
                axes[1, 2].plot(episodes[:len(moving_avg)], moving_avg, 'orange')
                axes[1, 2].set_title(f'Moving Average Reward (window={window})')
                axes[1, 2].set_xlabel('Episode')
                axes[1, 2].set_ylabel('Moving Avg Reward')
                axes[1, 2].grid(True)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Training progress plot saved to: {save_path}")
            else:
                # Don't show the plot, just save to default location
                default_path = os.path.join(self.log_dir, "training_progress.png")
                plt.savefig(default_path, dpi=300, bbox_inches='tight')
                print(f"Training progress plot saved to: {default_path}")
            
            plt.close(fig)  # Close figure to free memory
            
        except Exception as e:
            print(f"Error creating plot: {e}")
            print("Saving data to text files instead...")
            self._save_data_as_text()
    
    def _save_data_as_text(self):
        """Save training data as text files when plotting fails"""
        try:
            data_dir = os.path.join(self.log_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            
            # Save each metric to separate files
            with open(os.path.join(data_dir, "episode_rewards.txt"), 'w') as f:
                f.write("Episode,Reward\n")
                for i, reward in enumerate(self.episode_rewards):
                    f.write(f"{i},{reward}\n")
            
            with open(os.path.join(data_dir, "vehicles_passed.txt"), 'w') as f:
                f.write("Episode,Vehicles\n")
                for i, vehicles in enumerate(self.total_vehicles_passed):
                    f.write(f"{i},{vehicles}\n")
            
            with open(os.path.join(data_dir, "waiting_times.txt"), 'w') as f:
                f.write("Episode,AvgWaitTime\n")
                for i, wait_time in enumerate(self.average_waiting_times):
                    f.write(f"{i},{wait_time}\n")
            
            print(f"Training data saved to text files in: {data_dir}")
            
        except Exception as e:
            print(f"Error saving data as text: {e}")
    
    def print_summary_statistics(self):
        """Print summary statistics instead of plotting when matplotlib unavailable"""
        if not self.episode_rewards:
            print("No training data available yet.")
            return
        
        print("\n" + "="*50)
        print("TRAINING SUMMARY STATISTICS")
        print("="*50)
        
        # Reward statistics
        rewards = np.array(self.episode_rewards)
        print(f"Reward Statistics:")
        print(f"  Mean: {rewards.mean():.2f}")
        print(f"  Std:  {rewards.std():.2f}")
        print(f"  Min:  {rewards.min():.2f}")
        print(f"  Max:  {rewards.max():.2f}")
        
        # Vehicle statistics
        if self.total_vehicles_passed:
            vehicles = np.array(self.total_vehicles_passed)
            print(f"\nVehicle Throughput:")
            print(f"  Mean: {vehicles.mean():.1f}")
            print(f"  Std:  {vehicles.std():.1f}")
            print(f"  Min:  {vehicles.min()}")
            print(f"  Max:  {vehicles.max()}")
        
        # Waiting time statistics
        if self.average_waiting_times:
            wait_times = np.array(self.average_waiting_times)
            print(f"\nAverage Waiting Time:")
            print(f"  Mean: {wait_times.mean():.2f}")
            print(f"  Std:  {wait_times.std():.2f}")
            print(f"  Min:  {wait_times.min():.2f}")
            print(f"  Max:  {wait_times.max():.2f}")
        
        # Progress indicators
        if len(self.episode_rewards) >= 10:
            first_10 = np.array(self.episode_rewards[:10])
            last_10 = np.array(self.episode_rewards[-10:])
            improvement = last_10.mean() - first_10.mean()
            print(f"\nLearning Progress:")
            print(f"  First 10 episodes avg reward: {first_10.mean():.2f}")
            print(f"  Last 10 episodes avg reward:  {last_10.mean():.2f}")
            print(f"  Improvement: {improvement:+.2f}")
        
        print("="*50)
        """Save training logs to file"""
        logs = {
            'episode_rewards': self.episode_rewards,
            'total_vehicles_passed': self.total_vehicles_passed,
            'average_waiting_times': self.average_waiting_times,
            'queue_lengths': self.queue_lengths,
            'exploration_rates': self.exploration_rates
        }
        
        with open(filepath, 'w') as f:
            json.dump(logs, f, indent=4)

class TrafficMetrics:
    """Class to calculate various traffic efficiency metrics"""
    
    @staticmethod
    def calculate_throughput(vehicles_crossed: Dict[str, int], time_elapsed: int) -> float:
        """Calculate vehicle throughput (vehicles per minute)"""
        total_vehicles = sum(vehicles_crossed.values())
        return (total_vehicles / time_elapsed) * 60 if time_elapsed > 0 else 0
    
    @staticmethod
    def calculate_average_waiting_time(vehicles: Dict) -> float:
        """Calculate average waiting time across all vehicles"""
        total_wait_time = 0
        total_vehicles = 0
        
        for direction in vehicles:
            if direction == 'crossed':
                continue
            for lane in range(3):
                for vehicle in vehicles[direction][lane]:
                    if hasattr(vehicle, 'wait_time'):
                        total_wait_time += vehicle.wait_time
                        total_vehicles += 1
        
        return total_wait_time / total_vehicles if total_vehicles > 0 else 0
    
    @staticmethod
    def calculate_queue_lengths(vehicles: Dict) -> Dict[str, int]:
        """Calculate queue lengths for each direction"""
        queue_lengths = {}
        
        for direction in vehicles:
            if direction == 'crossed':
                continue
            queue_length = 0
            for lane in range(3):
                queue_length += sum(1 for vehicle in vehicles[direction][lane] 
                                  if vehicle.crossed == 0)
            queue_lengths[direction] = queue_length
        
        return queue_lengths
    
    @staticmethod
    def calculate_fuel_consumption(vehicles: Dict, fuel_rates: Dict[str, float] = None) -> float:
        """Estimate fuel consumption based on waiting times"""
        if fuel_rates is None:
            # Fuel consumption rates (L/hour) while idling
            fuel_rates = {
                'car': 2.0,
                'bus': 8.0,
                'truck': 10.0,
                'rickshaw': 1.5,
                'bike': 0.8
            }
        
        total_fuel = 0
        
        for direction in vehicles:
            if direction == 'crossed':
                continue
            for lane in range(3):
                for vehicle in vehicles[direction][lane]:
                    if hasattr(vehicle, 'wait_time') and hasattr(vehicle, 'vehicleClass'):
                        wait_hours = vehicle.wait_time / 3600  # Convert to hours
                        fuel_rate = fuel_rates.get(vehicle.vehicleClass, 2.0)
                        total_fuel += wait_hours * fuel_rate
        
        return total_fuel

# Utility functions for analysis
def compare_algorithms(traditional_logs: str, rl_logs: str):
    """Compare traditional vs RL algorithm performance"""
    
    # Load logs (this would need to be implemented based on your log format)
    # For now, this is a template showing what metrics to compare
    
    metrics = [
        'Average Throughput',
        'Average Waiting Time',
        'Total Fuel Consumption',
        'Queue Length Variance'
    ]
    
    print("Performance Comparison: Traditional vs RL")
    print("=" * 50)
    
    # This would contain actual comparison logic
    print("Metric                    | Traditional | RL      | Improvement")
    print("-" * 60)
    # Add actual comparison data here
    
def analyze_traffic_patterns(vehicles_data: Dict, time_periods: List[Tuple[int, int]]):
    """Analyze traffic patterns during different time periods"""
    
    for start_time, end_time in time_periods:
        print(f"\nTraffic Analysis: {start_time}-{end_time} seconds")
        print("-" * 40)
        
        # Calculate metrics for this time period
        # This would analyze vehicle generation, crossing patterns, etc.
        pass

# Example usage and testing
if __name__ == "__main__":
    # Create and save default configuration
    config = TrafficRLConfig()
    config.save_config("config/default_config.json")
    
    # Test logger
    logger = TrainingLogger()
    
    # Simulate some training data for testing
    print("Generating test training data...")
    for i in range(100):
        reward = np.random.normal(100 - i * 0.5, 20)
        vehicles = np.random.randint(50, 150)
        wait_time = np.random.normal(30, 10)
        queue_length = np.random.randint(5, 25)
        epsilon = max(0.01, 1.0 - i * 0.01)
        
        logger.log_episode(i, reward, vehicles, wait_time, queue_length, epsilon)
    
    # Try to plot results, with fallback to text summary
    if MATPLOTLIB_AVAILABLE:
        logger.plot_training_progress("test_training_progress.png")
    else:
        print("\nMatplotlib not available. Showing summary statistics instead:")
        logger.print_summary_statistics()
        logger._save_data_as_text()
    
    print("\nConfiguration and logging system ready!")
    print("Run 'python traffic_rl_system.py' to start RL training.")