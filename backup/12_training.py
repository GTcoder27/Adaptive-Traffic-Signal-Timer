# Enhanced Traffic RL System - Vehicle Count Priority Based
# Updates: Better vehicle counting, priority-based signal control, improved reward system

import random
import math
import time
import threading
import numpy as np
import collections
from typing import List, Tuple, Dict
import os

# RL imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from collections import deque
    RL_AVAILABLE = True
    print("✅ PyTorch available - RL training enabled")
except ImportError:
    print("❌ PyTorch not available. Install with: pip install torch")
    RL_AVAILABLE = False

# Configuration
SIMULATION_TIME = 300  # seconds
EPISODE_LENGTH = 60    # seconds per episode
NUM_EPISODES = 50      # number of training episodes

# Default signal parameters
defaultRed = 150
defaultYellow = 5
defaultGreen = 20
defaultMinimum = 10
defaultMaximum = 60

# Global variables
signals = []
noOfSignals = 4
timeElapsed = 0
currentGreen = 0
nextGreen = 1
currentYellow = 0

# Vehicle timing
carTime = 2
bikeTime = 1
rickshawTime = 2.25 
busTime = 2.5
truckTime = 2.5

# Enhanced vehicle tracking with wait times
vehicles = {'right': {'queue': [], 'crossed': 0, 'total_wait_time': 0}, 
           'down': {'queue': [], 'crossed': 0, 'total_wait_time': 0}, 
           'left': {'queue': [], 'crossed': 0, 'total_wait_time': 0}, 
           'up': {'queue': [], 'crossed': 0, 'total_wait_time': 0}}

vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Vehicle processing times for different types
vehicleProcessTime = {'car': 2, 'bus': 3, 'truck': 3, 'rickshaw': 2, 'bike': 1}

class SimpleVehicle:
    """Enhanced vehicle class with better tracking"""
    def __init__(self, vehicle_type, direction):
        self.vehicleClass = vehicle_type
        self.direction = direction
        self.crossed = 0
        self.wait_time = 0
        self.arrival_time = timeElapsed
        self.process_time = vehicleProcessTime.get(vehicle_type, 2)
        
    def update_wait_time(self):
        """Update wait time for this vehicle"""
        if self.crossed == 0:
            self.wait_time = timeElapsed - self.arrival_time

class DQNNetwork(nn.Module):
    """Enhanced Deep Q-Network for traffic signal control"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc4 = nn.Linear(hidden_size // 2, action_size)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class TrafficRLAgent:
    """Enhanced RL Agent with Vehicle Count Priority Logic"""
    
    def __init__(self, state_size: int = 20, action_size: int = 4):  # Increased state size
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=5000)  # Increased memory
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 64  # Increased batch size
        
        # Performance tracking
        self.total_reward = 0
        self.episode_rewards = []
        self.vehicles_processed = 0
        self.current_episode_crossed = 0
        self.priority_decisions = 0  # Track priority-based decisions
        self.correct_priorities = 0  # Track correct priority decisions
        
        if RL_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.q_network = DQNNetwork(state_size, action_size).to(self.device)
            self.target_network = DQNNetwork(state_size, action_size).to(self.device)
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.0005)
            self.update_target_network()
        
    def get_vehicle_counts(self) -> Dict[str, Dict[str, float]]:
        """Get detailed vehicle counts and statistics for each direction"""
        counts = {}
        
        for direction in ['right', 'down', 'left', 'up']:
            # Update wait times for all vehicles
            for vehicle in vehicles[direction]['queue']:
                vehicle.update_wait_time()
            
            queue_length = len(vehicles[direction]['queue'])
            waiting_vehicles = sum(1 for v in vehicles[direction]['queue'] if v.crossed == 0)
            
            # Calculate total wait time and average wait time
            total_wait = sum(v.wait_time for v in vehicles[direction]['queue'])
            avg_wait = total_wait / max(queue_length, 1)
            
            # Calculate priority score based on vehicles and wait time
            priority_score = queue_length * 1.0 + avg_wait * 0.1
            
            # Count different vehicle types
            vehicle_type_counts = {'car': 0, 'bus': 0, 'truck': 0, 'rickshaw': 0, 'bike': 0}
            for vehicle in vehicles[direction]['queue']:
                vehicle_type_counts[vehicle.vehicleClass] += 1
            
            # Calculate processing time needed
            estimated_process_time = sum(v.process_time for v in vehicles[direction]['queue'][:5])  # First 5 vehicles
            
            counts[direction] = {
                'queue_length': queue_length,
                'waiting_vehicles': waiting_vehicles,
                'total_wait_time': total_wait,
                'avg_wait_time': avg_wait,
                'priority_score': priority_score,
                'crossed': vehicles[direction]['crossed'],
                'estimated_process_time': estimated_process_time,
                'heavy_vehicles': vehicle_type_counts['bus'] + vehicle_type_counts['truck'],
                'light_vehicles': vehicle_type_counts['car'] + vehicle_type_counts['rickshaw'] + vehicle_type_counts['bike']
            }
        
        return counts
    
    def get_highest_priority_direction(self) -> int:
        """Get direction with highest priority based on vehicle count and wait time"""
        vehicle_counts = self.get_vehicle_counts()
        
        # Find direction with highest priority score
        max_priority = -1
        priority_direction = 0
        
        for i, direction in enumerate(['right', 'down', 'left', 'up']):
            priority = vehicle_counts[direction]['priority_score']
            if priority > max_priority:
                max_priority = priority
                priority_direction = i
        
        return priority_direction
    
    def get_state(self) -> np.ndarray:
        """Enhanced state representation with vehicle count details"""
        state = []
        vehicle_counts = self.get_vehicle_counts()
        
        # For each direction, add detailed features (5 features per direction = 20 total)
        for direction in ['right', 'down', 'left', 'up']:
            counts = vehicle_counts[direction]
            state.extend([
                counts['queue_length'],           # Number of vehicles waiting
                counts['avg_wait_time'],          # Average wait time
                counts['crossed'],                # Vehicles that crossed
                counts['heavy_vehicles'],         # Buses and trucks (slower)
                counts['priority_score']          # Combined priority score
            ])
        
        # Ensure exactly the right state size
        while len(state) < self.state_size:
            state.append(0.0)
        
        return np.array(state[:self.state_size], dtype=np.float32)
    
    def calculate_reward(self) -> float:
        """Enhanced reward function prioritizing vehicle count efficiency"""
        reward = 0.0
        vehicle_counts = self.get_vehicle_counts()
        
        # Reward for vehicles that crossed this step
        total_crossed = sum(vehicles[direction]['crossed'] for direction in vehicles)
        new_crossed = total_crossed - self.current_episode_crossed
        self.current_episode_crossed = total_crossed
        
        # Higher reward for processing more vehicles
        reward += new_crossed * 15
        
        # Calculate queue-based penalties and rewards
        queue_lengths = []
        total_waiting = 0
        total_wait_time = 0
        
        for direction in ['right', 'down', 'left', 'up']:
            counts = vehicle_counts[direction]
            queue_length = counts['queue_length']
            wait_time = counts['total_wait_time']
            
            queue_lengths.append(queue_length)
            total_waiting += queue_length
            total_wait_time += wait_time
            
            # Exponential penalty for very long queues
            if queue_length > 8:
                reward -= (queue_length - 8) ** 1.5
            
            # Penalty for excessive wait times
            if wait_time > 50:
                reward -= (wait_time - 50) * 0.2
        
        # Penalty for total waiting vehicles (linear)
        reward -= total_waiting * 1.0
        
        # Penalty for queue imbalance (encourage balanced processing)
        if len(queue_lengths) > 1:
            queue_variance = np.var(queue_lengths)
            reward -= queue_variance * 0.3
        
        # Bonus for choosing high-priority direction
        current_direction = directionNumbers.get(currentGreen, 'right')
        if current_direction in vehicle_counts:
            current_priority = vehicle_counts[current_direction]['priority_score']
            max_priority = max(vehicle_counts[d]['priority_score'] for d in vehicle_counts)
            
            if max_priority > 0 and current_priority == max_priority:
                reward += 5  # Bonus for selecting highest priority direction
                self.correct_priorities += 1
            
            self.priority_decisions += 1
        
        # Small bonus for system efficiency (throughput vs waiting ratio)
        if total_waiting > 0:
            efficiency = total_crossed / (total_waiting + 1)
            reward += efficiency * 2
        
        return reward
    
    def act(self, state: np.ndarray) -> int:
        """Enhanced action selection with priority bias"""
        if not RL_AVAILABLE:
            return self.priority_based_action()
        
        # Epsilon-greedy with priority bias
        if np.random.random() <= self.epsilon:
            # Weighted random selection favoring high-priority directions
            if np.random.random() < 0.7:  # 70% chance to choose based on priority
                return self.priority_based_action()
            else:
                return random.randrange(self.action_size)
        
        try:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
            
            # Apply priority bias to Q-values
            priority_direction = self.get_highest_priority_direction()
            q_values_np = q_values.cpu().numpy()[0]
            
            # Small bias toward priority direction
            q_values_np[priority_direction] += 0.1
            
            return int(np.argmax(q_values_np))
            
        except Exception as e:
            print(f"Error in RL action selection: {e}")
            return self.priority_based_action()
    
    def priority_based_action(self) -> int:
        """Rule-based action: choose direction with most vehicles and highest priority"""
        return self.get_highest_priority_direction()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        if len(state) == self.state_size and len(next_state) == self.state_size:
            self.memory.append((state, action, reward, next_state, done))
    
    def replay(self):
        """Enhanced training with improved stability"""
        if not RL_AVAILABLE or len(self.memory) < self.batch_size:
            return
        
        try:
            batch = random.sample(self.memory, self.batch_size)
            states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
            actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
            rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
            next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
            dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
            
            # Current Q values
            current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
            
            # Double DQN: use main network to select action, target network to evaluate
            next_actions = self.q_network(next_states).max(1)[1]
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
            target_q_values = rewards + (0.99 * next_q_values * ~dones)
            
            # Huber loss for stability
            loss = F.smooth_l1_loss(current_q_values.squeeze(), target_q_values)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
            self.optimizer.step()
            
            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                
        except Exception as e:
            print(f"Error during training: {e}")
    
    def update_target_network(self):
        """Update target network"""
        if RL_AVAILABLE:
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def reset_episode(self):
        """Reset episode-specific counters"""
        self.current_episode_crossed = 0
        self.priority_decisions = 0
        self.correct_priorities = 0

class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red = red
        self.yellow = yellow  
        self.green = green
        self.original_green = green

def generate_vehicles():
    """Enhanced vehicle generation with realistic patterns"""
    global vehicles
    
    # Generate vehicles with time-based patterns and different rates per direction
    for i, direction in enumerate(['right', 'down', 'left', 'up']):
        # Different base rates for different directions (simulate real traffic)
        direction_rates = [0.3, 0.25, 0.2, 0.28]  # Different rates for each direction
        base_rate = direction_rates[i]
        
        # Time-based variation (rush hour simulation)
        time_factor = 1.0 + 0.6 * math.sin(timeElapsed * 0.05)
        
        # Random variation
        random_factor = 0.8 + 0.4 * random.random()
        
        generation_rate = base_rate * time_factor * random_factor
        
        if random.random() < generation_rate:
            # Weighted vehicle type selection (more cars, fewer trucks/buses)
            vehicle_weights = [60, 8, 7, 15, 10]  # car, bus, truck, rickshaw, bike
            vehicle_type_idx = random.choices(range(5), weights=vehicle_weights)[0]
            vehicle_type = vehicleTypes[vehicle_type_idx]
            
            vehicle = SimpleVehicle(vehicle_type, direction)
            vehicles[direction]['queue'].append(vehicle)

def process_traffic():
    """Enhanced traffic processing based on vehicle types and green time"""
    global currentGreen, vehicles, signals
    
    if currentYellow == 0 and 0 <= currentGreen < len(signals):
        direction = directionNumbers[currentGreen]
        
        if vehicles[direction]['queue'] and signals[currentGreen].green > 0:
            # Calculate how many vehicles can pass based on remaining green time
            green_remaining = signals[currentGreen].green
            
            vehicles_processed = 0
            vehicles_to_remove = []
            
            for i, vehicle in enumerate(vehicles[direction]['queue'][:5]):  # Check first 5 vehicles
                if green_remaining >= vehicle.process_time and vehicles_processed < 3:  # Max 3 per cycle
                    vehicles_to_remove.append(i)
                    green_remaining -= vehicle.process_time
                    vehicles_processed += 1
                else:
                    break
            
            # Remove processed vehicles
            for i in reversed(vehicles_to_remove):
                vehicle = vehicles[direction]['queue'].pop(i)
                vehicle.crossed = 1
                vehicles[direction]['crossed'] += 1

def calculate_adaptive_green_time(direction: str) -> int:
    """Calculate adaptive green time based on vehicle count and types"""
    vehicle_counts = {'right': len(vehicles['right']['queue']),
                     'down': len(vehicles['down']['queue']),
                     'left': len(vehicles['left']['queue']),
                     'up': len(vehicles['up']['queue'])}
    
    queue_size = vehicle_counts[direction]
    
    # Base green time
    base_time = defaultGreen
    
    # Additional time based on queue length
    additional_time = min(queue_size * 2, 30)  # Max 30 seconds additional
    
    # Factor in vehicle types (heavy vehicles need more time)
    heavy_vehicles = sum(1 for v in vehicles[direction]['queue'] 
                        if v.vehicleClass in ['bus', 'truck'])
    heavy_bonus = heavy_vehicles * 2
    
    total_green = base_time + additional_time + heavy_bonus
    return max(defaultMinimum, min(defaultMaximum, total_green))

def print_traffic_status():
    """Enhanced traffic status display with vehicle count priority info"""
    print(f"\n⏱️  Time: {timeElapsed}s | Signal: {directionNumbers.get(currentGreen, 'INVALID')} "
          f"({'YELLOW' if currentYellow else 'GREEN'})")
    
    total_vehicles = 0
    total_crossed = 0
    
    # Get vehicle counts for priority display
    if rl_agent:
        vehicle_counts = rl_agent.get_vehicle_counts()
        priority_direction = rl_agent.get_highest_priority_direction()
        priority_dir_name = directionNumbers[priority_direction]
        
        print(f"🎯 Priority Direction: {priority_dir_name} (Score: {vehicle_counts[priority_dir_name]['priority_score']:.1f})")
    
    print("📊 Direction Status:")
    for direction in ['right', 'down', 'left', 'up']:
        queue_len = len(vehicles[direction]['queue'])
        crossed = vehicles[direction]['crossed']
        total_vehicles += queue_len
        total_crossed += crossed
        
        # Vehicle type breakdown
        type_counts = {'car': 0, 'bus': 0, 'truck': 0, 'rickshaw': 0, 'bike': 0}
        avg_wait = 0
        if vehicles[direction]['queue']:
            for vehicle in vehicles[direction]['queue']:
                vehicle.update_wait_time()
                type_counts[vehicle.vehicleClass] += 1
            avg_wait = sum(v.wait_time for v in vehicles[direction]['queue']) / len(vehicles[direction]['queue'])
        
        priority_symbol = "🔥" if rl_agent and direction == directionNumbers[rl_agent.get_highest_priority_direction()] else "  "
        
        print(f"  {priority_symbol}{direction:>5}: Queue={queue_len:2d}, Crossed={crossed:3d}, AvgWait={avg_wait:4.1f}s")
        if queue_len > 0:
            print(f"           Types: C:{type_counts['car']} B:{type_counts['bus']} T:{type_counts['truck']} R:{type_counts['rickshaw']} Bi:{type_counts['bike']}")
    
    print(f"📈 Total: Waiting={total_vehicles}, Crossed={total_crossed}, Efficiency={total_crossed/(total_vehicles+1):.2f}")
    
    if rl_agent:
        priority_accuracy = (rl_agent.correct_priorities / max(rl_agent.priority_decisions, 1)) * 100
        print(f"🤖 RL Stats: Reward={rl_agent.total_reward:6.1f}, ε={rl_agent.epsilon:.3f}, Priority Acc={priority_accuracy:.1f}%")

def run_episode(episode_num: int, agent: TrafficRLAgent):
    """Enhanced episode with better signal management"""
    global timeElapsed, currentGreen, currentYellow, signals, vehicles
    
    # Reset for new episode
    timeElapsed = 0
    currentGreen = 0
    currentYellow = 0
    
    # Reset vehicles and agent
    for direction in vehicles:
        vehicles[direction]['queue'] = []
        vehicles[direction]['crossed'] = 0
        vehicles[direction]['total_wait_time'] = 0
    
    agent.reset_episode()
    
    # Initialize signals
    signals = []
    for i in range(4):
        if i == 0:
            signal = TrafficSignal(0, defaultYellow, calculate_adaptive_green_time('right'))
        else:
            signal = TrafficSignal(defaultGreen + defaultYellow, defaultYellow, defaultGreen)
        signals.append(signal)
    
    episode_reward = 0
    prev_state = agent.get_state()
    
    print(f"\n🚦 Episode {episode_num + 1}/{NUM_EPISODES} Starting...")
    
    # Run episode
    while timeElapsed < EPISODE_LENGTH:
        # Generate vehicles
        generate_vehicles()
        
        # Process traffic
        process_traffic()
        
        # Update signal timing
        if currentYellow == 0:  # Green phase
            if signals[currentGreen].green > 0:
                signals[currentGreen].green -= 1
            else:
                # Switch to yellow
                currentYellow = 1
                signals[currentGreen].yellow = defaultYellow
        else:  # Yellow phase
            if signals[currentGreen].yellow > 0:
                signals[currentGreen].yellow -= 1
            else:
                # Signal change decision
                current_state = agent.get_state()
                reward = agent.calculate_reward()
                episode_reward += reward
                
                done = (timeElapsed >= EPISODE_LENGTH - 1)
                agent.remember(prev_state, currentGreen, reward, current_state, done)
                
                # RL agent chooses next signal based on vehicle counts
                action = agent.act(current_state)
                
                # Ensure valid action
                currentGreen = action % noOfSignals
                currentYellow = 0
                
                # Calculate adaptive green time for chosen direction
                chosen_direction = directionNumbers[currentGreen]
                adaptive_green_time = calculate_adaptive_green_time(chosen_direction)
                
                # Reset signal timers
                for i, signal in enumerate(signals):
                    if i == currentGreen:
                        signal.green = adaptive_green_time
                        signal.yellow = defaultYellow
                        signal.red = 0
                    else:
                        signal.red = adaptive_green_time + defaultYellow
                        signal.green = defaultGreen
                        signal.yellow = defaultYellow
                
                prev_state = current_state
        
        # Print status every 15 seconds
        if timeElapsed % 15 == 0:
            print_traffic_status()
        
        timeElapsed += 1
        time.sleep(0.03)  # Faster simulation
    
    # Episode results
    agent.total_reward += episode_reward
    agent.episode_rewards.append(episode_reward)
    agent.vehicles_processed = sum(vehicles[d]['crossed'] for d in vehicles)
    
    # Train the agent
    if len(agent.memory) > agent.batch_size:
        for _ in range(2):  # Multiple training steps per episode
            agent.replay()
    
    # Update target network
    if episode_num % 3 == 0:
        agent.update_target_network()
    
    priority_accuracy = (agent.correct_priorities / max(agent.priority_decisions, 1)) * 100
    print(f"✅ Episode {episode_num + 1} Complete! Reward: {episode_reward:.1f}, Vehicles: {agent.vehicles_processed}, Priority Acc: {priority_accuracy:.1f}%")
    
    return episode_reward

def run_training():
    """Enhanced training with better progress tracking"""
    global rl_agent
    
    print("🚀 Enhanced Traffic RL Training - Vehicle Count Priority")
    print(f"Episodes: {NUM_EPISODES}, Episode Length: {EPISODE_LENGTH}s")
    
    if not RL_AVAILABLE:
        print("⚠️  Running in priority-based mode (PyTorch not available)")
    
    rl_agent = TrafficRLAgent()
    episode_rewards = []
    
    try:
        for episode in range(NUM_EPISODES):
            try:
                episode_reward = run_episode(episode, rl_agent)
                episode_rewards.append(episode_reward)
                
                # Progress reporting
                if (episode + 1) % 5 == 0:
                    recent_avg = np.mean(episode_rewards[-5:])
                    print(f"\n📊 Progress (Ep {episode + 1}): Avg Reward={recent_avg:.1f}, ε={rl_agent.epsilon:.3f}")
                    
                    if episode >= 9:
                        improvement = recent_avg - np.mean(episode_rewards[:5])
                        print(f"   Improvement from start: {improvement:+.1f}")
                        
            except Exception as e:
                print(f"❌ Error in episode {episode + 1}: {e}")
                continue
    
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
    
    # Final results
    print("\n" + "="*70)
    print("🏁 ENHANCED TRAINING COMPLETED")
    print("="*70)
    
    if episode_rewards:
        print(f"Episodes Completed: {len(episode_rewards)}")
        print(f"Best Reward: {max(episode_rewards):.1f}")
        print(f"Average Reward: {np.mean(episode_rewards):.1f}")
        print(f"Final ε: {rl_agent.epsilon:.3f}")
        
        if len(episode_rewards) >= 10:
            first_half = np.mean(episode_rewards[:len(episode_rewards)//2])
            second_half = np.mean(episode_rewards[len(episode_rewards)//2:])
            print(f"Learning Progress: {second_half - first_half:+.1f}")
    
    # Save model
    if RL_AVAILABLE and hasattr(rl_agent, 'q_network'):
        try:
            torch.save(rl_agent.q_network.state_dict(), 'enhanced_traffic_rl_model.pth')
            print(f"💾 Enhanced model saved!")
        except Exception as e:
            print(f"❌ Save failed: {e}")
    
    return episode_rewards

# Initialize agent
rl_agent = None

def main():
    """Enhanced main function"""
    print("🚦 Enhanced Traffic Signal RL - Vehicle Count Priority System")
    print("=" * 70)
    
    print("🎯 Key Features:")
    print("  • Priority-based signal control (most vehicles first)")
    print("  • Adaptive green time based on queue length")
    print("  • Enhanced reward system for throughput")
    print("  • Vehicle type consideration (buses/trucks need more time)")
    print("  • Real-time priority direction tracking")
    
    try:
        episode_rewards = run_training()
        print(f"\n✅ Enhanced training completed!")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()