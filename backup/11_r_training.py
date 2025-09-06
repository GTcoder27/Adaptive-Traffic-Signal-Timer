# Traffic Signal Reinforcement Learning System
# Enhanced version with DQN agent for adaptive traffic control

import random
import math
import time
import threading
import pygame
import sys
import os
import numpy as np
import collections
from typing import List, Tuple, Dict
import pickle

# RL imports (you'll need to install: pip install torch gym stable-baselines3)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from collections import deque
    RL_AVAILABLE = True
except ImportError:
    print("PyTorch not available. Install with: pip install torch")
    RL_AVAILABLE = False

# Default values of signal times
defaultRed = 150
defaultYellow = 5
defaultGreen = 20
defaultMinimum = 10
defaultMaximum = 60

signals = []
noOfSignals = 4
simTime = 300
timeElapsed = 0

currentGreen = 0
nextGreen = (currentGreen+1)%noOfSignals
currentYellow = 0

# Vehicle timing constants
carTime = 2
bikeTime = 1
rickshawTime = 2.25 
busTime = 2.5
truckTime = 2.5

# Vehicle counts
noOfCars = 0
noOfBikes = 0
noOfBuses = 0
noOfTrucks = 0
noOfRickshaws = 0
noOfLanes = 2

detectionTime = 5
speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'rickshaw':2, 'bike':2.5}

# Coordinates and positioning
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 
           'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# UI coordinates
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
vehicleCountTexts = ["0", "0", "0", "0"]

# Stop lines and positioning
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
rotationAngle = 3
gap = 15
gap2 = 15

pygame.init()
simulation = pygame.sprite.Group()

class DQNNetwork(nn.Module):
    """Deep Q-Network for traffic signal control"""
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class TrafficRLAgent:
    """Reinforcement Learning Agent for Traffic Signal Control"""
    
    def __init__(self, state_size: int = 16, action_size: int = 4, learning_rate: float = 0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0  # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = learning_rate
        self.batch_size = 32
        self.target_update = 100
        self.step_count = 0
        
        # Statistics tracking
        self.total_reward = 0
        self.episode_rewards = []
        self.waiting_times = []
        
        if RL_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.q_network = DQNNetwork(state_size, action_size).to(self.device)
            self.target_network = DQNNetwork(state_size, action_size).to(self.device)
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
            
            # Initialize target network
            self.update_target_network()
        
    def get_state(self) -> np.ndarray:
        """Extract current state from traffic simulation"""
        state = []
        
        # For each direction, get vehicle counts and waiting times
        for direction in ['right', 'down', 'left', 'up']:
            # Vehicle counts per lane
            lane_counts = [len(vehicles[direction][i]) for i in range(3)]
            state.extend(lane_counts)
            
            # Average waiting time (approximated by vehicles not crossed)
            waiting_vehicles = sum(1 for i in range(3) for vehicle in vehicles[direction][i] 
                                 if vehicle.crossed == 0)
            state.append(waiting_vehicles)
        
        # Current signal state
        state.append(currentGreen)
        state.append(currentYellow)
        
        # Time since last signal change (normalized)
        time_factor = (defaultGreen - signals[currentGreen].green) / defaultGreen
        state.append(time_factor)
        
        return np.array(state, dtype=np.float32)
    
    def calculate_reward(self, prev_state: np.ndarray, action: int, new_state: np.ndarray) -> float:
        """Calculate reward based on traffic efficiency"""
        reward = 0.0
        
        # Reward for reducing total waiting vehicles
        prev_waiting = sum(prev_state[3::4])  # Every 4th element is waiting vehicles
        new_waiting = sum(new_state[3::4])
        reward += (prev_waiting - new_waiting) * 10
        
        # Reward for vehicles that crossed
        total_crossed = sum(vehicles[direction]['crossed'] for direction in directionNumbers.values())
        reward += total_crossed * 5
        
        # Penalty for very long queues (to prevent starvation)
        max_queue = max(new_state[3::4])
        if max_queue > 20:
            reward -= max_queue * 2
        
        # Bonus for balanced traffic (prevent one direction from being ignored)
        queue_variance = np.var(new_state[3::4])
        reward -= queue_variance * 0.5
        
        return reward
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                next_state: np.ndarray, done: bool):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray) -> int:
        """Choose action using epsilon-greedy policy"""
        if not RL_AVAILABLE:
            # Fallback to rule-based decision
            return self.rule_based_action(state)
        
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())
    
    def rule_based_action(self, state: np.ndarray) -> int:
        """Fallback rule-based action when RL is not available"""
        # Choose direction with most waiting vehicles
        waiting_vehicles = [state[3], state[7], state[11], state[15]]
        return np.argmax(waiting_vehicles)
    
    def replay(self):
        """Train the neural network on a batch of experiences"""
        if not RL_AVAILABLE or len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (0.99 * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def update_target_network(self):
        """Update target network with main network weights"""
        if RL_AVAILABLE:
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if RL_AVAILABLE:
            torch.save({
                'model_state_dict': self.q_network.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epsilon': self.epsilon,
                'episode_rewards': self.episode_rewards
            }, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        if RL_AVAILABLE:
            checkpoint = torch.load(filepath)
            self.q_network.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            self.episode_rewards = checkpoint.get('episode_rewards', [])

# Global RL agent
rl_agent = TrafficRLAgent() if RL_AVAILABLE else None

class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.minimum = minimum
        self.maximum = maximum
        self.signalText = "30"
        self.totalGreenTime = 0

class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction, will_turn):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        self.willTurn = will_turn
        self.turned = 0
        self.rotateAngle = 0
        self.wait_time = 0  # Track waiting time for RL reward
        
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicleClass + ".png"
        
        try:
            self.originalImage = pygame.image.load(path)
            self.currentImage = pygame.image.load(path)
        except:
            # Create a colored rectangle if image not found
            size = (40, 20) if vehicleClass != 'bike' else (20, 15)
            self.originalImage = pygame.Surface(size)
            self.currentImage = pygame.Surface(size)
            color = {'car': (255, 0, 0), 'bus': (0, 255, 0), 'truck': (0, 0, 255), 
                    'rickshaw': (255, 255, 0), 'bike': (255, 0, 255)}.get(vehicleClass, (128, 128, 128))
            self.originalImage.fill(color)
            self.currentImage.fill(color)

        # Set stop positions (simplified from original)
        self.stop = defaultStop[direction]
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.currentImage, (self.x, self.y))

    def move(self):
        # Simplified movement logic - vehicles move if they haven't reached stop line
        # or if they have green light or have already crossed
        can_move = False
        
        if self.direction == 'right':
            if self.crossed == 0 and self.x + self.currentImage.get_rect().width > stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            
            can_move = (self.x + self.currentImage.get_rect().width <= self.stop or 
                       self.crossed == 1 or 
                       (currentGreen == 0 and currentYellow == 0))
            
            if can_move:
                self.x += self.speed
            else:
                self.wait_time += 1

        elif self.direction == 'down':
            if self.crossed == 0 and self.y + self.currentImage.get_rect().height > stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            
            can_move = (self.y + self.currentImage.get_rect().height <= self.stop or 
                       self.crossed == 1 or 
                       (currentGreen == 1 and currentYellow == 0))
            
            if can_move:
                self.y += self.speed
            else:
                self.wait_time += 1

        elif self.direction == 'left':
            if self.crossed == 0 and self.x < stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            
            can_move = (self.x >= self.stop or 
                       self.crossed == 1 or 
                       (currentGreen == 2 and currentYellow == 0))
            
            if can_move:
                self.x -= self.speed
            else:
                self.wait_time += 1

        elif self.direction == 'up':
            if self.crossed == 0 and self.y < stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            
            can_move = (self.y >= self.stop or 
                       self.crossed == 1 or 
                       (currentGreen == 3 and currentYellow == 0))
            
            if can_move:
                self.y -= self.speed
            else:
                self.wait_time += 1

def initialize():
    """Initialize traffic signals"""
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts4)
    repeat()

def setTimeRL():
    """RL-based signal timing"""
    global rl_agent, currentGreen, nextGreen
    
    if rl_agent is None:
        setTimeTraditional()
        return
    
    # Get current state
    current_state = rl_agent.get_state()
    
    # Get action from RL agent
    action = rl_agent.act(current_state)
    
    # Calculate green time based on RL action and traffic density
    base_time = defaultMinimum
    
    # Get vehicle counts for the chosen direction
    direction = directionNumbers[action]
    vehicle_count = sum(len(vehicles[direction][i]) for i in range(3))
    waiting_count = sum(1 for i in range(3) for vehicle in vehicles[direction][i] if vehicle.crossed == 0)
    
    # Adjust green time based on traffic density
    density_factor = min(waiting_count / 10.0, 3.0)  # Cap the multiplier
    greenTime = int(base_time + (density_factor * 15))
    
    # Ensure within bounds
    greenTime = max(defaultMinimum, min(defaultMaximum, greenTime))
    
    # Set the green time for the next signal
    signals[(currentGreen + 1) % noOfSignals].green = greenTime
    
    print(f'RL Action: {action} (Direction: {direction}), Vehicles: {vehicle_count}, Green Time: {greenTime}')

def setTimeTraditional():
    """Traditional traffic-density based timing (fallback)"""
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws, noOfLanes
    global carTime, busTime, truckTime, rickshawTime, bikeTime
    
    noOfCars, noOfBuses, noOfTrucks, noOfRickshaws, noOfBikes = 0, 0, 0, 0, 0
    
    # Count vehicles in next direction
    for j in range(len(vehicles[directionNumbers[nextGreen]][0])):
        vehicle = vehicles[directionNumbers[nextGreen]][0][j]
        if vehicle.crossed == 0:
            noOfBikes += 1
    
    for i in range(1, 3):
        for j in range(len(vehicles[directionNumbers[nextGreen]][i])):
            vehicle = vehicles[directionNumbers[nextGreen]][i][j]
            if vehicle.crossed == 0:
                vclass = vehicle.vehicleClass
                if vclass == 'car':
                    noOfCars += 1
                elif vclass == 'bus':
                    noOfBuses += 1
                elif vclass == 'truck':
                    noOfTrucks += 1
                elif vclass == 'rickshaw':
                    noOfRickshaws += 1
    
    greenTime = math.ceil(((noOfCars * carTime) + (noOfRickshaws * rickshawTime) + 
                          (noOfBuses * busTime) + (noOfTrucks * truckTime) + 
                          (noOfBikes * bikeTime)) / (noOfLanes + 1))
    
    if greenTime < defaultMinimum:
        greenTime = defaultMinimum
    elif greenTime > defaultMaximum:
        greenTime = defaultMaximum
    
    signals[(currentGreen + 1) % (noOfSignals)].green = greenTime
    print(f'Traditional Green Time: {greenTime}')

def repeat():
    """Main signal control loop"""
    global currentGreen, currentYellow, nextGreen, rl_agent
    
    prev_state = None
    if rl_agent:
        prev_state = rl_agent.get_state()
    
    while signals[currentGreen].green > 0:
        printStatus()
        updateValues()
        
        if signals[(currentGreen + 1) % (noOfSignals)].red == detectionTime:
            thread = threading.Thread(name="detection", target=setTimeRL, args=())
            thread.daemon = True
            thread.start()
        
        time.sleep(1)
    
    # RL training step
    if rl_agent and prev_state is not None:
        new_state = rl_agent.get_state()
        reward = rl_agent.calculate_reward(prev_state, currentGreen, new_state)
        rl_agent.remember(prev_state, currentGreen, reward, new_state, False)
        rl_agent.replay()
        rl_agent.total_reward += reward
        
        # Update target network periodically
        rl_agent.step_count += 1
        if rl_agent.step_count % rl_agent.target_update == 0:
            rl_agent.update_target_network()
    
    currentYellow = 1
    vehicleCountTexts[currentGreen] = "0"
    
    # Reset stops
    for i in range(0, 3):
        stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]
    
    while signals[currentGreen].yellow > 0:
        printStatus()
        updateValues()
        time.sleep(1)
    
    currentYellow = 0
    
    # Reset signal times
    signals[currentGreen].green = defaultGreen
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red = defaultRed
    
    currentGreen = nextGreen
    nextGreen = (currentGreen + 1) % noOfSignals
    signals[nextGreen].red = signals[currentGreen].yellow + signals[currentGreen].green
    
    repeat()

def printStatus():
    """Print current signal status"""
    for i in range(0, noOfSignals):
        if i == currentGreen:
            if currentYellow == 0:
                print(" GREEN TS", i+1, "-> r:", signals[i].red, " y:", signals[i].yellow, " g:", signals[i].green)
            else:
                print("YELLOW TS", i+1, "-> r:", signals[i].red, " y:", signals[i].yellow, " g:", signals[i].green)
        else:
            print("   RED TS", i+1, "-> r:", signals[i].red, " y:", signals[i].yellow, " g:", signals[i].green)
    
    if rl_agent:
        print(f"RL Agent - Total Reward: {rl_agent.total_reward:.2f}, Epsilon: {rl_agent.epsilon:.3f}")
    print()

def updateValues():
    """Update signal timers"""
    for i in range(0, noOfSignals):
        if i == currentGreen:
            if currentYellow == 0:
                signals[i].green -= 1
                signals[i].totalGreenTime += 1
            else:
                signals[i].yellow -= 1
        else:
            signals[i].red -= 1

def generateVehicles():
    """Generate vehicles randomly"""
    while True:
        vehicle_type = random.randint(0, 4)
        if vehicle_type == 4:
            lane_number = 0
        else:
            lane_number = random.randint(0, 1) + 1
        
        will_turn = 0
        if lane_number == 2:
            temp = random.randint(0, 4)
            if temp <= 2:
                will_turn = 1
        
        temp = random.randint(0, 999)
        direction_number = 0
        a = [400, 800, 900, 1000]
        if temp < a[0]:
            direction_number = 0
        elif temp < a[1]:
            direction_number = 1
        elif temp < a[2]:
            direction_number = 2
        elif temp < a[3]:
            direction_number = 3
        
        Vehicle(lane_number, vehicleTypes[vehicle_type], direction_number, 
               directionNumbers[direction_number], will_turn)
        time.sleep(0.75)

def simulationTime():
    """Track simulation time and performance"""
    global timeElapsed, simTime, rl_agent
    while True:
        timeElapsed += 1
        time.sleep(1)
        if timeElapsed == simTime:
            totalVehicles = 0
            print('Lane-wise Vehicle Counts')
            for i in range(noOfSignals):
                crossed = vehicles[directionNumbers[i]]['crossed']
                print('Lane', i+1, ':', crossed)
                totalVehicles += crossed
            
            print('Total vehicles passed:', totalVehicles)
            print('Total time passed:', timeElapsed)
            print('Vehicles per unit time:', float(totalVehicles)/float(timeElapsed))
            
            if rl_agent:
                print(f'Total RL Reward: {rl_agent.total_reward}')
                print(f'Average Reward: {rl_agent.total_reward/timeElapsed:.2f}')
                
                # Save the trained model
                rl_agent.save_model('traffic_rl_model.pth')
                print('RL Model saved!')
            
            os._exit(1)

class Main:
    """Main simulation class"""
    
    # Start simulation timer
    thread4 = threading.Thread(name="simulationTime", target=simulationTime, args=()) 
    thread4.daemon = True
    thread4.start()

    # Initialize signals
    thread2 = threading.Thread(name="initialization", target=initialize, args=())
    thread2.daemon = True
    thread2.start()

    # Colors
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Screen setup
    screenWidth = 1400
    screenHeight = 800
    screenSize = (screenWidth, screenHeight)

    try:
        background = pygame.image.load('images/mod_int.png')
    except:
        # Create a simple intersection background if image not found
        background = pygame.Surface(screenSize)
        background.fill((50, 50, 50))
        # Draw roads
        pygame.draw.rect(background, (100, 100, 100), (0, 300, screenWidth, 200))
        pygame.draw.rect(background, (100, 100, 100), (600, 0, 200, screenHeight))

    screen = pygame.display.set_mode(screenSize)
    pygame.display.set_caption("TRAFFIC RL SIMULATION")

    # Load or create signal images
    try:
        redSignal = pygame.image.load('images/signals/red.png')
        yellowSignal = pygame.image.load('images/signals/yellow.png')
        greenSignal = pygame.image.load('images/signals/green.png')
    except:
        # Create simple colored circles for signals
        redSignal = pygame.Surface((30, 30))
        redSignal.fill((255, 0, 0))
        yellowSignal = pygame.Surface((30, 30))
        yellowSignal.fill((255, 255, 0))
        greenSignal = pygame.Surface((30, 30))
        greenSignal.fill((0, 255, 0))
    
    font = pygame.font.Font(None, 30)

    # Start vehicle generation
    thread3 = threading.Thread(name="generateVehicles", target=generateVehicles, args=())
    thread3.daemon = True
    thread3.start()

    # Main game loop
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if rl_agent:
                    rl_agent.save_model('traffic_rl_model_final.pth')
                sys.exit()

        screen.blit(background, (0, 0))
        
        # Display signals
        for i in range(0, noOfSignals):
            if i == currentGreen:
                if currentYellow == 1:
                    signals[i].signalText = signals[i].yellow if signals[i].yellow > 0 else "STOP"
                    screen.blit(yellowSignal, signalCoods[i])
                else:
                    signals[i].signalText = signals[i].green if signals[i].green > 0 else "SLOW"
                    screen.blit(greenSignal, signalCoods[i])
            else:
                if signals[i].red <= 10:
                    signals[i].signalText = signals[i].red if signals[i].red > 0 else "GO"
                else:
                    signals[i].signalText = "---"
                screen.blit(redSignal, signalCoods[i])
        
        signalTexts = ["", "", "", ""]

        # Display signal timers and vehicle counts
        for i in range(0, noOfSignals):  
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i], signalTimerCoods[i]) 
            displayText = vehicles[directionNumbers[i]]['crossed']
            vehicleCountTexts[i] = font.render(str(displayText), True, black, white)
            screen.blit(vehicleCountTexts[i], vehicleCountCoods[i])

        # Display simulation info
        timeElapsedText = font.render(("Time Elapsed: " + str(timeElapsed)), True, black, white)
        screen.blit(timeElapsedText, (1100, 50))
        
        if rl_agent:
            rewardText = font.render(f"RL Reward: {rl_agent.total_reward:.0f}", True, black, white)
            screen.blit(rewardText, (1100, 80))
            epsilonText = font.render(f"Exploration: {rl_agent.epsilon:.2f}", True, black, white)
            screen.blit(epsilonText, (1100, 110))

        # Display vehicles
        for vehicle in simulation:  
            screen.blit(vehicle.currentImage, [vehicle.x, vehicle.y])
            vehicle.move()
        
        pygame.display.update()

if __name__ == "__main__":
    Main()