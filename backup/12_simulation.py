# Traffic Simulation with Reinforcement Learning Model Integration
# Fixed version to properly use trained RL model: traffic_rl_model.pth

import random
import math
import time
import threading
import pygame
import sys
import os
import torch
import torch.nn as nn
import numpy as np

# RL Model Architecture (adjust based on your actual model structure)
class TrafficRLModel(nn.Module):
    def __init__(self, state_size=18, hidden_size=128, action_size=4):  # Updated state size
        super(TrafficRLModel, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Load the trained RL model
def load_rl_model(model_path="traffic_rl_model.pth"):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = TrafficRLModel()
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"RL Model loaded successfully from {model_path}")
        return model, device
    except Exception as e:
        print(f"Error loading RL model: {e}")
        print("Falling back to rule-based traffic control")
        return None, None

# Initialize RL model
rl_model, device = load_rl_model()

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

# RL tracking variables
vehicles_processed = {'right': 0, 'down': 0, 'left': 0, 'up': 0}
previous_processed = 0
prev_max_queue = 0
timeSinceLastGreen = 0
greenRemaining = defaultGreen

# Average times for vehicles to pass the intersection
carTime = 2
bikeTime = 1
rickshawTime = 2.25 
busTime = 2.5
truckTime = 2.5

# Count of cars at a traffic signal
noOfCars = 0
noOfBikes = 0
noOfBuses = 0
noOfTrucks = 0
noOfRickshaws = 0
noOfLanes = 2

# Detection time
detectionTime = 5

speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'rickshaw':2, 'bike':2.5}

# Coordinates of start
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0, 'queue':[]}, 'down': {0:[], 1:[], 2:[], 'crossed':0, 'queue':[]}, 'left': {0:[], 1:[], 2:[], 'crossed':0, 'queue':[]}, 'up': {0:[], 1:[], 2:[], 'crossed':0, 'queue':[]}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Coordinates of signal image, timer, and vehicle count
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
vehicleCountTexts = ["0", "0", "0", "0"]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
rotationAngle = 3

# Gap between vehicles
gap = 15
gap2 = 15

pygame.init()
simulation = pygame.sprite.Group()

class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.minimum = minimum
        self.maximum = maximum
        self.signalText = "30"
        self.totalGreenTime = 0

def update_vehicle_queues():
    """Update vehicle queues for RL state calculation"""
    for direction in ['right', 'down', 'left', 'up']:
        vehicles[direction]['queue'] = []
        for lane in [0, 1, 2]:
            for vehicle in vehicles[direction][lane]:
                if vehicle.crossed == 0:  # Vehicle hasn't crossed the intersection
                    # Add wait time attribute if not exists
                    if not hasattr(vehicle, 'wait_time'):
                        vehicle.wait_time = 0
                    
                    # Check if vehicle is stopped (waiting)
                    if hasattr(vehicle, 'is_stopped') and vehicle.is_stopped:
                        vehicle.wait_time += 1
                    
                    vehicles[direction]['queue'].append({
                        'vehicle': vehicle,
                        'wait_time': vehicle.wait_time
                    })

def get_state():
    """Extract state for RL model with priority information"""
    global timeSinceLastGreen, greenRemaining
    
    update_vehicle_queues()
    
    state = []
    max_queue_capacity = 20.0  # adjust based on road model
    max_timer = defaultMaximum

    # Get vehicle counts and priorities for each direction
    direction_priorities = []
    total_vehicles_all_directions = 0
    
    for direction in ['right', 'down', 'left', 'up']:
        vehicle_count, waiting_time = count_vehicles_in_direction(direction)
        queue_length = vehicle_count / max_queue_capacity
        waiting_vehicles = len([v for v in vehicles[direction]['queue'] if v['wait_time'] > 0]) / max_queue_capacity
        vehicles_crossed = vehicles[direction]['crossed'] / 50.0
        
        # Add priority score to state
        priority_score = (vehicle_count + waiting_time * 0.1) / 30.0  # Normalize priority
        
        state.extend([queue_length, waiting_vehicles, vehicles_crossed, priority_score])
        direction_priorities.append(vehicle_count)
        total_vehicles_all_directions += vehicle_count

    # Add relative priority information
    if total_vehicles_all_directions > 0:
        max_vehicles = max(direction_priorities)
        relative_priority = max_vehicles / total_vehicles_all_directions
    else:
        relative_priority = 0.25  # Equal priority when no vehicles
    
    state.append(relative_priority)
    
    # Normalize timers (reduced from original to fit new state size)
    state.append(currentGreen / noOfSignals)
    state.append(timeSinceLastGreen / max_timer)

    return np.array(state[:18], dtype=np.float32)  # Ensure consistent state size

def calculate_reward():
    """Reward for clearing the most congested lane."""
    global prev_max_queue, previous_processed
    
    queue_lengths = [len(vehicles[dir]['queue']) for dir in ['right', 'down', 'left', 'up']]
    waiting_times = [sum(v['wait_time'] for v in vehicles[dir]['queue']) for dir in ['right', 'down', 'left', 'up']]

    max_queue = max(queue_lengths)

    # Base reward: vehicles processed
    current_processed = sum(vehicles[dir]['crossed'] for dir in ['right', 'down', 'left', 'up'])
    reward = (current_processed - previous_processed) * 2

    # Extra: reward reduction in max queue
    if max_queue < prev_max_queue:
        reward += (prev_max_queue - max_queue) * 5
    else:
        reward -= 1  # small penalty if not improving

    # Penalize excessive waiting
    reward -= sum(waiting_times) * 0.01

    prev_max_queue = max_queue
    previous_processed = current_processed
    return reward

def count_vehicles_in_direction(direction):
    """Count total vehicles waiting in a specific direction"""
    total_vehicles = 0
    total_waiting_time = 0
    
    # Count vehicles in all lanes of this direction
    for lane in [0, 1, 2]:
        for vehicle in vehicles[direction][lane]:
            if vehicle.crossed == 0:  # Vehicle hasn't crossed yet
                total_vehicles += 1
                if hasattr(vehicle, 'wait_time'):
                    total_waiting_time += vehicle.wait_time
    
    return total_vehicles, total_waiting_time

def get_most_congested_direction():
    """Find the direction with most vehicles and highest priority"""
    direction_stats = {}
    
    for direction in ['right', 'down', 'left', 'up']:
        vehicle_count, waiting_time = count_vehicles_in_direction(direction)
        # Priority score = vehicle count + waiting time penalty
        priority_score = vehicle_count + (waiting_time * 0.1)
        direction_stats[direction] = {
            'vehicles': vehicle_count,
            'waiting_time': waiting_time,
            'priority_score': priority_score
        }
    
    # Find direction with highest priority
    most_congested = max(direction_stats.items(), key=lambda x: x[1]['priority_score'])
    
    print(f"Traffic Analysis:")
    for direction, stats in direction_stats.items():
        print(f"  {direction.upper()}: {stats['vehicles']} vehicles, {stats['waiting_time']:.1f}s wait, score: {stats['priority_score']:.1f}")
    
    return most_congested[0], direction_stats

def setTimeWithRL():
    """Use RL model with priority-based direction selection"""
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws, currentGreen, nextGreen
    
    # First, determine which direction has the most traffic
    most_congested_direction, all_stats = get_most_congested_direction()
    
    # Convert direction name to signal number
    direction_to_signal = {'right': 0, 'down': 1, 'left': 2, 'up': 3}
    most_congested_signal = direction_to_signal[most_congested_direction]
    
    # Override nextGreen to prioritize most congested direction
    original_next = nextGreen
    
    # Only change if the most congested direction has significantly more traffic
    current_direction_vehicles = all_stats[directionNumbers[nextGreen]]['vehicles']
    max_direction_vehicles = all_stats[most_congested_direction]['vehicles']
    
    # Switch to most congested direction if it has at least 3 more vehicles
    if max_direction_vehicles > current_direction_vehicles + 2:
        nextGreen = most_congested_signal
        print(f"PRIORITY OVERRIDE: Switching from {directionNumbers[original_next].upper()} to {most_congested_direction.upper()}")
    
    current_direction = directionNumbers[nextGreen]
    queue_size = all_stats[current_direction]['vehicles']
    waiting_time = all_stats[current_direction]['waiting_time']
    
    if rl_model is not None:
        try:
            # Get current state
            state = get_state()
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            # Get action from RL model
            with torch.no_grad():
                q_values = rl_model(state_tensor)
                action = torch.argmax(q_values, dim=1).item()
            
            # Map action to green time based on traffic density
            # Action 0: Short green (15s), Action 1: Medium green (30s), 
            # Action 2: Long green (45s), Action 3: Extended green (60s)
            base_green_times = [15, 25, 40, 60]
            greenTime = base_green_times[action]
            
            # Adaptive adjustment based on actual vehicle count and waiting time
            if queue_size >= 20:
                greenTime = max(greenTime, 50)  # Heavy traffic gets at least 50s
            elif queue_size >= 15:
                greenTime = max(greenTime, 40)  # Medium-heavy traffic gets at least 40s
            elif queue_size >= 10:
                greenTime = max(greenTime, 30)  # Medium traffic gets at least 30s
            elif queue_size >= 5:
                greenTime = max(greenTime, 20)  # Light traffic gets at least 20s
            else:
                greenTime = min(greenTime, 15)  # Very light traffic gets max 15s
            
            # Add extra time for vehicles that have been waiting long
            if waiting_time > 100:  # If total waiting time is high
                greenTime += min(15, int(waiting_time / 20))  # Add up to 15s extra
            
            print(f'RL Decision - Direction: {current_direction.upper()}, Vehicles: {queue_size}, Wait: {waiting_time:.1f}s, Action: {action}, Green Time: {greenTime}s')
            
        except Exception as e:
            print(f"Error in RL prediction: {e}")
            # Fall back to rule-based approach
            greenTime = setTimeRuleBasedPriority(current_direction, queue_size)
    else:
        # Use rule-based approach if RL model is not available
        greenTime = setTimeRuleBasedPriority(current_direction, queue_size)
    
    # Apply constraints
    if greenTime < defaultMinimum:
        greenTime = defaultMinimum
    elif greenTime > defaultMaximum:
        greenTime = defaultMaximum
    
    signals[nextGreen].green = greenTime
    return greenTime

def setTimeRuleBasedPriority(direction, total_vehicles):
    """Rule-based timing with priority for congested directions"""
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws
    
    # Count specific vehicle types in the priority direction
    noOfCars, noOfBuses, noOfTrucks, noOfRickshaws, noOfBikes = 0, 0, 0, 0, 0
    
    # Count bikes (lane 0)
    for vehicle in vehicles[direction][0]:
        if vehicle.crossed == 0:
            noOfBikes += 1
    
    # Count other vehicles (lanes 1 and 2)
    for i in range(1, 3):
        for vehicle in vehicles[direction][i]:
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
    
    # Calculate green time based on vehicle types and count
    greenTime = math.ceil(((noOfCars*carTime) + (noOfRickshaws*rickshawTime) + 
                          (noOfBuses*busTime) + (noOfTrucks*truckTime) + 
                          (noOfBikes*bikeTime))/(noOfLanes+1))
    
    # Ensure minimum time for high vehicle counts
    if total_vehicles >= 15:
        greenTime = max(greenTime, 45)
    elif total_vehicles >= 10:
        greenTime = max(greenTime, 35)
    elif total_vehicles >= 5:
        greenTime = max(greenTime, 25)
    
    print(f'Rule-based Priority - Direction: {direction.upper()}, Total: {total_vehicles}, Cars: {noOfCars}, Bikes: {noOfBikes}, Buses: {noOfBuses}, Trucks: {noOfTrucks}, Rickshaws: {noOfRickshaws}, Green Time: {greenTime}s')
    return greenTime

def setTimeRuleBased():
    """Original rule-based signal timing"""
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws
    
    # Count vehicles
    noOfCars, noOfBuses, noOfTrucks, noOfRickshaws, noOfBikes = 0, 0, 0, 0, 0
    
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
    
    greenTime = math.ceil(((noOfCars*carTime) + (noOfRickshaws*rickshawTime) + 
                          (noOfBuses*busTime) + (noOfTrucks*truckTime) + 
                          (noOfBikes*bikeTime))/(noOfLanes+1))
    
    print(f'Rule-based Decision - Cars: {noOfCars}, Bikes: {noOfBikes}, Buses: {noOfBuses}, Trucks: {noOfTrucks}, Rickshaws: {noOfRickshaws}, Green Time: {greenTime}s')
    return greenTime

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
        self.wait_time = 0  # Initialize wait time for RL
        self.is_stopped = False  # Track if vehicle is stopped
        self.prev_x = self.x
        self.prev_y = self.y
        
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicleClass + ".png"
        self.originalImage = pygame.image.load(path)
        self.currentImage = pygame.image.load(path)

        if(direction=='right'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().width - gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap    
            x[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='left'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().width + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap
            x[direction][lane] += temp
            stops[direction][lane] += temp
        elif(direction=='down'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().height - gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='up'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().height + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] += temp
            stops[direction][lane] += temp
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.currentImage, (self.x, self.y))

    def move(self):
        # Store previous position to detect if stopped
        self.prev_x, self.prev_y = self.x, self.y
        
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.currentImage.get_rect().width>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                vehicles_processed[self.direction] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x+self.currentImage.get_rect().width<mid[self.direction]['x']):
                    if((self.x+self.currentImage.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 2
                        self.y += 1.8
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2)):
                            self.y += self.speed
            else: 
                if((self.x+self.currentImage.get_rect().width<=self.stop or self.crossed == 1 or (currentGreen==0 and currentYellow==0)) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.x += self.speed

        elif(self.direction=='down'):
            if(self.crossed==0 and self.y+self.currentImage.get_rect().height>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                vehicles_processed[self.direction] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y+self.currentImage.get_rect().height<mid[self.direction]['y']):
                    if((self.y+self.currentImage.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.y += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 2.5
                        self.y += 2
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or self.y<(vehicles[self.direction][self.lane][self.index-1].y - gap2)):
                            self.x -= self.speed
            else: 
                if((self.y+self.currentImage.get_rect().height<=self.stop or self.crossed == 1 or (currentGreen==1 and currentYellow==0)) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y += self.speed
            
        elif(self.direction=='left'):
            if(self.crossed==0 and self.x<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                vehicles_processed[self.direction] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x>mid[self.direction]['x']):
                    if((self.x>=self.stop or (currentGreen==2 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x -= self.speed
                else: 
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 1.8
                        self.y -= 2.5
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or self.x>(vehicles[self.direction][self.lane][self.index-1].x + gap2)):
                            self.y -= self.speed
            else: 
                if((self.x>=self.stop or self.crossed == 1 or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.x -= self.speed
                    
        elif(self.direction=='up'):
            if(self.crossed==0 and self.y<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
                vehicles_processed[self.direction] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y>mid[self.direction]['y']):
                    if((self.y>=self.stop or (currentGreen==3 and currentYellow==0) or self.crossed == 1) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):
                        self.y -= self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 1
                        self.y -= 1
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x<(vehicles[self.direction][self.lane][self.index-1].x - vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width - gap2) or self.y>(vehicles[self.direction][self.lane][self.index-1].y + gap2)):
                            self.x += self.speed
            else: 
                if((self.y>=self.stop or self.crossed == 1 or (currentGreen==3 and currentYellow==0)) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y -= self.speed

        # Check if vehicle is stopped (didn't move)
        self.is_stopped = (self.x == self.prev_x and self.y == self.prev_y and self.crossed == 0)

def initialize():
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts4)
    repeat()

def repeat():
    global currentGreen, currentYellow, nextGreen, timeSinceLastGreen, greenRemaining
    
    while(signals[currentGreen].green>0):
        greenRemaining = signals[currentGreen].green
        printStatus()
        updateValues()
        if(signals[(currentGreen+1)%(noOfSignals)].red==detectionTime):
            thread = threading.Thread(name="detection",target=setTimeWithRL, args=())
            thread.daemon = True
            thread.start()
        time.sleep(1)
        timeSinceLastGreen += 1
    
    currentYellow = 1
    vehicleCountTexts[currentGreen] = "0"
    
    for i in range(0,3):
        stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]
    
    while(signals[currentGreen].yellow>0):
        printStatus()
        updateValues()
        time.sleep(1)
        timeSinceLastGreen += 1
        
    currentYellow = 0
    timeSinceLastGreen = 0  # Reset when green phase starts
    
    signals[currentGreen].green = defaultGreen
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red = defaultRed
       
    currentGreen = nextGreen
    nextGreen = (currentGreen+1)%noOfSignals
    signals[nextGreen].red = signals[currentGreen].yellow+signals[currentGreen].green
    repeat()

def printStatus():
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                print(" GREEN TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
            else:
                print("YELLOW TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
        else:
            print("   RED TS",i+1,"-> r:",signals[i].red," y:",signals[i].yellow," g:",signals[i].green)
    print()

def updateValues():
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                signals[i].green-=1
                signals[i].totalGreenTime+=1
            else:
                signals[i].yellow-=1
        else:
            signals[i].red-=1

def generateVehicles():
    while(True):
        vehicle_type = random.randint(0,4)
        if(vehicle_type==4):
            lane_number = 0
        else:
            lane_number = random.randint(0,1) + 1
        will_turn = 0
        if(lane_number==2):
            temp = random.randint(0,4)
            if(temp<=2):
                will_turn = 1
            elif(temp>2):
                will_turn = 0
        temp = random.randint(0,999)
        direction_number = 0
        a = [400,800,900,1000]
        if(temp<a[0]):
            direction_number = 0
        elif(temp<a[1]):
            direction_number = 1
        elif(temp<a[2]):
            direction_number = 2
        elif(temp<a[3]):
            direction_number = 3
        Vehicle(lane_number, vehicleTypes[vehicle_type], direction_number, directionNumbers[direction_number], will_turn)
        time.sleep(0.75)

def simulationTime():
    global timeElapsed, simTime
    while(True):
        timeElapsed += 1
        time.sleep(1)
        if(timeElapsed==simTime):
            totalVehicles = 0
            print('Lane-wise Vehicle Counts')
            for i in range(noOfSignals):
                print('Lane',i+1,':',vehicles[directionNumbers[i]]['crossed'])
                totalVehicles += vehicles[directionNumbers[i]]['crossed']
            print('Total vehicles passed: ',totalVehicles)
            print('Total time passed: ',timeElapsed)
            print('No. of vehicles passed per unit time: ',(float(totalVehicles)/float(timeElapsed)))
            
            # RL Model Performance Summary
            if rl_model is not None:
                print('=== RL MODEL PERFORMANCE ===')
                print('Model used for intelligent signal control')
                efficiency = (float(totalVehicles)/float(timeElapsed)) * 100
                print(f'Traffic efficiency: {efficiency:.2f}%')
                print('RL-based decisions made for adaptive signal timing')
            
            os._exit(1)

class Main:
    thread4 = threading.Thread(name="simulationTime",target=simulationTime, args=()) 
    thread4.daemon = True
    thread4.start()

    thread2 = threading.Thread(name="initialization",target=initialize, args=())
    thread2.daemon = True
    thread2.start()

    # Colours 
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Screensize 
    screenWidth = 1400
    screenHeight = 800
    screenSize = (screenWidth, screenHeight)

    # Setting background image
    background = pygame.image.load('images/mod_int.png')

    screen = pygame.display.set_mode(screenSize)
    pygame.display.set_caption("RL TRAFFIC SIMULATION")

    # Loading signal images and font
    redSignal = pygame.image.load('images/signals/red.png')
    yellowSignal = pygame.image.load('images/signals/yellow.png')
    greenSignal = pygame.image.load('images/signals/green.png')
    font = pygame.font.Font(None, 30)

    thread3 = threading.Thread(name="generateVehicles",target=generateVehicles, args=())
    thread3.daemon = True
    thread3.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()

        screen.blit(background,(0,0))
        for i in range(0,noOfSignals):
            if(i==currentGreen):
                if(currentYellow==1):
                    if(signals[i].yellow==0):
                        signals[i].signalText = "STOP"
                    else:
                        signals[i].signalText = signals[i].yellow
                    screen.blit(yellowSignal, signalCoods[i])
                else:
                    if(signals[i].green==0):
                        signals[i].signalText = "SLOW"
                    else:
                        signals[i].signalText = signals[i].green
                    screen.blit(greenSignal, signalCoods[i])
            else:
                if(signals[i].red<=10):
                    if(signals[i].red==0):
                        signals[i].signalText = "GO"
                    else:
                        signals[i].signalText = signals[i].red
                else:
                    signals[i].signalText = "---"
                screen.blit(redSignal, signalCoods[i])
        signalTexts = ["","","",""]

        for i in range(0,noOfSignals):  
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i],signalTimerCoods[i]) 
            displayText = vehicles[directionNumbers[i]]['crossed']
            vehicleCountTexts[i] = font.render(str(displayText), True, black, white)
            screen.blit(vehicleCountTexts[i],vehicleCountCoods[i])

        timeElapsedText = font.render(("Time Elapsed: "+str(timeElapsed)), True, black, white)
        screen.blit(timeElapsedText,(1100,50))
        
        # Display RL status and queue information
        if rl_model is not None:
            rlStatusText = font.render("RL MODEL: ACTIVE", True, (0, 255, 0), black)
        else:
            rlStatusText = font.render("RL MODEL: DISABLED", True, (255, 0, 0), black)
        screen.blit(rlStatusText,(1100,80))
        
        # Display current traffic analysis and priorities
        update_vehicle_queues()
        
        # Show vehicle counts for each direction
        traffic_info = []
        for i, direction in enumerate(['right', 'down', 'left', 'up']):
            vehicle_count, waiting_time = count_vehicles_in_direction(direction)
            traffic_info.append(f"{direction.upper()}: {vehicle_count}v/{waiting_time:.0f}s")
        
        traffic_text = font.render("Traffic: " + " | ".join(traffic_info), True, black, white)
        screen.blit(traffic_text, (50, 720))
        
        # Show priority direction
        most_congested, _ = get_most_congested_direction()
        priority_text = font.render(f"Priority Direction: {most_congested.upper()}", True, (255, 0, 0), white)
        screen.blit(priority_text, (50, 750))
        
        # Display next green direction and predicted time
        next_dir = directionNumbers[nextGreen]
        next_green_text = font.render(f"Next Green: {next_dir.upper()}", True, black, white)
        screen.blit(next_green_text, (1100, 110))

        for vehicle in simulation:  
            screen.blit(vehicle.currentImage, [vehicle.x, vehicle.y])
            vehicle.move()
        pygame.display.update()

if __name__ == "__main__":
    Main()