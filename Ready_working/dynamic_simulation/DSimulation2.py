# changing greentime but its variation of allocated greentime is very large 


import pygame
import time
import sys
import random
import threading
import os
import math

pygame.init()

# Default values of signal times
defaultRed = 150
defaultYellow = 5
defaultGreen = 20
defaultMinimum = 10
defaultMaximum = 60

signals = []
noOfSignals = 4
simTime = 300       # simulation time
timeElapsed = 0

currentGreen = 0   # Indicates which signal is green
nextGreen = (currentGreen+1)%noOfSignals
currentYellow = 0   # Indicates whether yellow signal is on or off 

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

# Red signal time at which cars will be detected at a signal
detectionTime = 5

# volume covered by vehicles
vehicleWeights = {
    'car': 1,
    'bus': 1,
    'truck': 1,  
    'rickshaw': 1,
    'bike': 1
}
 
# average speeds of vehicles
speeds = {
    'car':2.25,
    'bus':1.8,
    'truck':1.8,
    'rickshaw':2,
    'bike':2.5
}  

# Coordinates of start for each lane
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Coordinates of signal image, timer, and vehicle count
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
vehicleCountTexts = ["0", "0", "0", "0"]

# Dynamic timing display coordinates
densityCoods = [(480,190),(880,190),(880,530),(480,530)]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
rotationAngle = 3

# Gap between vehicles
gap = 15    # stopping gap
gap2 = 15   # moving gap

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
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        
        # Try to load vehicle images, fallback to colored rectangles
        try:
            path = "images/" + direction + "/" + vehicleClass + ".png"
            self.originalImage = pygame.image.load(path)
            self.currentImage = pygame.image.load(path)
        except:
            # Create colored rectangles as fallback
            if vehicleClass == 'car':
                size = (40, 20)
                color = (255, 0, 0)  # Red
            elif vehicleClass == 'bus':
                size = (60, 30)
                color = (0, 0, 255)  # Blue
            elif vehicleClass == 'truck':
                size = (50, 25)
                color = (0, 255, 0)  # Green
            elif vehicleClass == 'rickshaw':
                size = (35, 18)
                color = (255, 255, 0)  # Yellow
            else:  # bike
                size = (25, 15)
                color = (255, 0, 255)  # Magenta
                
            self.originalImage = pygame.Surface(size)
            self.originalImage.fill(color)
            self.currentImage = pygame.Surface(size)
            self.currentImage.fill(color)

        # Set proper starting positions and stop coordinates based on direction
        if(direction=='right'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().width - gap
            else:
                self.stop = defaultStop[direction]
            # Set new starting and stopping coordinate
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
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.currentImage.get_rect().width>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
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

# Initialization of signals with default values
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

# Enhanced dynamic timing calculation - FIXED
def calculateDynamicTiming(direction_num):
    """Calculate green light duration based on vehicle density and types"""
    # Convert direction number to direction string
    direction = directionNumbers[direction_num]
    weightedCount = 0

    # Count bikes in lane 0
    for vehicle in vehicles[direction][0]:
        if vehicle.crossed == 0:
            weightedCount += vehicleWeights[vehicle.vehicleClass]

    # Count other vehicles in lanes 1 and 2
    for i in range(1, 3):
        for vehicle in vehicles[direction][i]:
            if vehicle.crossed == 0:
                weightedCount += vehicleWeights[vehicle.vehicleClass]

    # Calculate time based on weighted vehicles and their service times
    greenTime = max(defaultMinimum, min(defaultMaximum, weightedCount * 2))
    return greenTime

# Set time according to enhanced formula
def setTime():
    try:
        greenTime = calculateDynamicTiming(nextGreen)
        signals[nextGreen].green = greenTime
        print(f'Set green time for direction {directionNumbers[nextGreen]}: {greenTime} seconds')
    except Exception as e:
        print(f"Error in setTime: {e}")
        signals[nextGreen].green = defaultGreen # Use default green time if calculation fails

def repeat():
    global currentGreen, currentYellow, nextGreen
    while(signals[currentGreen].green>0):
        printStatus()
        updateValues()
        # Dynamic timing calculation trigger
        if(signals[nextGreen].red==detectionTime):
            thread = threading.Thread(name="detection", target=setTime, args=())
            thread.daemon = True
            thread.start()
        time.sleep(1)
        
    currentYellow = 1
    vehicleCountTexts[currentGreen] = "0"
    
    # Reset stop coordinates of lanes and vehicles 
    for i in range(0,3):
        stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]
            
    while(signals[currentGreen].yellow>0):
        printStatus()
        updateValues()
        time.sleep(1)
        
    currentYellow = 0
    
    # Reset all signal times of current signal to default times
    signals[currentGreen].green = defaultGreen
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red = defaultRed
       
    currentGreen = nextGreen
    nextGreen = (currentGreen+1)%noOfSignals
    signals[nextGreen].red = signals[currentGreen].yellow+signals[currentGreen].green
    repeat()     

# Print the signal timers on cmd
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

# Update values of the signal timers after every second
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

# Enhanced vehicle generation with better distribution
def generateVehicles():
    while(True):
        vehicle_type = random.randint(0,4)
        if(vehicle_type==4):  # bikes go to lane 0
            lane_number = 0
        else:
            lane_number = random.randint(0,1) + 1  # other vehicles in lanes 1,2
            
        will_turn = 0
        if(lane_number==2):  # vehicles in lane 2 might turn
            temp = random.randint(0,4)
            if(temp<=2):
                will_turn = 1
            elif(temp>2):
                will_turn = 0
                
        # More realistic direction distribution
        temp = random.randint(0,999)
        direction_number = 0
        a = [300,550,750,1000]  # Adjusted probabilities for more realistic traffic
        if(temp<a[0]):
            direction_number = 0    # right
        elif(temp<a[1]):
            direction_number = 1    # down
        elif(temp<a[2]):
            direction_number = 2    # left
        elif(temp<a[3]):
            direction_number = 3    # up
            
        Vehicle(lane_number, vehicleTypes[vehicle_type], direction_number, directionNumbers[direction_number], will_turn)
        
        # Variable spawn time based on traffic density
        current_traffic = sum([len(vehicles[direction][lane]) for direction in directionNumbers.values() for lane in range(3)])
        if current_traffic > 30:  # Reduce spawning if too much traffic
            time.sleep(random.uniform(1.0, 2.0))
        else:
            time.sleep(random.uniform(0.5, 1.0))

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
            
            # Calculate efficiency metrics
            total_green_time = sum([signals[i].totalGreenTime for i in range(noOfSignals)])
            print('Total green time used: ',total_green_time)
            print('Average vehicles per green second: ',float(totalVehicles)/float(total_green_time) if total_green_time > 0 else 0)
            os._exit(1)

def getCurrentTrafficDensity():
    """Get current traffic density for each direction (weighted by vehicle type)"""
    densities = {}
    for i in range(noOfSignals):
        direction = directionNumbers[i]
        waiting_vehicles = 0
        for lane in range(3):
            for vehicle in vehicles[direction][lane]:
                if vehicle.crossed == 0:
                    waiting_vehicles += vehicleWeights[vehicle.vehicleClass]
        densities[direction] = waiting_vehicles
    return densities

class Main:
    thread4 = threading.Thread(name="simulationTime",target=simulationTime, args=()) 
    thread4.daemon = True
    thread4.start()

    thread2 = threading.Thread(name="initialization",target=initialize, args=())
    thread2.daemon = True
    thread2.start()

    # Colors 
    black = (0, 0, 0)
    white = (255, 255, 255)
    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)

    # Screen size 
    screenWidth = 1400
    screenHeight = 800
    screenSize = (screenWidth, screenHeight)

    screen = pygame.display.set_mode(screenSize)
    pygame.display.set_caption("Smart Traffic Signal Simulation - Dynamic Timing")

    # Try to load background and signals, create fallbacks if needed
    try:
        background = pygame.image.load('images/mod_int.png')
        redSignal = pygame.image.load('images/signals/red.png')
        yellowSignal = pygame.image.load('images/signals/yellow.png')
        greenSignal = pygame.image.load('images/signals/green.png')
    except:
        # Create simple background and signals
        background = pygame.Surface(screenSize)
        background.fill((50, 50, 50))  # Dark gray
        
        # Draw simple intersection
        pygame.draw.rect(background, (100, 100, 100), (500, 300, 400, 200))  # Horizontal road
        pygame.draw.rect(background, (100, 100, 100), (600, 200, 200, 400))  # Vertical road
        
        redSignal = pygame.Surface((50, 50))
        redSignal.fill(red)
        yellowSignal = pygame.Surface((50, 50))
        yellowSignal.fill((255, 255, 0))
        greenSignal = pygame.Surface((50, 50))
        greenSignal.fill(green)

    font = pygame.font.Font(None, 30)
    smallFont = pygame.font.Font(None, 20)

    thread3 = threading.Thread(name="generateVehicles",target=generateVehicles, args=())
    thread3.daemon = True
    thread3.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        screen.blit(background,(0,0))
        
        # Display signals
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

        # Display signal timer, vehicle count, and density info
        densities = getCurrentTrafficDensity()
        for i in range(0,noOfSignals):  
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i], signalTimerCoods[i]) 
            
            displayText = vehicles[directionNumbers[i]]['crossed']
            vehicleCountTexts[i] = font.render(str(displayText), True, black, white)
            screen.blit(vehicleCountTexts[i], vehicleCountCoods[i])
            
            # Display current waiting vehicles (density)
            direction = directionNumbers[i]
            densityText = smallFont.render(f"Waiting: {densities[direction]}", True, blue, white)
            screen.blit(densityText, densityCoods[i])

        # System information
        timeElapsedText = font.render(("Time Elapsed: "+str(timeElapsed)), True, black, white)
        screen.blit(timeElapsedText,(1100,50))
        
        totalVehicles = sum([len(vehicles[direction][lane]) for direction in directionNumbers.values() for lane in range(3)])
        totalText = font.render(f"Total Vehicles: {totalVehicles}", True, black, white)
        screen.blit(totalText,(1100,80))
        
        # Current green direction
        directions = ["Right →", "Down ↓", "Left ←", "Up ↑"]
        currentText = font.render(f"Current: {directions[currentGreen]}", True, green, black)
        screen.blit(currentText,(1100,110))
        
        # System status
        statusText = smallFont.render("Smart Traffic Control: ACTIVE", True, green, black)
        screen.blit(statusText,(1100,140))
        
        # Show next green timing
        nextDirection = directions[nextGreen]
        nextText = smallFont.render(f"Next: {nextDirection} in {signals[currentGreen].green + signals[currentGreen].yellow}s", True, black, white)
        screen.blit(nextText,(1100,170))

        # Display the vehicles - FIXED to handle sprite removal safely
        vehicles_to_remove = []
        for vehicle in simulation:
            # Check if vehicle is still valid and within screen bounds
            if hasattr(vehicle, 'currentImage') and hasattr(vehicle, 'x') and hasattr(vehicle, 'y'):
                # Remove vehicles that have moved far off screen
                if (vehicle.x < -100 or vehicle.x > screenWidth + 100 or 
                    vehicle.y < -100 or vehicle.y > screenHeight + 100):
                    vehicles_to_remove.append(vehicle)
                else:
                    try:
                        screen.blit(vehicle.currentImage, [vehicle.x, vehicle.y])
                        vehicle.move()
                    except Exception as e:
                        print(f"Error rendering vehicle: {e}")
                        vehicles_to_remove.append(vehicle)
            else:
                vehicles_to_remove.append(vehicle)
        
        # Remove invalid vehicles from simulation
        for vehicle in vehicles_to_remove:
            simulation.remove(vehicle)
            
        pygame.display.update()

Main()