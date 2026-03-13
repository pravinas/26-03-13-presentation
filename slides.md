% Robotic Collision Checking: EDGE Representation
% **Pravi Samaratunga**, Toluwa Odemuyiwa, Sabrina Neuman
% March 13, 2026

# Overview

$$a_b$$

## Motivation
Abstractly: CC is necessary to avoid catastrophic failures.

CC is a bottleneck for MP. (Show Radhika's graphs)

What problems are we trying to solve by accelerating CC?

## Why EDGE?


# Motion Planning
high level description of what is involved

mention SBMP algs (RRT, PRM, etc)

# Collision Checking

what is cc

# Example Arm

![UR15 Arm](img/ur15-kinematicoverview.png) | example of robot arm in collision and not in collision
 | trying to detect if any part of this robot arm is going to hit an obstacle

-

# Related Work
There's beginning to be interest in accelerating CC in arch+robo communities

- shah et al [ISCA]
- MiM [ICRA or something]
- Murray et al[both RSS and MICRO]
- RMC [ASPLOS]

# Algorithm Breakdown

Go back and forth between code and building up einsum

# Whole Reference Code

```python

import numpy as np
from math import pi, sin, cos

###########
## SETUP ##
###########

# Configuration space is an implicit N-dimensional tensor
# For the UR15 example worked through below, N=6
# Each component is constrained to be -pi to pi
NUM_DOF = 6
c_space_step_size = 2*pi/256 # Chosen arbitrarily to make a 256x256x256x256x256x256 tensor

# Obstacle tensor is in 3D space. 
# Initializing with a mostly empty space but placing one big rectangle obst in it.
obsts = np.zeros((2**16,2**16,2**16)) # 0 = no obst, 1 = obst
obsts[4000:14000, 3000:7000, 55000:60000] = 1
obst_origin = [2**15, 2**15, 2**15] # The index of the geometric origin
obst_scale = 3.0/2**16 # The physical space between indices

########################
## FORWARD KINEMATICS ##
########################

#DH Parameters: Information needed for forward kinematics
class DH:
    # These parameters are given by the manufacturer.
    def __init__(self, a, d, alpha):
        self.a = a
        self.d = d
        self.alpha = alpha

    def transform_matrix(self, theta):
        # The top-left 3x3 is a rotation matrix between coordinate frames
        # The top-right 3x1 column is a translation vector
        # The bottom row makes multiplication work?? idk
        return np.array([[cos(theta), -sin(theta)*cos(self.alpha),  sin(theta)*sin(self.alpha), self.a*cos(theta)],
                         [sin(theta),  cos(theta)*cos(self.alpha), -cos(theta)*sin(self.alpha), self.a*sin(theta)],
                         [0         ,  sin(self.alpha)           ,  cos(self.alpha)           , self.d           ],
                         [0         , 0                          ,  0                         , 1                ]])

# using the data from the manufacturer because it's related to the physical dimensions of the robot: 
# https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
# for the UR15 (a fairly common research robot)
joint_params = [DH(0, 0.2186, pi/2),
                DH(-0.6475, 0, 0),
                DH(-0.5164, 0, 0),
                DH(0, 0.1824, pi/2),
                DH(0, 0.1361, -pi/2),
                DH(0, 0.1434, 0)]

def forward_kinematics(cspace_point, base_link_pos = [0.0, 0.0, 0.0]):
    """ Convert cspace_point to a physical point in 3D space.

    cspace_point -- the N-dimensional vector to be converted in configuration space
    base_link_pos -- position of the base of the robot in physical 3-space

    Also makes use of the joint_params matrix described above.
    
    Returns list of N 3-vectors, describing where the joints are located in space.
    """
    transform = np.identity(4)
    transform.put([3,7,11], base_link_pos) #[3,7,11] corresponds to the translation vector on the right of the matrix
    joint_positions = [base_link_pos]
    for params, theta in zip(joint_params, cspace_point):
        transform = transform @ params.transform_matrix(theta)
        joint_positions.append(transform[0:3,3]) # transform[0:3,3] corresponds to the joint position (first three rows, last column)

    return joint_positions # a list of XYZ vectors corresponding to joint positions in physical space, in this example, a 6x3 matrix
    # "forward kinematics" often means returning just the end effector position (the last joint on that list), but we need the positions of all joints

##########################
## COLLISION GEOMETRIES ##
##########################

# Doing a slightly more involved geometric model using capsules (swept spheres)
# https://kayacang.com/posts/capsules

dist2 = lambda x, y: np.dot(x-y,x-y)

def dist_to_segment_squared(point, a, b):
    l2 = dist2(a, b)
    if l2 == 0: return dist2(point, a)
    t = np.dot(point-a, b-a)
    if t < 0: return dist2(point, a)
    if t > l2: return dist2(point, b)
    t = t/l2
    return dist2(point, a +  t * (b-a))

def capsule_collide(a, b, obstacles, r=0.1, step_size=1.0): #This is our bear trap
    """ Given a pair of joint locations, see if described capsule collides with obstacles.
    A capsule is like a cylinder but with hemispheres on the ends.
    """
    # r is capsule radius in meters. All UR15 links have radius < 0.06m so 0.1 is safe.
    collides_with_point = lambda point: dist_to_segment_squared(point, a,b) < r*r
    return np.any(map(collides_with_point, map(obst_index_to_position, obstacles.indices(3))))

# unused for now, but may be useful later for interfacing with FOAM/CAPTrees/VAMP
def sphere_collide(o, r, obstacles):
    collides_with_point = lambda point: dist2(o, point) < r*r
    return np.any(map(collides_with_point, map(obst_index_to_position, obstacles.indices(3))))

####################
## MISC UTILITIES ##
####################

def make_line(a, b, scale_factor=obst_scale):
    """ Returns a list of points between a and b. """
    # in c-space, does NOT return the shortest path, however, constrains joint angles to pass through 0.
    # conveniently, that looks a lot like a euclidean line
    # number of steps determined by the maximum absolute difference across dimensions
    max_diff = np.max(np.abs(b - a))
    # ensure at least 1 step; we want an integer number of points
    num_steps = int(np.ceil(max_diff / float(scale_factor)))
    # If num_steps is 0 (shouldn't happen because a != b), ensure at least 1
    num_steps = max(1, num_steps)

    # Create points at fractions 0, 1/num_steps, 2/num_steps, ..., (num_steps-1)/num_steps
    # If you want to include endpoint b, use num_steps+1 and linspace; original description looked like excluding endpoint.
    k = np.linspace(0.0, 1.0, num_steps, endpoint=False)
    points = a + np.outer(k, (b - a))
    return points

def obst_index_to_position(index): 
    # Kinda need to pass around more parameters for this, but it's a hack. Obstacle things are known at compile time anyway.
    return (index - obst_origin) * obst_scale

##########################
## MAIN COLLISION CHECK ##
##########################

def collision_check(start_pose, goal_pose, obstacles=obsts):
    # start_pose & goal_pose are specific points/indices (in c-space)
    # obsts is a Boolean 3D tensor to represent obstacles (in physical space)

    # linearly extrapolate set of points between start and goal
    motion = make_line(start_pose, goal_pose, c_space_step_size) # interpolate temporally in configuration-space
    # motion is an 6 dimensional tensor with N elements where each element is a pose

    for pose in motion: 
        joints = forward_kinematics(pose) #transforms from c-space to physical space (3d)
        #joints is a 6x3 tensor (Assuming 6D c-space)

        for i in range(len(joints)-1):
            # Represent connection between joint positions as a series of capsules (swept spheres)
            if capsule_collide(joints[i], joints[i+1], obstacles): #because we exit early, we know this needs a Bear Trap Function in the EDGE expression
                return True
    return False

if __name__=="__main__":
    # We want to input two points in configuration space, and check if all points in between are collision-free.
    start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] #6DOF system
    goal  = [pi/6,pi/6,pi/6,pi/6,pi/6,pi/6,pi/6]
    collision_check(start, goal)

```

# Collision Check Code

```python
##########################
## MAIN COLLISION CHECK ##
##########################

def collision_check(start_pose, goal_pose, obstacles=obsts):
    # start_pose & goal_pose are specific points/indices (in c-space)
    # obsts is a Boolean 3D tensor to represent obstacles (in physical space)

    # linearly extrapolate set of points between start and goal
    motion = make_line(start_pose, goal_pose, c_space_step_size) # interpolate temporally in configuration-space
    # motion is an 6 dimensional tensor with N elements where each element is a pose

    for pose in motion: 
        joints = forward_kinematics(pose) #transforms from c-space to physical space (3d)
        #joints is a 6x3 tensor (Assuming 6D c-space)

        for i in range(len(joints)-1):
            # Represent connection between joint positions as a series of capsules (swept spheres)
            if capsule_collide(joints[i], joints[i+1], obstacles): #because we exit early, we know this needs a Bear Trap Function in the EDGE expression
                return True
    return False

if __name__=="__main__":
    # We want to input two points in configuration space, and check if all points in between are collision-free.
    start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] #6DOF system
    goal  = [pi/6,pi/6,pi/6,pi/6,pi/6,pi/6,pi/6]
    collision_check(start, goal)
```

# Linear Interpolation

# forward kinematics

# geometric collision check

# numbers & data
- OI: try to put together a roofline for a hypothetical/specific processor if enough info. compare to eyeriss.

- number of tensors needed for calculations.

- size of working set/data inputs

- basic comparison to known accelerators (eyeriss)

# future work/problems
- something about octrees/data representation for obstacles: why is a naive tensor representation insufficient? format is important.

- What is similar/different between sparse tensor algebra for NNs vs occupancy checking in robotics?

- building an accelerator
