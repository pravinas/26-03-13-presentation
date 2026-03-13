% Robotic Collision Checking: EDGE Representation
% **Pravi Samaratunga**, Toluwa Odemuyiwa, Sabrina Neuman
% March 13, 2026

# Overview

## Motivation

<div class="row">

![Motion Planning (h/t Akshay Kumar @ Control.com)](img/motion-planning.jpg){ width=600px }

![Collision Checking Bottlenecks (h/t Radhika Ghosal preprint)](img/sts-stats.png){ width=600px }

![Catastrophic Collision (h/t Yun 2022 et al)](img/collision-avoidance.png){ width=600px }

</div>

::: notes
TODO: Clean up and expand
Robot motion planning
Robots are useful tools, but they can often be both delicate and dangerous. In order to avoid major breakdowns, collision checking.
CC is a bottleneck for MP. (Show Radhika's graphs)
What problems are we trying to solve by accelerating CC?
have to move through space
:::

# Overview

## Motivation

![Collision Checking Bottlenecks (h/t Radhika Ghosal preprint)](img/sts-stats.png){ width=800px }

![MotionBenchMaker Dataset](img/mbm.png){ width=600px }


# Why EDGE?

Obstacles are represented as **occupancy grids** with high levels of **structured sparsity**.

::: notes
There can often be on the order of 300K-1M data points in a point cloud.
:::

The solution the robotics community has landed on is **Octrees** - a k-d tree representation of spatially organized data.

![Octree diagram (h/t Korea Computer Graphics Journal)](img/octree.gif)

# Motion Planning


<div class="row">
![Probabalistic Roadmap (PRM)](img/prm.png)

![Rapidly-Exploring Random Trees (RRT\*)](img/rrt.png)
</div>

<div class="figcaption">Both images from mathworks</div>

::: notes
high level description of what is involved

mention SBMP algs (RRT, PRM, etc)

some examples of motion planning algorithms.
Emphasize that there are different ways to get from start to end goal
:::

# Prior Work - Murray 2016

![PRM Acceleration](img/murray_prm.png)

# Prior Work - Shah 2023

![Robot Arm Path -- Are there collisions?](img/shah_collisions.png)

![Planning in C-Space](img/shah_2023_cc_cspace.png)

::: notes
shah found parallelism

# Prior Work - Neuman 2021

![Calculating FK with Limb Topology](img/neuman.png)

::: notes
# Collision Checking

![Catastrophic Collision (h/t Yun 2022 et al)](img/collision-avoidance.png){ width=600px }

TODO: explainer on what is cc
:::

# Configuration Space

For the following einsum, an important concept is the conversion between **configuration space** and **physical space**. 

The configuration space is the list of values (in the following example, joint angles) that specifies the configuration of the robot. It is typically a higher dimension than physical space, since there are many ways the arm can bend while keeping the end effector (the "hand" of the arm) in the same 3D location.

::: notes

c-space vs physical space. mapping is important.

:::


# Example Arm

<div style="align:center">
![UR15 Arm Schematic](img/ur15-kinematicoverview.png) 
</div>

::: notes
example of robot arm in collision and not in collision

trying to detect if any part of this robot arm is going to hit an obstacle

TODO: clean up


# Related Work

There's beginning to be interest in accelerating CC in arch+robo communities

- shah et al [ISCA]
- MiM [ICRA or something]
- Murray et al[both RSS and MICRO]
- RMC [ASPLOS]

:::

# Algorithm Breakdown

- `make_line`: Linearly interpolate from the start <br /> pose to the end pose
- `forward_kinematics`: Translate joint positions <br /> from poses in  coordinate space to points in <br /> 3D (physical) space.
- `capsule_collide`: Run a geometric collision <br /> check assuming that the robot limbs can be <br /> approximated by capsules of a specified radius.

```{.python .numberLines startFrom=138 #mainCC}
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
            if capsule_collide(joints[i], joints[i+1], obstacles): 
                #because we exit early, we know this needs a Bear Trap Function in the EDGE expression
                return True
    return False

if __name__=="__main__":
    # We want to input two points in configuration space, and check if all points in between are collision-free.
    start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] #6DOF system
    goal  = [pi/6,pi/6,pi/6,pi/6,pi/6,pi/6,pi/6]
    collision_check(start, goal)
```

# `make_line` Einsum Summary

## Inputs

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Start point of motion in configuration space (may remain stationary in implementation)}} \\
START^{D=DOF} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
&\scriptstyle{\quad \triangleright \text{End point of motion in configuration space}} \\
GOAL^{D=DOF} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
\end{aligned}
$$

## Parameters

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Units in configuration space represented by an increase in tensor index (must be nonzero)}} \\
SCALE\_FACTOR &\rightarrow \text{Float} = \langle \text{user-defined} \rangle \\
\end{aligned}
$$

## Outputs

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Construct interpolated path point}} \\
PATH\_CS_{d,n} &= START_{d} + PROP\_DIFF_{d,n} \\
\end{aligned}
$$

# `make_line` Python

```{.python .numberLines startFrom=113 #makeline-py}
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
```

# `make_line` Einsum

$$
\begin{aligned}
&\triangleright \textbf{Einsum} \\
&\scriptstyle{\quad \triangleright \text{Compute per-dimension displacement}} \\
DIFF_{d} &= GOAL_{d} - START_{d} \\
&\scriptstyle{\quad \triangleright \text{Compute largest absolute displacement}} \\
MAX\_DIFF &= DIFF_{d} :: \bigvee \,\mathrm{absmax} \\
&\scriptstyle{\quad \triangleright \text{Determine number of interpolation steps}} \\
K &= MAX\_DIFF \div SCALE\_FACTOR \\
&\scriptstyle{\quad \triangleright \text{Compute normalized position for step } n} \\
PROP\_VALS_{n} &= n \div K \\
&\scriptstyle{\quad \triangleright \text{Scale displacement by normalized position}} \\
PROP\_DIFF_{d,n} &= DIFF_{d} \times PROP\_VALS_{n} \\
&\scriptstyle{\quad \triangleright \text{Construct interpolated path point}} \\
PATH\_CS_{d,n} &= START_{d} + PROP\_DIFF_{d,n} \\
JOINTS_{n, d, x} &= FORWARD\_KINEMATICS(PATH\_CS_{d,n}) \\
\end{aligned}
$$

::: notes 
n vs K -- input value?
:::

# `forward_kinematics` Einsum Summary

## Inputs

$$
PATH\_CS_{d,n} \text{ from make\_line}
$$


## Parameters

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Denavit-Hartenberg parameters. Given by manufacturer of robot and used for calculating FK}} \\
DH^{J=DOF,P=3} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
&\scriptstyle{\quad \triangleright \text{Location of the base of the robot in 3D space}} \\
BASE\_LINK\_POSITION^{C=3} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
\end{aligned}
$$

## Outputs

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Joint positions produced by forward kinematics}} \\
JOINTS^{N \equiv K, D=DOF,\,X=3} &\rightarrow \text{Float, empty} = 0 \\
\end{aligned}
$$

For the guts of this einsum, while we've hacked our way through one approach, there are several different ways to go about it, and I'm not satisfied with the einsum we have.

# `forward_kinematics` Code

```{.python #fkcode}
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
``` 

::: notes
At this time, I'm not planning to go too in-depth with fk so this is probably enough. I think I won't show the einsum.
:::


# `capsule_collide` Einsum Summary

## Inputs

$$JOINTS_{n,k,d,x} \text{ from FK}$$

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{list of obstacle points to check for collisions against}} \\
OBS^{X \equiv 3, L} &\rightarrow \text{Float, empty} = 0 \\
&\scriptstyle{\quad \triangleright \text{Radius of cylinder to assume robot arm width.}} \\
R &\rightarrow \text{Float} \\
\end{aligned}
$$

## Outputs

$$
\begin{aligned}
&\scriptstyle{\quad \triangleright \text{Is the path from START to GOAL collision free?}} \\
VALID\_PATH &\rightarrow \text{Boolean}\\
\end{aligned}
$$

# `capsule_collide` Code

```{.python #capcolcod}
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
```

::: notes

CONTINUOUS TENSOR ABSTRACTION

hyperrectangular boxes are very easy to represent

look at signed distance field representations -- are there easier mathematical representations? is the robot about to intersect with itself?

putting the coordinates in physical space into the values forces a sort of quantization.

think beyond the piecewise constant restriction in the continuous tensor abstraction


axelforge timeloop successor
:::

# `capsule_collide` Einsum

![Capsule-Point Collision (h/t IMSTK)](img/capsuleToPoint.png)

$$
\begin{aligned}
&\scriptstyle{\text{CAPSULE COLLIDE APPLIED TO ALL POSES/JOINTS}} \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } A \text{ to } B} \\
AB^{X}_{n,d,x} &= JOINTS_{n,d,x} - JOINTS_{n,d+1,x} \\
&\scriptstyle{\quad \triangleright \text{Compute squared length of segment } AB} \\
L2\_AB_{n,d} &= AB_{n,d,x} \times AB_{n,d,x} :: \bigvee + \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } A \text{ to each point } OBS_l} \\
OBS\_A^{X,L}_{n,d,x,l} &= OBS_{x,l} - JOINTS_{n,d,x} \\
&\scriptstyle{\quad \triangleright \text{Compute projection numerator}} \\
T^{L}_{n,d,l} &= OBS\_A_{n,d,x,l} \times (\text{-}BA_{n,d,x}) :: \bigvee + \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } B \text{ to each point } OBS_l} \\
OBS\_B^{X,L}_{n,d,x,l} &= OBS_{x,l} - JOINTS_{n,d+1,x} \\
&\scriptstyle{\quad \triangleright \text{Compute proportional displacement along the segment}} \\
PROP^{X,L}_{n,d,x,l} &= (T_{n,d,l} \div L2\_AB_{n,d}) \times BA_{n,d,x} \\
&\scriptstyle{\quad \triangleright \text{Reconstruct projected point on segment}} \\
AB\_PROP^{X,L}_{n,d,x,l} &= JOINTS_{n,d,x} + PROP_{n,d,x,l} \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } OBS_l \text{ to projection on } AB} \\
OBS\_BA^{X,L}_{n,d,x,l} &= OBS_{x,l} - AB\_PROP_{n,d,x,l} \\
&\scriptstyle{\quad \triangleright \text{Compute squared distance from } OBS_l \text{ to the capsule segment}} \\
L2PAB_{n,d,l} &=
\begin{cases}
OBS\_A_{n,d,x,l} \times OBS\_A_{n,d,x,l} :: \bigvee + && L2\_AB_{n,d} \equiv 0 \;|\; T_{n,d,l} < 0 \\
OBS\_B_{n,d,x,l} \times OBS\_B_{n,d,x,l} :: \bigvee + && T_{n,d,l} > L2\_AB_{n,d} \\
OBS\_BA_{n,d,x,l} \times OBS\_BA_{n,d,x,l} :: \bigvee + && \text{o/w}
\end{cases} \\
&\scriptstyle{\quad \triangleright \text{Compute squared capsule radius}} \\
RSQ &= R \times R \\
&\scriptstyle{\quad \triangleright \text{Check if any point lies inside the capsule}} \\
COLLIDEFREE_{n,d} &= L2PAB_{n,d,l} < RSQ :: \bigvee (ANY)\\
VALID\_PATH &= COLLIDEFREE_{n,d} :: \bigvee \text{AND}(\cap)
\end{aligned}
$$

# Roofline Plot

![Roofline Plot (h/t Toluwa)](img/roofline-plot.png)

# future work/problems

- something about octrees/data representation for obstacles: why is a naive tensor representation insufficient? format is important.

- What is similar/different between sparse tensor algebra for NNs vs occupancy checking in robotics?

- building an accelerator

::: notes
TODO: clean up slide
:::

# Discussion

Any questions?

# Whole Reference Code

```{.python .numberLines #whole-cc-pseudo}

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

# Whole Einsum

$$
\begin{aligned}
&\triangleright \text{Tensors} \\
&\scriptstyle{\quad \triangleright \text{Start point of motion in configuration space (may remain stationary in implementation)}} \\
START^{D=DOF} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
&\scriptstyle{\quad \triangleright \text{End point of motion in configuration space}} \\
GOAL^{D=DOF} &\rightarrow \text{Float, dense} = \langle \text{user-defined} \rangle \\
&\scriptstyle{\quad \triangleright \text{Output path of } K \text{ configuration-space points}} \\
PATH\_CS^{D=DOF,\, N \equiv K} &\rightarrow \text{Float, empty} = 0 \\
&\scriptstyle{\quad \triangleright \text{Difference between start and goal points}} \\
DIFF^{D=DOF} &\rightarrow \text{Float, empty} = 0 \\
&\scriptstyle{\quad \triangleright \text{Number of interpolation steps}} \\
K &\rightarrow \text{Integer} \\
&\scriptstyle{\quad \triangleright \text{Largest magnitude difference in } DIFF} \\
MAX\_DIFF &\rightarrow \text{Float} \\
&\scriptstyle{\quad \triangleright \text{Proportional difference along the path}} \\
PROP\_DIFF^{D=DOF,\, N \equiv K} &\rightarrow \text{Float, empty} = 0 \\
&\scriptstyle{\quad \triangleright \text{Units in configuration space represented by an increase in tensor index (must be nonzero)}} \\
SCALE\_FACTOR &\rightarrow \text{Float} = \langle \text{user-defined} \rangle \\
&\scriptstyle{\quad \triangleright \text{Intermediate proportional values}} \\
PROP\_VALS^{N \equiv K} &\rightarrow \text{Float, empty} = 0 \\
&\scriptstyle{\quad \triangleright \text{Joint positions produced by forward kinematics}} \\
JOINTS^{N \equiv K, D=DOF,\,X=3} &\rightarrow \text{Float, empty} = 0 \\
\\
&\triangleright \textbf{Einsum} \\
&\scriptstyle{\quad \triangleright \text{Compute per-dimension displacement}} \\
DIFF_{d} &= GOAL_{d} - START_{d} \\
&\scriptstyle{\quad \triangleright \text{Compute largest absolute displacement}} \\
MAX\_DIFF &= DIFF_{d} :: \bigvee \,\mathrm{absmax} \\
&\scriptstyle{\quad \triangleright \text{Determine number of interpolation steps}} \\
K &= MAX\_DIFF \div SCALE\_FACTOR \\
&\scriptstyle{\quad \triangleright \text{Compute normalized position for step } n} \\
PROP\_VALS_{n} &= n \div K \\
&\scriptstyle{\quad \triangleright \text{Scale displacement by normalized position}} \\
PROP\_DIFF_{d,n} &= DIFF_{d} \times PROP\_VALS_{n} \\
&\scriptstyle{\quad \triangleright \text{Construct interpolated path point}} \\
PATH\_CS_{d,n} &= START_{d} + PROP\_DIFF_{d,n} \\
JOINTS_{n, d, x} &= FORWARD\_KINEMATICS(PATH\_CS_{d,n}) \\
\\
&\scriptstyle{\text{CAPSULE COLLIDE APPLIED TO ALL POSES/JOINTS}} \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } A \text{ to } B} \\
AB^{X}_{n,d,x} &= JOINTS_{n,d,x} - JOINTS_{n,d+1,x} \\
&\scriptstyle{\quad \triangleright \text{Compute squared length of segment } AB} \\
L2\_AB_{n,d} &= AB_{n,d,x} \times AB_{n,d,x} :: \bigvee + \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } A \text{ to each point } OBS_l} \\
OBS\_A^{X,L}_{n,d,x,l} &= OBS_{x,l} - JOINTS_{n,d,x} \\
&\scriptstyle{\quad \triangleright \text{Compute projection numerator}} \\
T^{L}_{n,d,l} &= OBS\_A_{n,d,x,l} \times (\text{-}BA_{n,d,x}) :: \bigvee + \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } B \text{ to each point } OBS_l} \\
OBS\_B^{X,L}_{n,d,x,l} &= OBS_{x,l} - JOINTS_{n,d+1,x} \\
&\scriptstyle{\quad \triangleright \text{Compute proportional displacement along the segment}} \\
PROP^{X,L}_{n,d,x,l} &= (T_{n,d,l} \div L2\_AB_{n,d}) \times BA_{n,d,x} \\
&\scriptstyle{\quad \triangleright \text{Reconstruct projected point on segment}} \\
AB\_PROP^{X,L}_{n,d,x,l} &= JOINTS_{n,d,x} + PROP_{n,d,x,l} \\
&\scriptstyle{\quad \triangleright \text{Compute displacement from } OBS_l \text{ to projection on } AB} \\
OBS\_BA^{X,L}_{n,d,x,l} &= OBS_{x,l} - AB\_PROP_{n,d,x,l} \\
&\scriptstyle{\quad \triangleright \text{Compute squared distance from } OBS_l \text{ to the capsule segment}} \\
L2PAB_{n,d,l} &=
\begin{cases}
OBS\_A_{n,d,x,l} \times OBS\_A_{n,d,x,l} :: \bigvee + && L2\_AB_{n,d} \equiv 0 \;|\; T_{n,d,l} < 0 \\
OBS\_B_{n,d,x,l} \times OBS\_B_{n,d,x,l} :: \bigvee + && T_{n,d,l} > L2\_AB_{n,d} \\
OBS\_BA_{n,d,x,l} \times OBS\_BA_{n,d,x,l} :: \bigvee + && \text{o/w}
\end{cases} \\
&\scriptstyle{\quad \triangleright \text{Compute squared capsule radius}} \\
RSQ &= R \times R \\
&\scriptstyle{\quad \triangleright \text{Check if any point lies inside the capsule}} \\
COLLIDEFREE_{n,d} &= L2PAB_{n,d,l} < RSQ :: \bigvee (ANY)\\
VALID\_PATH &= COLLIDEFREE_{n,d} :: \bigvee \text{AND}(\cap)
\end{aligned}
$$

::: notes
# TODO

- OI: try to put together a roofline for a hypothetical/specific processor if enough info. compare to eyeriss.

- number of tensors needed for calculations.

- size of working set/data inputs

- basic comparison to known accelerators (eyeriss)
:::
