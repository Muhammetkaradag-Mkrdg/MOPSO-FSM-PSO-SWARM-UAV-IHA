# MOPSO-FSM-PSO-SWARM-UAV-IHA

Energy-constrained UAV swarm mission management framework for **moving target tracking, target confirmation, safety-aware coordination, and logistics-aware decision making** using **FSM (Finite State Machine)** and **MOPSO (Multi-Objective Particle Swarm Optimization)**.

---

## Overview

This project focuses on the development of a **multi-UAV swarm mission management system** for tracking and confirming moving targets under **energy, safety, and coordination constraints**.

Instead of treating the problem as only a path planning or target following task, this study models it as a **multi-objective optimization problem** that jointly considers:

- target detection and tracking
- target confirmation
- area coverage
- inter-UAV safety
- obstacle avoidance
- battery-aware return decisions
- resupply logistics
- swarm cohesion and mission continuity

The system is built around a **Finite State Machine (FSM)** and optimized through **MOPSO**, while different versions explore how the swarm behavior changes under different optimization and control settings.

---

## Problem Definition

A UAV swarm operating in a shared mission area must:

- detect and track moving targets
- maintain confirmation service on targets
- preserve safe distances from targets, obstacles, and other UAVs
- manage limited battery capacity
- decide when to continue mission, return, resupply, or loiter
- balance mission success with sustainability and safety

This creates a highly coupled **multi-objective decision problem** in which improving one metric may degrade another. For example:

- stronger target pressure may improve confirmation quality but increase energy cost
- higher safety margins may reduce risk but also reduce mission intensity
- more coverage may weaken target service continuity

---

## Main Contributions

This repository presents a swarm architecture that combines:

1. **FSM-based mission management**
2. **behavior-based swarm control**
3. **multi-objective optimization with MOPSO**
4. **safety enforcement through hard constraints**
5. **energy and logistics-aware mission transitions**
6. **version-based iterative engineering development**

The project is not only a final solution, but also a **progressive experimental framework** showing how different swarm behaviors emerge from different parameter regimes.

---

## Mission States

Each UAV operates under one of the following mission states:

- **SEARCH** – exploration and area coverage
- **TRACK** – active target tracking
- **CONFIRM** – stronger and more stable target service
- **RETURN** – battery-aware return to base/resupply point
- **RESUPPLY** – refueling/recharging phase
- **LOITER** – safe waiting state when immediate tasking is not appropriate

These states are not static. They are dynamically selected according to:

- target visibility
- target demand
- battery level
- distance to supply points
- safety margins
- current swarm distribution
- mission pressure and confirmation debt

---

## System Architecture

The project uses a layered architecture:

### 1. Mission Management Layer
FSM-based decision structure controlling state transitions between SEARCH, TRACK, CONFIRM, RETURN, RESUPPLY, and LOITER.

### 2. Behavior Generation Layer
Each UAV movement is generated through weighted combinations of behavioral vectors such as:

- separation
- alignment
- cohesion
- target attraction
- obstacle avoidance
- coverage drive
- return-to-base tendency
- orbit/stand-off regulation
- formation preservation

### 3. Optimization Layer
The weights of the behavioral components are optimized using **MOPSO** to balance multiple mission objectives.

---

## Mathematical Control Structure

For each UAV, the control input is modeled as a weighted combination of behavioral components:

\[
u_i =
w_{sep} f_{sep} +
w_{align} f_{align} +
w_{coh} f_{coh} +
w_{target} f_{target} +
w_{obst} f_{obst} +
w_{cover} f_{cover} +
w_{return} f_{return} +
w_{orbit} f_{orbit} +
w_{form} f_{form}
\]

Where:

- \( f \) terms represent behavior vectors
- \( w \) terms represent optimized weights
- \( u_i \) is the final control input for UAV \( i \)

This allows the swarm to react not to a single objective, but to a balanced mixture of mission, safety, and logistics requirements.

---

## Safety Mechanisms

Safety is treated as a **core system principle**, not as a secondary metric.

Implemented safety concepts include:

- inter-UAV safe separation
- obstacle avoidance buffers
- target stand-off regulation
- **hard inner band** for strict target safety distance
- hard safety projection for invalid candidate motions
- collision and unsafe proximity penalties

This means that even if optimization pushes the system toward more aggressive target behavior, the final motion is still checked against hard safety rules.

---

## Energy and Logistics Management

Battery is not treated as a passive output variable. It is directly integrated into mission decision making.

The framework includes:

- proactive return logic
- battery-aware mission interruption
- resupply state handling
- loiter as a logistics buffer state
- supply point usage dynamics
- return margin reasoning

This makes the system more realistic for sustained multi-UAV operations.

---

## Optimization Approach

The project uses **Multi-Objective Particle Swarm Optimization (MOPSO)** to search for balanced swarm behavior.

Instead of optimizing only a single scalar objective, the framework evaluates candidate solutions with respect to multiple metrics such as:

- total penalty
- collision penalty
- obstacle penalty
- battery penalty
- switching instability
- fragmentation penalty
- loiter penalty
- task-level penalty
- coverage ratio
- confirmed observations
- tracking continuity
- mission continuity
- logistics proximity

This is important because the “lowest total penalty” is not always the most meaningful operational behavior.

---

## Version-Based Development

One of the most important aspects of this project is its **iterative version-based development process**.

The repository contains many versions of the system, showing the evolution of:

- mission-state balance
- target confirmation behavior
- energy discipline
- loiter control
- safety tuning
- coverage/confirmation trade-offs
- target service prioritization

### Example interpretation of later versions
- **v50**: strong balanced reference version
- **v59**: improved multi-metric balance
- **v63**: stronger safety and energy discipline
- **v67**: better confirmation distribution across targets
- **v69**: strong target-service focus with lower overall penalty
- **v70**: dynamic map size support using `map_size_x` and `map_size_y`

This makes the repository useful not only as code, but also as an **experimental research trace**.

---

## Performance Metrics

The framework evaluates the swarm using multiple metrics, including:

- total distance traveled
- coverage cells / coverage ratio
- confirmed observations
- number of tracked targets
- low battery events
- tracking continuity
- mission continuity
- mean connected components
- leader-to-target distance
- tracker-to-target distance
- hard inner band violations
- total penalty
- penalty component breakdown

This enables deeper interpretation of swarm behavior beyond a single score.

---

## Repository Structure

Example version files in the repository:

- `uav_swarm_v32.py`
- `uav_swarm_v40.py`
- `uav_swarm_v50.py`
- `uav_swarm_v59.py`
- `uav_swarm_v63.py`
- `uav_swarm_v67.py`
- `uav_swarm_v69.py`
- `uav_swarm_v70.py`

The repository also includes supporting visuals, presentation materials, and report-related outputs developed during the project.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Muhammetkaradag-Mkrdg/MOPSO-FSM-PSO-SWARM-UAV-IHA.git
cd MOPSO-FSM-PSO-SWARM-UAV-IHA
````

Install the required Python packages used by the simulation environment:

```bash
pip install numpy matplotlib scipy
```

> Depending on the version you run, additional packages may be needed based on the imports in that file.

---

## Usage

Run a specific version directly:

```bash
python uav_swarm_v50.py
```

or:

```bash
python uav_swarm_v69.py
```

For dynamic map support in **v70**:

```bash
python uav_swarm_v70.py --map-x 180 --map-y 260
```

This allows the mission area to scale without rewriting the fixed map configuration.

---

## Research Value

This repository is designed for:

* swarm UAV mission management studies
* multi-objective optimization experiments
* FSM-based autonomous decision systems
* target tracking and confirmation research
* safety-aware and energy-aware autonomous coordination
* version-based engineering evolution analysis

It can be used both as a **research prototype** and as a **simulation testbed** for future studies.

---

## Future Work

Possible future improvements include:

* 3D mission space extension
* sensor uncertainty and communication delay modeling
* adaptive online optimization
* hybrid SEARCH strategies (PSO / ABC / frontier exploration)
* dynamic resupply planning
* larger swarm sizes and larger maps
* real-time hardware-in-the-loop or field validation

---

## Thesis / Report Context

This repository was developed as part of an academic study on:

**energy-constrained UAV swarm mission management for moving target tracking and confirmation using MOPSO and FSM-based decision architecture.**

The project emphasizes that in swarm UAV systems, success is not only about reaching the target, but about balancing:

* safety
* mission quality
* energy sustainability
* coverage
* coordination
* logistics continuity

---

## Author

**Muhammet Karadağ**

GitHub: [Muhammetkaradag-Mkrdg](https://github.com/Muhammetkaradag-Mkrdg)

---

## License

This project is shared for academic and research purposes.

If you use this repository in a report, thesis, or academic study, please provide proper attribution.

