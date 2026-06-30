"""
================================================================================
PART 1: THEORETICAL FOUNDATION OF TEMPORAL DIFFERENCE LAMBDA (TD(λ))
================================================================================
Temporal Difference Lambda (TD(λ)) represents a fundamental class of 
Reinforcement Learning algorithms that unifies one-step Temporal Difference 
learning and Monte Carlo methods into a single, seamless continuum. While standard 
TD(0) looks only one step ahead to perform an update and Monte Carlo methods must 
wait until the absolute end of an episode, TD(λ) bridges this structural gap by 
allowing an agent to look ahead any number of steps, seamlessly weighted by the 
trace-decay parameter λ.

The core conceptual advantage of TD(λ) relies on the unification of timescales. 
In complex engineering problems, neither extreme—one-step bootstrapping or 
infinite-step sampling—is universally optimal. By adjusting λ on a closed 
interval from 0 to 1, a developer controls the precise degree of bootstrapping 
applied to the value estimations.

To implement this framework, the following operational criteria must be met:
* Model-Free Execution: The algorithm operates entirely without prior structural 
  knowledge of environmental transitions or reward dynamics, relying strictly on 
  direct observation.
* Step-by-Step Credit Assignment: Using a mechanism called Eligibility Traces, 
  the algorithm bridges the gap between distant states and eventual rewards. 
  This ensures that an immediate reward can be retroactively "passed back" to 
  all recently visited states according to their relevance.
* Duality of Views: TD(λ) is mathematically analyzed via two distinct perspectives:
    - The Forward View (Theoretical): Defines the λ-return as a geometrically 
      weighted average of all possible n-step returns. While elegant, it is 
      fundamentally non-causal and difficult to implement in true online systems 
      because it requires looking directly into the future.
    - The Backward View (Mechanistic/Practical): The actual implementation 
      framework used by developers. Instead of looking forward to future rewards, 
      the agent looks backward at a short-term memory trace of recently visited 
      states. When a TD error occurs at the current step, it is immediately 
      broadcasted to all previous states in proportion to their historical 
      eligibility.

Boundary Behavior:
* When λ = 0, the eligibility trace exists exclusively for the immediate 
  previous transition, collapsing the system into standard, one-step TD(0) learning.
* When λ = 1, credit persists throughout the entire duration of the episode. 
  The updates match the mathematical weight of a Monte Carlo method, with the 
  distinct operational advantage that updates can be applied incrementally at 
  every single time step rather than waiting for termination.

================================================================================
PART 2: MATHEMATICAL MODELLING
================================================================================
The implementation of TD(λ) relies on a synchronized system of vectors and scalar 
parameters evaluated at each time step t:

1. Core Parameters and Matrix States:
* λ (lambda): The trace-decay parameter dictating how quickly historical credit 
  fades over elapsed time (0 <= λ <= 1).
* γ (gamma): The environmental discount factor penalizing the present value of 
  future rewards (0 <= γ <= 1).
* α (alpha): The step-size learning rate parameter determining the scale of 
  value updates (α > 0).
* z_t: The short-term eligibility trace memory vector matching the dimensionality 
  of the system state space.
* δ_t: The scalar TD error evaluating the discrepancy between expectation and 
  observed reality.

2. Primary Equations:
The system state relies on three core synchronized equations executed iteratively 
during runtime:

The Eligibility Trace Update:
    z_t = γ * λ * z_{t-1} + ∇V(S_t, w_t)
In tabular implementations, the gradient component ∇V(S_t, w_t) simplifies to a 
binary indicator vector containing a 1 at the index corresponding to the active 
state S_t, and 0 elsewhere, incrementing its short-term importance.

The Temporal Difference Error (δ):
    δ_t = R_{t+1} + γ * V(S_{t+1}, w_t) - V(S_t, w_t)
This measures the distance between the local one-step look-ahead target 
(immediate reward R_{t+1} plus discounted value of the subsequent state S_{t+1}) 
and the current baseline valuation of state S_t. If S_{t+1} is a terminal state, 
its valuation V(S_{t+1}, w_t) is explicitly bounded to 0.0.

The Weight/Value Vector Update:
    w_{t+1} = w_t + α * δ_t * z_t
The entire value table or weight vector shifts by a step size scaled by α and the 
global error scalar δ_t, applied non-locally to every past state stored in the 
memory vector according to its remaining eligibility amplitude inside z_t.

================================================================================
PART 3: THE TD(λ) CONTROL ALGORITHM
================================================================================
STEP 1: [GLOBAL INITIALIZATION PHASE]
* 1.1 Read input parameters: num_states, num_actions, alpha, gamma, lambda, 
      and total training episodes.
* 1.2 Allocate a 1D array vector (or Value Table) named V of dimension 
      (num_states), initializing all baseline values to 0.0.
* 1.3 Allocate a matching 1D tracking vector named z of dimension (num_states) 
      to serve as the active eligibility trace memory.

STEP 2: [MASTER EPISODE CONTROL LOOP]
* 2.1 Execute a master control loop driven by an integer tracking index named 
      episode, advancing incrementally from 1 up to the value defined by episodes.
* 2.2 For each active loop iteration, call the environment reset routine and 
      assign the incoming initial observation identifier directly to a local 
      variable named S.
* 2.3 Reset the short-term memory system: flush the entire eligibility trace 
      vector z by overwriting all index allocations back to a baseline of 0.0.
* 2.4 Set an operational tracking boolean variable named done to the absolute 
      value False.

STEP 3: [EPISODIC INTERACTION & BACKWARD BROADCASTING LOOP]
* 3.1 Execute a nested step-by-step simulation loop that runs continuously as 
      long as the state tracking criteria holds true: done == False.
* 3.2 Pass the current state variable S into your action selection policy routine 
      to isolate an executable integer decision index, and assign it to the 
      variable A.
* 3.3 Pass the selected action A into the environment simulator function: 
      env.step(A).
* 3.4 Extract and unpack the sequential output components returned by the 
      environment step method into local workspace variables: next_state, 
      reward, terminated, truncated.
* 3.5 Evaluate the universal terminal state criteria: set 
      done = terminated or truncated.
* 3.6 Update the eligibility trace vector globally using decay metrics while 
      applying the tabular gradient update:
      - Multiply every tracking cell inside z by the combined decay scalar factor: 
        z = gamma * lambda * z
      - Isolate the cell corresponding to the active state index S and increment 
        its local importance value by exactly 1: z[S] += 1.0
* 3.7 Calculate the scalar temporal difference error tracking variable delta:
      - If done is equal to True, set target = reward
      - Otherwise, set target = reward + gamma * V[next_state]
      - Compute the final error metric value: delta = target - V[S]
* 3.8 Perform a global, backward-view value update across the entire state 
      space using the active memory footprint: V = V + alpha * delta * z
* 3.9 Displace the active state coordinates to advance the simulator timeline 
      forward: set current state S = next_state.

STEP 4: [SYSTEM TERMINATION PHASE]
* 4.1 When done evaluates as True, break the internal loop execution, release 
      temporary step pointers, and loop back directly to Step 2 to initiate the 
      subsequent episode trace.
* 4.2 Continue generating episodes until the value function converges. Clean 
      up open environment streams and terminate runtime execution.
"""

import csv
import pickle
import random
import numpy as np

class TemporalDifferenceLambda:
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.99, lmbda=0.9, epsilon=0.1, episodes=10_000):
        self.alpha = alpha
        self.gamma = gamma
        self.lmbda = lmbda
        self.epsilon = epsilon
        self.episodes = episodes
        self.action_space = []
        for i in range(num_actions):
            self.action_space.append(i)
            
        self.V = np.zeros(num_states)
        self.z = np.zeros(num_states)
        self.csv_log_data = []

    def policy(self, state):
        
        action = self.choose_action(state)
        if random.random() <= self.epsilon:
            action = random.choice(self.action_space)
        return action

    def choose_action(self, state):
        
        if random.random() < self.epsilon:
            random_index = random.randint(0, len(self.action_space) - 1)
            return self.action_space[random_index]
        else:
            best_action = 0
            max_val = -99999999.0
            for action in self.action_space:
                # Read from the state value table V
                current_val = self.V[state]
                if current_val > max_val:
                    max_val = current_val
                    best_action = action
                    
            return best_action
        
    def train(self, env):
        for episode in range(1, self.episodes + 1):
            state, _ = env.reset()
            
            self.z.fill(0.0)
            done = False
            total_reward = 0.0
            steps = 0

            while not done:
                action = self.policy(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
                steps += 1

                self.z = self.gamma * self.lmbda * self.z
                self.z[state] += 1.0

                if done:
                    target = reward
                else:
                    target = reward + self.gamma * self.V[next_state]
                    
                delta = target - self.V[state]

                self.V = self.V + self.alpha * delta * self.z

                state = next_state

            average_v = np.mean(self.V)
            log_row = [episode, steps, total_reward, average_v, self.epsilon]
            self.csv_log_data.append(log_row)

        print("Training successfully completed.")
        env.close()


    def save(self):
        pickle.dump(self.V, open("../model/TD_Lambda_Value_Table.pkl", "wb"))
        
        with open("../model/TD_Lambda_Csv.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Length", "Total_Reward", "Average_V", "Exploration"])
            writer.writerows(self.csv_log_data)

        print("All assets successfully exported.")