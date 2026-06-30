"""
================================================================================
PART 1: THEORETICAL FOUNDATION OF Q-LEARNING (OFF-POLICY TD CONTROL)
================================================================================
Q-Learning is a foundational off-policy Temporal Difference (TD) control algorithm 
used to find an optimal action-selection policy for any given Markov Decision 
Process (MDP). It is classified as an "off-policy" method because the algorithm 
learns the action-value function of the optimal target policy (greedy behavior) 
while the agent simultaneously executes transitions using a separate behavioral 
policy (such as epsilon-greedy exploration).

Key Conceptual Features:
* Off-Policy Decoupling: Unlike on-policy methods (like SARSA) which evaluate the 
  exact path traveled including exploratory mistakes, Q-Learning assumes that 
  the agent will follow a strictly optimal, greedy path from the next state forward.
* Model-Free Discovery: The agent constructs an optimal action-value table (Q-table) 
  by directly interacting with the environment, operating entirely without explicit 
  transition probabilities or advance reward maps.
* Convergence Profile: Under the condition that all state-action pairs continue 
  to be visited and explored infinitely, the Q-values are proven to converge 
  with probability 1 to the absolute optimal action-value function ($Q^*$), 
  independent of the behavioral exploration policy used during training.

================================================================================
PART 2: MATHEMATICAL MODELLING
================================================================================
The Q-Learning system evaluates state transitions step-by-step using a 2D matrix 
and localized scalar updates:

1. Core Parameters and Matrix States:
* γ (gamma): The environmental discount factor reducing the weight of future 
  rewards (0 <= γ <= 1).
* α (alpha): The learning rate determining how aggressively new prediction 
  errors overwrite historical estimates (α > 0).
* Q(s, a): A 2D lookup table containing estimated cumulative future rewards 
  indexed by state rows and action columns.
* δ_t: The scalar temporal difference tracking error.

2. Primary Equations:
The core update mechanism executes iteratively during runtime using the following 
mathematical definition:

The Temporal Difference Target:
    Target = R_{t+1} + γ * max_{a} Q(S_{t+1}, a)
The target value combines the immediate observed reward with the discounted 
maximum possible value achievable from the next state $S_{t+1}$, completely 
decoupled from whichever action the agent actually selects at the next time step.

The Temporal Difference Error (δ):
    δ_t = [R_{t+1} + γ * max_{a} Q(S_{t+1}, a)] - Q(S_t, A_t)
If $S_{t+1}$ is a terminal boundary state, its future valuation component 
evaluates strictly as 0.0.

The Action-Value Table Update:
    Q(S_t, A_t) = Q(S_t, A_t) + α * δ_t
The updated value is equal to the old value shifted by the prediction error 
scaled by the learning rate parameter $\alpha$.

================================================================================
PART 3: THE Q-LEARNING CONTROL ALGORITHM
================================================================================
STEP 1: [GLOBAL INITIALIZATION PHASE]
* 1.1 Read structural parameters: num_states, num_actions, alpha, gamma, 
      epsilon, and total training episodes.
* 1.2 Allocate a 2D array table matrix named Q_table of size (num_states, num_actions), 
      initializing all baseline values to 0.0.

STEP 2: [MASTER EPISODE CONTROL LOOP]
* 2.1 Run a master loop tracking indices from 0 up to the specified training floor.
* 2.2 Reset the environment configuration to isolate the initial state identifier S.
* 2.3 Initialize performance track metrics: done = False, total_reward = 0, 
      and episode_length = 0.

STEP 3: [EPISODIC INTERACTION LOOP]
* 3.1 Execute a step-by-step simulation loop continuously until done evaluates 
      as True.
* 3.2 Select action A by passing state S through the epsilon-greedy policy routine.
* 3.3 Pass action A to the environment via env.step(A) to collect next_state, 
      reward, terminated, and truncated flags.
* 3.4 Process termination conditions: set done = terminated or truncated.
* 3.5 Calculate the off-policy target and update the lookup matrix cells:
      - If done is True, target = reward
      - Otherwise, target = reward + gamma * max(Q_table[next_state])
      - Update the table: Q_table[S][A] = Q_table[S][A] + alpha * (target - Q_table[S][A])
* 3.6 Displace tracking coordinates to advance time forward: set state = next_state.
* 3.7 Add reward to total_reward and increment episode_length by 1.

STEP 4: [SYSTEM TERMINATION PHASE]
* 4.1 Print progress outputs at the close of the episode.
* 4.2 Close environment streams upon matching the training maximum and serialize 
      the final converged matrix tracking assets to disk.
"""

import csv
import pickle as pkl
import random
import numpy as np

class QLearning:
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.99, epsilon=0.1, episodes=500):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.episodes = episodes
        self.action_space = [i for i in range(num_actions)] 
        self.Q_table = np.zeros((num_states, num_actions))
        self.csv_log_data = []

    def policy(self, state, explore=0.0):
        action = int(np.argmax(self.Q_table[state]))
        if random.random() <= explore:
            action = random.choice(self.action_space)
        return action
    
    def choose_action(self, state):
        if random.random() < self.epsilon:
            random_index = random.randint(0, len(self.action_space) - 1)
            return self.action_space[random_index]
        else:
            best_action = 0
            max_q = -99999999.0
            for action in self.action_space:
                current_q = self.Q_table[state][action]
                if current_q > max_q:
                    max_q = current_q
                    best_action = action
                    
            return best_action
        
    def train(self, env):
        for episode in range(self.episodes):
            done = False
            total_reward = 0
            episode_length = 0

            state, _ = env.reset()
            if isinstance(state, tuple):
                state = state[0]

            while not done:
                action = self.policy(state, self.epsilon)

                next_state, reward, terminated, truncated, _ = env.step(action)
                if isinstance(next_state, tuple):
                    next_state = next_state[0]
                    
                done = terminated or truncated

                if done:
                    target = reward
                else:
                    target = reward + self.gamma * np.max(self.Q_table[next_state])

                self.Q_table[state][action] += self.alpha * (target - self.Q_table[state][action])

                state = next_state

                total_reward += reward
                episode_length += 1
                
            print("Episode:", episode, "Length:", episode_length, "Total Reward: ", total_reward)
            
            average_q = np.mean(self.Q_table)
            self.csv_log_data.append([episode, episode_length, total_reward, average_q, self.epsilon])
            
        env.close()

    def save(self):
        pkl.dump(self.Q_table, open("q_learning_q_table.pkl", "wb"))
        print("Training Complete. Q Table Saved")
        
        with open("q_learning_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"])
            writer.writerows(self.csv_log_data)
        print("Log Assets Successfully Exported.")