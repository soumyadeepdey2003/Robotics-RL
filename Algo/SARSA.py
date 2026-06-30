"""
================================================================================
PART 1: THEORETICAL FOUNDATION OF SARSA ON-POLICY CONTROL
================================================================================
SARSA(λ) is an on-policy Temporal Difference control framework that integrates 
eligibility traces into action-value prediction. While standard one-step SARSA(0) 
updates only the immediate past state-action pair based on a single step of 
experience, SARSA(λ) allows credit or blame to propagate backwards across an 
entire sequence of recently chosen actions.

By utilizing eligibility traces, the algorithm unifies the structural performance 
profiles of TD control and Monte Carlo control methods along a continuous spectrum 
controlled by the trace-decay parameter λ (lambda). 

Key Conceptual Features:
* On-Policy Mechanism: The algorithm estimates the values of the same policy 
  that it uses to make decisions, ensuring safe, online behavioral updates.
* Backward-View Credit Assignment: The agent maintains a short-term memory 
  matrix (Eligibility Trace) that marks which state-action pairs have been 
  visited recently. When an unexpected reward or transition error occurs, 
  the error is broadcasted backward to all past pairs in proportion to their 
  historical trace amplitude.
* Duality of Behavior: When λ = 0, the trace becomes a simple indicator for the 
  current step, collapsing into standard SARSA. When λ = 1, credit transitions 
  behave identically to an episodic Monte Carlo control approach, but updates 
  are applied online at each time step.

================================================================================
PART 2: MATHEMATICAL MODELLING
================================================================================
The execution loop scales across a 2D state-action grid using synchronized 
matrix updates evaluated at every discrete step t:

1. Core Parameters and Matrix States:
* λ (lambda): Trace-decay parameter controlling how fast past credit fades (0 <= λ <= 1).
* γ (gamma): Environmental discount factor for future rewards (0 <= γ <= 1).
* α (alpha): Step-size learning rate parameter determining the update weight (α > 0).
* Q(s, a): A 2D matrix tracking estimated cumulative rewards for state-action pairs.
* z_t(s, a): A 2D eligibility trace matrix tracking state-action visit records.
* δ_t: The scalar temporal difference tracking error.

2. Primary Equations:
The system state updates iteratively during runtime via three core operations:

The Eligibility Trace Matrix Update (Accumulating Trace):
    z_t(s, a) = γ * λ * z_{t-1}(s, a) + I_{ss_t}I_{aa_t}
Where I is an identity indicator that injects a +1.0 only at the active cell 
corresponding to the current state S_t and chosen action A_t.

The SARSA Temporal Difference Error (δ):
    δ_t = R_{t+1} + γ * Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)
If S_{t+1} transitions into a terminal boundary state, the future look-ahead 
estimation component Q(S_{t+1}, A_{t+1}) evaluates strictly as 0.0.

The Action-Value Matrix Update:
    Q(s, a) = Q(s, a) + α * δ_t * z_t(s, a)
The entire Q-matrix shifts non-locally by a step scaled by α and the shared scalar 
error δ_t, applied in proportion to the remaining trace intensity in z_t(s, a).

================================================================================
PART 3: THE SARSA(λ) CONTROL ALGORITHM
================================================================================
STEP 1: [GLOBAL INITIALIZATION PHASE]
* 1.1 Read input parameters: num_states, num_actions, alpha, gamma, lambda, 
      and total training episodes.
* 1.2 Allocate a 2D array matrix named Q_table of dimension (num_states, num_actions), 
      initializing all baseline cell values to 0.0.
* 1.3 Allocate a matching 2D matrix named z of dimension (num_states, num_actions) 
      to track historical state-action eligibility.

STEP 2: [MASTER EPISODE CONTROL LOOP]
* 2.1 Run a loop through the specified number of training episodes.
* 2.2 Reset the environment to obtain the initial state identifier S.
* 2.3 Reset the eligibility trace matrix z completely back to a baseline of 0.0.
* 2.4 Choose an initial action A by passing S through the epsilon-greedy policy.

STEP 3: [EPISODIC INTERACTION & BACKWARD BROADCASTING LOOP]
* 3.1 Execute a step-by-step simulation loop that runs continuously until 
      the environment returns done == True.
* 3.2 Execute action A, then observe the reward R and next state S'.
* 3.3 Sample the next action A' from state S' using the epsilon-greedy policy.
* 3.4 Decay all elements in the trace matrix: z = gamma * lambda * z.
* 3.5 Increment the trace for the active state-action pair: z[S][A] += 1.0.
* 3.6 Calculate the TD error delta:
      - If done is True, target = reward
      - Otherwise, target = reward + gamma * Q_table[S'][A']
      - delta = target - Q_table[S][A]
* 3.7 Update the Q-table globally across all cells: Q_table = Q_table + alpha * delta * z.
* 3.8 Step time forward: set S = S' and A = A'.

STEP 4: [SYSTEM TERMINATION PHASE]
* 4.1 When done evaluates as True, output performance metrics and proceed to 
      the next episode. Save assets once training matches the target episode ceiling.
"""

import csv
import pickle as pkl
import random
import numpy as np

class SARSALambda:
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.99, lmbda=0.9, epsilon=0.1, episodes=10_000):
        self.alpha = alpha
        self.gamma = gamma
        self.lmbda = lmbda
        self.epsilon = epsilon
        self.episodes = episodes
        self.action_space = [i for i in range(num_actions)]
        self.Q_table = np.zeros((num_states, num_actions))
        self.z = np.zeros((num_states, num_actions))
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
            self.z.fill(0.0)
            state, _ = env.reset()
            action = self.policy(state, self.epsilon)
            while not done:
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                next_action = self.policy(next_state, self.epsilon)
                self.z = self.gamma * self.lmbda * self.z
                self.z[state][action] += 1.0

                if done:
                    target = reward
                else:
                    target = reward + self.gamma * self.Q_table[next_state][next_action]
                    
                delta = target - self.Q_table[state][action]

                self.Q_table += self.alpha * delta * self.z

                state = next_state
                action = next_action

                total_reward += reward
                episode_length += 1
                
            print("Episode:", episode, "Episode Length:", episode_length, "Total Reward: ", total_reward)

            average_q = np.mean(self.Q_table)
            self.csv_log_data.append([episode, episode_length, total_reward, average_q, self.epsilon])
            
        env.close()

    def save(self):
        pkl.dump(self.Q_table, open("sarsa_lambda_q_table.pkl", "wb"))
        print("Training Complete. Q Table Saved")
        
        with open("sarsa_lambda_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"])
            writer.writerows(self.csv_log_data)
        print("Log Assets Successfully Exported.")