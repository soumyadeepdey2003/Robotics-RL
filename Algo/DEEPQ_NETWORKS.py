"""
================================================================================
PART 1: THEORETICAL FOUNDATION OF DEEP Q-NETWORKS (DQN)
================================================================================
Deep Q-Learning (DQN) represents a landmark advancement in Reinforcement Learning 
that replaces traditional tabular lookup matrices with high-capacity Deep Neural 
Networks acting as universal function approximators. While tabular Q-Learning 
is mathematically guaranteed to converge in low-dimensional spaces, it fundamentally 
fails when scaling to complex systems with massive or continuous state dimensions. 
DQN resolves this limitation by training a non-linear network to approximate 
the optimal action-value function mapping: Q(s, a; θ) ≈ Q*(s, a).

To stabilize neural networks operating within reinforcement learning loops, 
DQN introduces two critical engineering components:
* Experience Replay Buffer: Standard gradient descent assumes data samples are 
  independently and identically distributed (i.i.d.). In RL, consecutive 
  environmental states are highly correlated, which destabilizes training. 
  By storing transitions (s, a, r, s', done) in a rolling memory buffer and 
  sampling uniform random mini-batches during training, DQN breaks temporal 
  correlations and restores i.i.d. properties.
* Decoupled Target Network: In standard TD learning, the network weights are 
  updated toward a shifting target that depends on those exact same weights. 
  This causes severe "chasing-your-own-tail" oscillations. DQN resolves this by 
  maintaining a clone of the network architecture called the Target Network (θ⁻). 
  The Target Network remains frozen for fixed durations, providing a stable, 
  stationary optimization goal before copying the active weights (θ) over.

================================================================================
PART 2: MATHEMATICAL MODELLING
================================================================================
The training mechanics minimize a mean-squared Bellman error loss function 
evaluated across random uniform batch frames at step t:

1. Core Parameters and Network States:
* θ (theta): Active weight parameters of the online behavioral prediction network.
* θ⁻ (theta-minus): Frozen weight parameters of the structural target network.
* γ (gamma): Environmental discount factor for future rewards (0 <= γ <= 1).
* α (alpha): Learning rate controlling the gradient descent step size.
* D: Replay memory containing a historical capacity tracking window of transitions.

2. Primary Equations:
The objective loss function driving backpropagation is formalized as follows:

The Deep Q-Learning Loss Function:
    L(θ) = E_{(s, a, r, s', done) ~ D} [ (Target - Q(s, a; θ))^2 ]

The Non-Linear Off-Policy Target:
    Target = r + γ * max_{a'} Q(s', a'; θ⁻) * (1 - done)
The evaluation of the optimal future look-ahead step is computed completely via 
the frozen parameters θ⁻ of the target network to guarantee optimization stability.

The Gradient Descent Optimization Step:
    θ = θ - α * ∇_θ L(θ)
The active weights θ shift to minimize the prediction error, while θ⁻ values 
remain fixed, sync-copying only once every C iterations: θ⁻ ← θ.

================================================================================
PART 3: THE DEEP Q-LEARNING CONTROL ALGORITHM
================================================================================
STEP 1: [GLOBAL INITIALIZATION PHASE]
* 1.1 Read state/action spaces, learning parameters, and the user's modular architecture array.
* 1.2 Instantiate the Replay Buffer with a fixed maximum capacity footprint.
* 1.3 Construct the Active Network and copy its initial weights to build a 
      structurally identical Target Network.

STEP 2: [MASTER EPISODE CONTROL LOOP]
* 2.1 Start a master training loop running sequentially up to the specified episode ceiling.
* 2.2 Reset the environment to capture the raw starting state vector S.
* 2.3 Clear cumulative tracker registers: total_reward = 0, episode_length = 0.

STEP 3: [EPISODIC INTERACTION & DEEP GRADIENT UPDATES]
* 3.1 Loop continuously for every interaction step until done evaluates as True.
* 3.2 Pass state S through an epsilon-greedy choice routine using the Active Network.
* 3.3 Execute chosen action A to observe next_state S', reward R, and terminal flags.
* 3.4 Append the transition tuple (S, A, R, S', done) directly into the Replay Buffer.
* 3.5 If the buffer holds enough samples, extract a random uniform mini-batch:
      - Vectorize the states and pass them through the Active Network to calculate current Q-values.
      - Pass next states through the Target Network to extract max_{a'} Q(S', a'; θ⁻).
      - Compute targets: Target = R + gamma * max_Q * (1 - done).
      - Compute squared loss gradients and perform backpropagation to update active weights θ.
* 3.6 Once every C steps, copy active weights over to the target model: θ⁻ ← θ.
* 3.7 Advance state index trackers forward: S = S'.

STEP 4: [SYSTEM TERMINATION PHASE]
* 4.1 Print performance diagnostics at the close of each episodic runtime trace.
* 4.2 Close active network streams and serialize model weights to disk via Keras native methods.
"""

import csv
import random
import numpy as np
from collections import deque
import tensorflow as tf
from keras import layers, models, optimizers

def build_custom_network(num_hidden_layers, input_dim, output_dim, hidden_nodes_array):
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for i in range(num_hidden_layers):
        nodes = hidden_nodes_array[i]
        model.add(layers.Dense(nodes, activation='relu'))
        
    model.add(layers.Dense(output_dim, activation='linear'))
    return model

class DeepQLearning:
    def __init__(self, num_states, num_actions, num_hidden_layers, hidden_nodes_array, 
                 alpha=0.001, gamma=0.99, epsilon=0.1, epsilon_decay=0.995, epsilon_min=0.01,
                 batch_size=64, buffer_capacity=20_000, target_update_freq=500, episodes=10_000):
        
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.episodes = episodes
        self.num_states = num_states
        self.num_actions = num_actions
        
        self.action_space = [i for i in range(num_actions)]
        
        self.replay_buffer = deque(maxlen=buffer_capacity)
        
        self.active_network = build_custom_network(num_hidden_layers, num_states, num_actions, hidden_nodes_array)
        self.target_network = build_custom_network(num_hidden_layers, num_states, num_actions, hidden_nodes_array)
        
        self.target_network.set_weights(self.active_network.get_weights())
        
        self.optimizer = optimizers.Adam(learning_rate=alpha)
        
        self.global_step_counter = 0
        self.csv_log_data = []

    def policy(self, state, explore=0.0):
        
        action = self.choose_action(state)
        if random.random() <= explore:
            action = random.choice(self.action_space)
        return action
    
    def choose_action(self, state):
        
        state_input = np.reshape(state, [1, self.num_states])
        q_values = self.active_network(state_input, training=False)
        return int(np.argmax(q_values[0]))

    def train_step(self):
        
        if len(self.replay_buffer) < self.batch_size:
            return

        mini_batch = random.sample(self.replay_buffer, self.batch_size)
        
        states = np.array([transition[0] for transition in mini_batch], dtype=np.float32)
        actions = np.array([transition[1] for transition in mini_batch], dtype=np.int32)
        rewards = np.array([transition[2] for transition in mini_batch], dtype=np.float32)
        next_states = np.array([transition[3] for transition in mini_batch], dtype=np.float32)
        dones = np.array([transition[4] for transition in mini_batch], dtype=np.float32)

        target_next_q = self.target_network(next_states, training=False)
        max_next_q = np.max(target_next_q, axis=1)
        
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        with tf.GradientTape() as tape:
            current_q_predictions = self.active_network(states, training=True)
            action_masks = tf.one_hot(actions, self.num_actions)
            predicted_action_values = tf.reduce_sum(current_q_predictions * action_masks, axis=1)
            tf_targets = tf.cast(targets, tf.float32)
            squared_errors = tf.square(tf_targets - predicted_action_values)
            loss = tf.reduce_mean(input_tensor=squared_errors, axis=None, keepdims=False, name=None)

        gradients = tape.gradient(loss, self.active_network.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.active_network.trainable_variables))

    def train(self, env):
        for episode in range(self.episodes):
            done = False
            total_reward = 0.0
            episode_length = 0

            state, _ = env.reset()
            if isinstance(state, tuple):
                state = state[0]
            state = np.array(state, dtype=np.float32)

            while not done:
                action = self.policy(state, self.epsilon)

                next_state, reward, terminated, truncated, _ = env.step(action)
                if isinstance(next_state, tuple):
                    next_state = next_state[0]
                next_state = np.array(next_state, dtype=np.float32)
                    
                done = terminated or truncated

                self.replay_buffer.append((state, action, reward, next_state, float(done)))

                self.train_step()

                state = next_state
                total_reward += reward
                episode_length += 1
                self.global_step_counter += 1

                if self.global_step_counter % self.target_update_freq == 0:
                    self.target_network.set_weights(self.active_network.get_weights())

            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

            print("Episode:", episode, "Length:", episode_length, "Total Reward: ", total_reward)
            
            self.csv_log_data.append([episode, episode_length, total_reward, 0.0, self.epsilon])
            
        env.close()

    def save(self):
        self.active_network.save("dqn_active_model.keras")
        print("Training Complete. Q Table Saved")  
        with open("dqn_learning_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"])
            writer.writerows(self.csv_log_data)
        print("Log Assets Successfully Exported.")