"""
================================================================================
PART 1: THEORETICAL FOUNDATION OF DOUBLE DUELING DQN (DDDQN)
================================================================================
Continuing our exploration of Deep Reinforcement Learning, we now examine two 
critical architectural improvements to the standard Deep Q-Network (DQN): 
Double DQN and Dueling DQN. These extensions are designed to address specific 
instabilities and inefficiencies in the original DQN framework.

1. Double DQN (DDQN)
The core motivation for Double DQN is to address the overestimation bias inherent 
in standard Q-learning. In basic DQN, the target value is calculated using a max 
operation over next-state Q-values. Because these Q-values are estimates that 
include some noise, taking the maximum often leads to significantly inflated values, 
which can harm training performance and result in suboptimal policies.
Double DQN solves this by decomposing the max operation into two separate steps:
* Selection: Choosing the best action for the next state using the online (trained) network.
* Evaluation: Estimating the value of that specific action using the target network.

2. Dueling DQN
The Dueling DQN improvement focuses on the network architecture rather than the 
learning target. In many states, the specific action taken has no real impact on 
the outcome (e.g., a car driving on an empty road where slight steering adjustments 
don't change the safety of the state). Dueling DQN explicitly separates the 
representation of the state's value from the advantage of each action:
* State Value (V(s)): How good is it to be in this state, regardless of the action taken?
* Advantage (A(s, a)): How much better is a specific action compared to the average value of that state?

By learning these separately, the network can learn which states are valuable even 
if it hasn't explored every possible action in those states, leading to faster 
convergence and better results on benchmarks.

================================================================================
PART 2: MATHEMATICAL MODELLING
================================================================================
The Double Dueling DQN architecture modifies both the look-ahead evaluation target 
and the core structural flow of parameters:

1. Target Equations:
* Standard DQN Target: 
    Y_t^{DQN} = R_{t+1} + gamma * max_{a} Q_hat(S_{t+1}, a; w_t^-)
* Double DQN Target: 
    Y_t^{DDQN} = R_{t+1} + gamma * Q_hat(S_{t+1}, argmax_{a} Q(S_{t+1}, a; w_t); w_t^-)

Where:
* Q(.; w_t): The online network (current weights) used to select the action.
* Q_hat(.; w_t^-): The target network (frozen weights) used to evaluate the action.
* argmax_a: The operation that finds the action a providing the highest value in the online network.

2. Dueling Architecture Aggregation:
The final Q-value is reconstructed from the value and advantage streams:
    Q(s, a) = V(s) + ( A(s, a) - (1 / |A|) * sum_{a'} A(s, a') )

Explanation of the Constraint:
If we simply added V and A, the network could arbitrarily shift values between 
them (e.g., V=10, A=2 is the same as V=0, A=12), making the state value V(s) 
unidentifiable. By subtracting the mean advantage, we force the advantage stream 
to have zero mean, ensuring that V(s) truly represents the state's average value.

================================================================================
PART 3: THE DOUBLE DUELING DQN CONTROL ALGORITHM
================================================================================
STEP 1: [GLOBAL INITIALIZATION PHASE]
* 1.1 Read state/action spaces, learning parameters, and structural array.
* 1.2 Instantiate the Replay Buffer with a fixed maximum capacity footprint.
* 1.3 Construct the Dueling Active Network (comprising shared feature layers, 
      Value Stream, and Advantage Stream) and copy its weights to build a 
      structurally identical Dueling Target Network.

STEP 2: [MASTER EPISODE CONTROL LOOP]
* 2.1 Start a master training loop running sequentially up to the specified episode ceiling.
* 2.2 Reset the environment to capture the starting state vector S.
* 2.3 Clear cumulative tracker registers: total_reward = 0, episode_length = 0.

STEP 3: [EPISODIC INTERACTION & DEEP GRADIENT UPDATES]
* 3.1 Loop continuously for every interaction step until done evaluates as True.
* 3.2 Select action A via an epsilon-greedy choice routine using the Active Network.
* 3.3 Execute chosen action A to observe next_state S', reward R, and terminal flags.
* 3.4 Append the transition tuple (S, A, R, S', done) directly into the Replay Buffer.
* 3.5 If the buffer holds enough samples, extract a random uniform mini-batch:
      - Pass next states S' through the Online Network to extract the greedy actions:
        a^* = argmax_a Q(S', a; w_t)
      - Pass next states S' through the Target Network to evaluate those specific actions:
        Q(S', a^*; w_t^-)
      - Compute targets: Target = R + gamma * Q(S', a^*; w_t^-) * (1 - done).
      - Compute squared loss gradients and perform backpropagation to update active weights w_t.
* 3.6 Once every C steps, copy active weights over to the target model: w_t^- <- w_t.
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

def build_custom_dueling_network(num_hidden_layers, input_dim, output_dim, hidden_nodes_array):
    
    inputs = layers.Input(shape=(input_dim,))
    x = inputs
    
    for i in range(num_hidden_layers):
        x = layers.Dense(hidden_nodes_array[i], activation='relu')(x)
        
    value_stream = layers.Dense(1, activation='linear')(x)
    
    advantage_stream = layers.Dense(output_dim, activation='linear')(x)
    
    mean_advantage = layers.Lambda(lambda a: tf.reduce_mean(a, axis=1, keepdims=True))(advantage_stream)
    centered_advantage = layers.Subtract()([advantage_stream, mean_advantage])
    outputs = layers.Add()([value_stream, centered_advantage])
    
    return models.Model(inputs=inputs, outputs=outputs)

class DoubleDuelingDQN:
    def __init__(self, num_states, num_actions, num_hidden_layers, hidden_nodes_array, 
                 alpha=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
                 batch_size=64, buffer_capacity=20_000, target_update_freq=500, episodes=500):
        
        self.num_states = num_states
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.episodes = episodes
        
        self.action_space = [i for i in range(num_actions)]
        self.replay_buffer = deque(maxlen=buffer_capacity)
        
        self.active_network = build_custom_dueling_network(num_hidden_layers, num_states, num_actions, hidden_nodes_array)
        self.target_network = build_custom_dueling_network(num_hidden_layers, num_states, num_actions, hidden_nodes_array)
        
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
        
        states = np.array([t[0] for t in mini_batch], dtype=np.float32)
        actions = np.array([t[1] for t in mini_batch], dtype=np.int32)
        rewards = np.array([t[2] for t in mini_batch], dtype=np.float32)
        next_states = np.array([t[3] for t in mini_batch], dtype=np.float32)
        dones = np.array([t[4] for t in mini_batch], dtype=np.float32)

        online_next_q = self.active_network(next_states, training=False)
        best_next_actions = tf.argmax(online_next_q, axis=1, output_type=tf.int32)
        
        target_next_q = self.target_network(next_states, training=False)
        next_action_masks = tf.one_hot(best_next_actions, self.num_actions)
        evaluated_next_q = tf.reduce_sum(target_next_q * next_action_masks, axis=1)
        
        targets = rewards + self.gamma * evaluated_next_q * (1.0 - dones)
        
        tf_targets = tf.cast(targets, tf.float32)

        with tf.GradientTape() as tape:
            current_q_predictions = self.active_network(states, training=True)
            action_masks = tf.one_hot(actions, self.num_actions)
            predicted_action_values = tf.reduce_sum(current_q_predictions * action_masks, axis=1)
            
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
            state = np.array(state, dtype=np.float32)

            while not done:
                action = self.policy(state, self.epsilon)

                next_state, reward, terminated, truncated, _ = env.step(action)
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
        self.active_network.save("double_dueling_dqn_model.keras")
        print("Training Complete. Q Table Saved")
        
        with open("double_dueling_dqn_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"])
            writer.writerows(self.csv_log_data)
        print("Log Assets Successfully Exported.")