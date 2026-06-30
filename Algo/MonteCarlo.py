"""
Monte Carlo (MC) methods represent a fundamental class of Reinforcement Learning algorithms that learn directly from   actual experience  . Unlike Dynamic Programming, which requires a mathematical "model" of the world (knowing all transition probabilities), MC methods learn by simply interacting with the environment, observing the results, and averaging the returns.

The core concept relies on the Law of Large Numbers: by repeating an experiment many times, the average of the results will eventually converge to the true expected value. In RL, this means that if an agent visits a state many times and averages the total rewards that follow, that average becomes an accurate estimate of that state's "Value".

Criteria for Implementation
To implement any variation of the Monte Carlo method, the following conditions must be met:
      Episodic Tasks:   MC methods are strictly for tasks that eventually end (e.g., a game of chess or a maze). Because the algorithm calculates the "Return" from a state until the very end of the episode, it cannot perform updates in tasks that run forever.
      Complete Episodes:   Updates only happen once an episode is finished. The agent must wait for the terminal state to "look back" and see how much total reward was collected.
      Independence (No Bootstrapping):   Unlike TD learning, MC estimates for one state do not depend on the estimates of other states. Each state's value is calculated independently based on the rewards actually received.

      The Variations: First-Visit vs. On-Policy Control  
  First-Visit MC (Prediction/Estimation):  
This variation defines  how we count  visits within a single episode. If an agent enters "State A," wanders around, and then enters "State A" again before the episode ends, First-Visit MC only uses the reward data from the   very first time   it entered that state in that specific episode. It is statistically "unbiased," meaning it provides a pure estimate of the policy's value, though it may take more episodes to settle.

  On-Policy MC (Control/Optimization):  
This variation defines the  learning loop . "On-policy" means the agent is learning about and improving the   same policy   it is currently using to explore the environment. In this setup, we use an $\epsilon$-greedy strategy: the agent mostly takes the best-known actions (exploitation) but occasionally tries random actions (exploration) to ensure it doesn't miss better paths.

      
  The Formulas:  
1.    Return ($G_t$):   The total discounted reward from time $t$ to the end ($T$).
    $G_t = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{T-t-1} R_T$
2.    Incremental Update (Running Average):  
    $NewEstimate = OldEstimate + \frac{1}{Number \ of \ Visits} [Return - OldEstimate]$


    
 MONTE CARLO CONTROL ALGORITHM 

STEP 1: [SYSTEM INITIALIZATION PHASE]
 
1.1 Read input parameters:
    * num_states  : Total integer indices representing environment states.
    * num_actions : Total integer indices representing available actions.
    * alpha       : Learning Rate (α, Float parameter).
    * gamma       : Discount Factor (γ, Float parameter).
    * epsilon     : Exploration Probability (ε, Float parameter).
    * episodes    : Total number of simulation loops to run (Integer).

1.2 Initialize an empty linear list named 'action_space'. Use a basic 'for' 
    loop to append integers from 0 up to (num_actions - 1) into it.

1.3 Allocate a fixed-size 2D NumPy array matrix named 'Q_table' with 
    dimensions (num_states, num_actions), initializing all entries to 0.0.

1.4 Allocate a matching 2D NumPy array matrix named 'N_visits' with 
    dimensions (num_states, num_actions), initializing all values to 0.0.

1.5 Instantiate an empty sequential list structure named 'episode_buffer' 
    to hold experience tuples for the active game step.

1.6 Instantiate an empty global performance repository list structure named 
    'csv_log_data' to accumulate progress metrics for file export.


 
STEP 2: [MASTER TRAINING CONTROL LOOP]
 
2.1 Execute a master control loop driven by an integer tracking index named 
    'episode', advancing incrementally from 1 up to the target boundary 
    condition value defined by 'episodes'.

2.2 For each active loop iteration, call the environment reset routine and 
    assign the incoming observation identifier to a variable named 'state'.

2.3 Evaluate the data structure of 'state'. If the class type reads as a 
    'tuple', extract the primary coordinate element index [0] and overwrite 
    'state' with only the clean raw state integer.

2.4 Set a state flag tracking boolean variable named 'terminated' to the 
    absolute value False.

2.5 Initialize an episode-level reward tracker float variable named 
    'total_reward' to a clean baseline of 0.0.


 
STEP 3: [EPISODIC INTERACTION & DATA GATHERING LOOP]
 
3.1 Execute a nested simulation loop that runs continuously as long as the 
    state tracking criteria holds true: terminated == False.

3.2 Pass the current 'state' into the policy evaluation routine 
    ('choose_action') to balance Exploration and Exploitation:
    
    * Sub-step 3.2.a: Generate a pseudo-random floating-point value 'r' 
                      where 0.0 <= r < 1.0.
                      
    * Sub-step 3.2.b: If r < epsilon, enter EXPLORATION MODE: pick a random 
                      index across the dimensions of 'action_space' and 
                      assign it to the variable 'action'.
                      
    * Sub-step 3.2.c: Otherwise, enter EXPLOITATION MODE: initialize a maximum 
                      search value tracker max_q = -99999999.0 and run a 
                      linear loop across every column cell in the row matching 
                      Q_table[state]. Identify the action column index that 
                      yields the highest value, and assign it to the 
                      variable 'action'.

3.3 Pass the selected 'action' variable into the physical system simulator 
    method: env.step(action).

3.4 Extract and unpack the sequential output components returned by the 
    environment step into local workspace variables based on position: 
    'next_state' (Index 0), 'reward' (Index 1), and 'terminated' (Index 2).

3.5 Update your metric tracking accumulator: total_reward = total_reward + reward.

3.6 Group the historical state data together into a flat coordinate row 
    transition tuple: transition = (state, action, reward).

3.7 Append 'transition' straight onto your sequential memory stack list: 
    episode_buffer.

3.8 Displace active coordinates to advance the simulator forward: 
    set state = next_state.


 
STEP 4: [ON-POLICY FIRST-VISIT MC BACKWARD UPDATE PHASE]
 
4.1 Read the complete sequential storage array size of your trace stack and 
    assign the integer count to a variable named 'T' (representing total 
    episode steps).

4.2 Initialize a cumulative discounted return matrix float accumulator 
    tracking parameter named 'G' to a clean starting base value of 0.0.

4.3 Create an empty structural mapping hash map/dictionary structure named 
    'first_visit_time'.

4.4 Run a forward tracking sweep index counter 't' from position marker 0 
    up to T - 1:
    
    * Sub-step 4.4.a: Read the record item at episode_buffer[t] and unpack its 
                      values into local markers 't_state' and 't_action'. 
                      Create a coordinate key pair identifier 
                      pair = (t_state, t_action).
                      
    * Sub-step 4.4.b: If 'pair' does not exist as a key inside the 
                      'first_visit_time' dictionary, log its initial 
                      appearance time index by assigning: 
                      first_visit_time[pair] = t.

4.5 Run a backward processing loop tracking index counter variable 't' 
    parsing backward starting at terminal position pointer T - 1 down to 
    base value 0 using a step configuration of -1:
    
    * Sub-step 4.5.a: Deconstruct the history values from episode_buffer[t] 
                      into local workspace tags: 't_state', 't_action', 
                      and 't_reward'. Set pair = (t_state, t_action).
                      
    * Sub-step 4.5.b: Accumulate future discounted gains recursively using 
                      the exponential decay mathematical formula rule:
                      G = (gamma * G) + t_reward
                      
    * Sub-step 4.5.c: Verify first-visit uniqueness criteria: Check if the 
                      backward tracking position marker 't' is exactly equal 
                      to the index timestamp recorded at 
                      first_visit_time[pair]. If true, execute updates:
                      
                      1. Increment the visit metric frequency coordinates:
                         N_visits[t_state][t_action] += 1
                         
                      2. Isolate the past estimated return value:
                         old_q = Q_table[t_state][t_action]
                         
                      3. Apply the incremental temporal error update formula:
                         new_q = old_q + alpha * (G - old_q)
                         
                      4. Overwrite the array matrix cell value back into 
                         the tracking grid: Q_table[t_state][t_action] = new_q


 
STEP 5: [POST-EPISODE PROGRESS LOGGING PHASE]
 
5.1 Compute the arithmetic mean of all numeric cell metrics across the entire 
    2D 'Q_table' NumPy array matrix using a single matrix summary command, 
    and write the output value to a float variable named 'average_q'.

5.2 Construct a performance snapshot dataset row list keeping strict 
    positioning variables: 
    log_row = [episode, T, total_reward, average_q, epsilon]

5.3 Append the compiled performance record row list onto the master tracking 
    collection list repository: csv_log_data.append(log_row).

5.4 Wipe out the individual step transition memory queue to free memory 
    allocations for succeeding runs: set episode_buffer = []. Loop back to 
    processing initialization block STEP 2.


 
STEP 6: [AUTOMATED PERSISTENCE EXPORT & FILE SAVE PHASE]
 
6.1 Open a physical storage connection stream pointing to your directory 
    pathway destination route: '../model/MonteCarlo_Q_table.pkl' in binary 
    write mode. Dump the complete 'Q_table' matrix directly using object 
    serialization via pickle.

6.2 Establish a physical text writing file stream path targeting your workspace 
    output index location: '../model/MonteCarlo_Csv.csv' in write mode.

6.3 Commit an explicit structural tracking column header text label row into 
    the text stream defining your target metrics precisely:
    ["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"]

6.4 Write out the complete history array list blocks collected during training 
    directly onto the spreadsheet rows using a single block writer command: 
    writerows(csv_log_data).

6.5 Print confirmation statement text string reading: 
    "Training successfully completed."

6.6 Release memory resources, close system file handles, and terminate program.
 
    
"""
import csv
import pickle
import random
import numpy as np

class MonteCarlo:
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.99, epsilon=0.1,episodes=100_000):
        
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.action_space = []
        for i in range(num_actions):
            self.action_space.append(i)
        self.Q_table = np.zeros((num_states, num_actions))
        self.N_visits = np.zeros((num_states, num_actions))
        self.episodes=episodes
        self.episode_buffer = []
        self.csv_log_data = []

    def policy(self,state):
        action = int(np.argmax(self.Q_table[state]))
        if random.random() <= self.epsilon:
            action =random.choice(self.action_space)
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
        episodes = self.episodes
        for episode in range(1, episodes + 1):
            state,_ = env.reset()
            done = False

            total_reward = 0.0

            while not done:
                action = self.choose_action(state)
                next_state,reward,terminated, truncated,_ = env.step(action)
                done=terminated or truncated
                total_reward = total_reward + reward
                transition = (state, action, reward)
                self.episode_buffer.append(transition)
                state = next_state

            T = len(self.episode_buffer)
            G = 0.0

            first_visit_time = {}
            for t in range(T):
                t_state, t_action, t_reward = self.episode_buffer[t]
                pair = (t_state, t_action)
                if pair not in first_visit_time:
                    first_visit_time[pair] = t

            for t in range(T - 1, -1, -1):
                t_state, t_action, t_reward = self.episode_buffer[t]
                pair = (t_state, t_action)
                G = (self.gamma * G) + t_reward
                if t == first_visit_time[pair]:
                    self.N_visits[t_state][t_action] +=1
                    old_q = self.Q_table[t_state][t_action]
                    new_q = old_q + self.alpha * (G - old_q)
                    self.Q_table[t_state][t_action] = new_q
            average_q = np.mean(self.Q_table)
            log_row = [episode, T, total_reward, average_q, self.epsilon]
            self.csv_log_data.append(log_row)

            self.episode_buffer = []
        print("Training successfully completed.")
        env.close()


    def save(self):
        pickle.dump(self.Q_table, open("../model/MonteCarlo_Q_table.pkl", "wb"))
        with open("../model/MonteCarlo_Csv.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Episode", "Length", "Total_Reward", "Average_Q", "Exploration"]
            )
            writer.writerows(self.csv_log_data)

        print("All assets successfully exported.")
            
       