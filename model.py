"""
JEPA World Model from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_env_state
def init_env_state(room_size: int = 8, seed: int | None = None) -> torch.Tensor:
    # TODO: Initialize a random agent position state inside a square 2D room...

    if seed==None:
        return torch.tensor([0,0], dtype=torch.float32)
    # gen = torch.Generator()
    torch.manual_seed(seed)
    return torch.randint(0, room_size, size=(2,), dtype=torch.float32)

# Step 2 - apply_action
def apply_action(state: torch.Tensor, action: int, room_size: int = 8) -> torch.Tensor:
    # TODO: Apply a discrete action to the agent state with wall clamping.
    
    if action==0: # up
        x,y = state[0], state[1]-1
    elif action==1: # down
        x,y = state[0], state[1]+1
    elif action==2: #left
        x,y = state[0]-1, state[1]
    else: # right
        x,y = state[0]+1, state[1]
    
    return torch.Tensor([x,y]).clamp(0,room_size-1)

# Step 3 - render_observation
def render_observation(state: torch.Tensor, room_size: int = 8) -> torch.Tensor:
    # TODO: Render a (1, room_size, room_size) float32 obs with agent pixel 1.0...
    obs = torch.zeros(1, room_size, room_size)

    x, y = int(state[0]), int(state[1])
    obs[0, y, x] = 1.0

    return obs

# Step 4 - env_reset
def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Reset the environment by sampling a new state and its observation.
    state = init_env_state(room_size, seed)
    # print(state)
    return (state, render_observation(state, room_size))

# Step 5 - env_step
def env_step(state: torch.Tensor, action: int, room_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Advance the env by one action; return (next_state, next_observation).
    next_state = apply_action(state, action, room_size)
    return next_state, render_observation(next_state, room_size)

# Step 6 - collect_random_transitions
def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0) -> dict:
    # TODO: collect a dataset of (obs, action, next_obs, state, next_state) transitions...
    data = {}
    data['states'] = torch.empty((num_transitions, 2), dtype = torch.float32)
    data['next_states'] = torch.empty((num_transitions, 2), dtype = torch.float32)
    data['actions'] = torch.empty((num_transitions, ), dtype = torch.int64)
    data['observations'] = torch.empty((num_transitions, 1,room_size,room_size), dtype = torch.float32)
    data['next_observations'] = torch.empty((num_transitions, 1, room_size,room_size), dtype = torch.float32)

    torch.manual_seed(seed)
    state, obs = env_reset(room_size, seed)
    for j in range(num_transitions):
        
        action = torch.randint(0, 4, size=(1,), dtype=torch.int64).item()
        next_state, next_obs = env_step(state, action, room_size)
        
        data['states'][j] = state
        data['next_states'][j] = next_state
        data['actions'][j] = action
        data['observations'][j] = obs
        data['next_observations'][j] = next_obs

        state = next_state
        obs = next_obs

    return data

# Step 7 - build_transition_dataset
def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0) -> dict:
    # TODO: Build a JEPA training-ready transition dataset by collecting random transitions...
    return collect_random_transitions(num_transitions, room_size, seed)

# Step 8 - init_encoder_params
def init_encoder_params(obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0) -> dict:
    # TODO: Initialize parameters of a small CNN encoder that maps pixel observations to latent embeddings.
    torch.manual_seed(seed)

    conv1_w = torch.nn.Parameter(torch.randn(16,obs_channels,3,3)*0.1)
    conv2_w = torch.nn.Parameter(torch.randn(32,16,3,3)*0.1)

    conv1_b = torch.nn.Parameter(torch.zeros(16))
    conv2_b = torch.nn.Parameter(torch.zeros(32))

    H1_out = W1_out = (room_size+2*1-3)//1 + 1
    H2_out = W2_out = (H1_out+2*1-3)//2 + 1
    fc_w = torch.nn.Parameter(torch.randn(latent_dim, 32*H2_out*W2_out, )*0.1)
    fc_b = torch.nn.Parameter(torch.zeros((latent_dim,)))

    return {
        "conv1_w":conv1_w,
        "conv2_w":conv2_w,
        "conv1_b":conv1_b,
        "conv2_b":conv2_b,
        "fc_w":fc_w,
        "fc_b":fc_b
    }

# Step 9 - encoder_forward
import torch.nn.functional as F

def encoder_forward(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # TODO: Run a small two-layer CNN that maps pixel observations to latent embeddings.
    conv1_w = encoder_params['conv1_w']
    conv1_b = encoder_params['conv1_b']
    conv2_w = encoder_params['conv2_w']
    conv2_b = encoder_params['conv2_b']
    fc_w = encoder_params['fc_w']
    fc_b = encoder_params['fc_b']

    x = F.conv2d(obs, conv1_w, conv1_b, stride=1, padding=1)
    x = F.relu(x)

    x = F.conv2d(x, conv2_w, conv2_b, stride=2, padding=1)
    x = F.relu(x)

    x = x.flatten(start_dim=1)
    x = F.linear(x, fc_w, fc_b)

    return x

# Step 10 - init_target_encoder
def init_target_encoder(encoder_params: dict) -> dict:
    # TODO: Create the EMA target encoder by deep-copying the online encoder params.
    target_enc_dict = {}
    for k in encoder_params.keys():
        target_enc_dict[k] = encoder_params[k].clone().detach()
    return target_enc_dict

# Step 11 - ema_update
def ema_update(target_params: dict, encoder_params: dict, tau: float = 0.99) -> dict:
    # TODO: Refresh target encoder params via EMA of the online encoder.
    new_params = {}
    for k in encoder_params.keys():
        new_params[k] = (tau*target_params[k]+(1-tau)*encoder_params[k]).clone().detach()
    
    return new_params

# Step 12 - encode_batch
def encode_batch(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # TODO: Batch-encode observations into latent embeddings using encoder params.
    return encoder_forward(obs, encoder_params)

# Step 13 - init_predictor_params
def init_predictor_params(latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 64, seed: int = 0) -> dict:
    # TODO: Initialize and return a dict of MLP predictor parameters.
    torch.manual_seed(seed)
    return {
        'action_embed_w':torch.nn.Parameter(torch.randn(action_dim, latent_dim)*0.02),
        'fc1_w':torch.nn.Parameter(torch.randn(hidden_dim, 2*latent_dim)*0.02),
        'fc1_b':torch.nn.Parameter(torch.zeros(hidden_dim,)),
        'fc2_w':torch.nn.Parameter(torch.randn(latent_dim, hidden_dim)*0.02),
        'fc2_b':torch.nn.Parameter(torch.zeros(latent_dim,))
    }

# Step 14 - embed_action
def embed_action(actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Embed discrete actions into continuous vectors via a learned action embedding table.
    return predictor_params['action_embed_w'][actions]

# Step 15 - predictor_forward
import torch.nn.functional as F

def predictor_forward(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Implement predictor_forward, the forward pass of the action-conditioned dynamics predictor.
    
    action_emb = embed_action(actions, predictor_params)
    obs = torch.cat((embeddings, action_emb),dim=1)

    fc1_w = predictor_params['fc1_w']
    fc1_b = predictor_params['fc1_b']
    fc2_w = predictor_params['fc2_w']
    fc2_b = predictor_params['fc2_b']

    x = F.linear(obs, fc1_w, fc1_b)
    x = F.relu(x)
    x = F.linear(x, fc2_w, fc2_b)

    return x

# Step 16 - predict_next_embedding
def predict_next_embedding(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Predict the next latent embedding given current embeddings and actions...
    return predictor_forward(embeddings, actions, predictor_params)

# Step 17 - prediction_loss
def prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # TODO: Compute the JEPA prediction loss as mean squared error...
    # B, D = predicted.shape[0], predicted.shape[1]
    loss = (predicted-target)**2
    return loss.mean()

# Step 18 - variance_loss
def variance_loss(embeddings: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    # TODO: Compute VICReg variance hinge loss encouraging each dim std >= gamma.
    var = embeddings.var(dim=0) # shape (D,)
    std = torch.sqrt(var + eps) # shape (D,)
    loss = torch.mean(torch.relu(gamma-std))
    return loss

# Step 19 - covariance_loss
def covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    # TODO: Implement `covariance_loss` to compute the VICReg covariance regularization from embeddings.
    z = embeddings - embeddings.mean(dim=0, keepdim=True)
    C = z.T @ z / (embeddings.shape[0]-1) # shape D x D
    loss = (C.pow(2).sum() - C.diagonal().pow(2).sum()) / embeddings.shape[1]
    return loss

# Step 20 - vicreg_regularizer
def vicreg_regularizer(embeddings: torch.Tensor, var_weight: float = 1.0, cov_weight: float = 0.04, gamma: float = 1.0) -> torch.Tensor:
    # TODO: Combine variance and covariance terms into the VICReg regularizer...
    reg = var_weight*variance_loss(embeddings, gamma) + cov_weight*covariance_loss(embeddings)
    return reg

# Step 21 - jepa_loss
def jepa_loss(predicted: torch.Tensor, target: torch.Tensor, online_embeddings: torch.Tensor, pred_weight: float = 1.0, var_weight: float = 1.0, cov_weight: float = 0.04) -> torch.Tensor:
    # TODO: Compose the full JEPA objective from prediction and VICReg terms...
    loss = pred_weight*prediction_loss(predicted,target) + vicreg_regularizer(online_embeddings,var_weight,cov_weight)
    return loss

# Step 22 - collapse_metric
def collapse_metric(embeddings: torch.Tensor) -> torch.Tensor:
    # TODO: Measure collapse as the mean of per-dimension batch stds
    return embeddings.std(dim=0).mean()

# Step 23 - jepa_training_step
def jepa_training_step(batch: dict, encoder_params: dict, target_params: dict, predictor_params: dict, lr: float = 1e-3, tau: float = 0.99) -> tuple[dict, dict, dict, float, float]:
    # TODO: Perform one full JEPA gradient update on a batch of transitions
    
    obs = batch['observations']
    actions = batch['actions']
    next_obs = batch['next_observations']

    online = encode_batch(obs, encoder_params)
    with torch.no_grad():
        target = encode_batch(next_obs, target_params)

    predicted = predict_next_embedding(online, actions, predictor_params)
    
    loss_value = jepa_loss(predicted, target, online)
    collapse_value = collapse_metric(online.detach()).item()

    for p in encoder_params.keys():
        if encoder_params[p].grad is not None:
            encoder_params[p].grad = None
    
    for p in predictor_params.keys():
        if predictor_params[p].grad is not None:
            predictor_params[p].grad = None

    loss_value.backward()

    updated_encoder_params = encoder_params.copy()
    updated_predictor_params = predictor_params.copy()
    for p in encoder_params.keys():
        updated_encoder_params[p] = (encoder_params[p] - lr*encoder_params[p].grad).detach().requires_grad_(True) if encoder_params[p].grad is not None else encoder_params[p].detach().requires_grad_(True)

    for p in predictor_params.keys():
        updated_predictor_params[p] = (predictor_params[p] - lr*predictor_params[p].grad).detach().requires_grad_(True) if predictor_params[p].grad is not None else predictor_params[p].detach().requires_grad_(True)

    with torch.no_grad():
        updated_target_params = ema_update(target_params, updated_encoder_params, tau)

    return (updated_encoder_params, updated_target_params, updated_predictor_params, loss_value.item(), collapse_value)

# Step 24 - train_jepa
def train_jepa(dataset: dict, encoder_params: dict, target_params: dict, predictor_params: dict, num_steps: int = 50, batch_size: int = 32, lr: float = 1e-3, tau: float = 0.99, seed: int = 0) -> tuple[dict, dict, dict, list]:
    # TODO: Train JEPA for num_steps with collapse monitoring, return params + history
    torch.manual_seed(seed)

    N = dataset['observations'].shape[0]
    batch = {}
    history = []

    for i in range(num_steps):
        batch_idx = torch.randint(0, N, (batch_size,))
        for k in dataset.keys():
            batch[k] = dataset[k][batch_idx]
    
        encoder_params, target_params, predictor_params, loss_value, collapse_value = jepa_training_step(batch, encoder_params, target_params, predictor_params, lr, tau)
        history.append({"loss":loss_value,"collapse":collapse_value})
    
    return (encoder_params, target_params, predictor_params, history)

# Step 25 - rollout_latent_dynamics
def rollout_latent_dynamics(initial_embedding: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # TODO: Roll out multi-step latent dynamics via the action-conditioned predictor...
    unbatched = initial_embedding.dim() == 1
    if unbatched: # unbatched
        initial_embedding = initial_embedding.unsqueeze(0)
        
        
    B = initial_embedding.shape[0]
    if actions.dim()==1:
        actions = actions.unsqueeze(0).expand(B,-1)

    
    
    latents_list = [initial_embedding]
    current = initial_embedding
    for t in range(actions.shape[1]):
        res = predict_next_embedding(current, actions[:,t], predictor_params)
        current = res
        latents_list.append(current)
    
    traj = torch.stack(latents_list, dim=0)
    if unbatched:
        traj = traj.squeeze(1)

    return traj

# Step 26 - multi_step_prediction_error
def multi_step_prediction_error(dataset: dict, encoder_params: dict, target_params: dict, predictor_params: dict, horizon: int = 5, num_samples: int = 32) -> float:
    # TODO: Evaluate multi-step latent prediction accuracy via mean MSE over samples
    
    # read obs, action, next_obs from dataset
    # raise ValueError(f"Keys: {list(ds.keys())}")
    obs = dataset['observations'] 
    actions = dataset['actions']
    next_obs = dataset['next_observations']

    # pick num_samples traj with leaving room for horizn steps
    N = obs.shape[0]
    valid_idx = range(min(num_samples,N-horizon))

    total_mse = 0.0
    with torch.no_grad():
        for j in valid_idx:
            init_obs = obs[j:j+1]
            init_actions = actions[j:j+horizon]
            init_next_obs = next_obs[j:j+horizon]
            initial_embedding = encode_batch(init_obs, encoder_params)
            rollout = rollout_latent_dynamics(initial_embedding, init_actions, predictor_params)
            true_embedding = encode_batch(init_next_obs, target_params)
            total_mse += ((rollout[1:]-true_embedding)**2).mean().item()

    return total_mse/len(valid_idx)

# Step 27 - init_linear_probe
def init_linear_probe(latent_dim: int = 32, state_dim: int = 2, seed: int = 0) -> dict:
    # TODO: Initialize a linear probe that maps latent embeddings to true agent state (x, y).
    torch.manual_seed(seed)

    w = torch.randn(state_dim,latent_dim)*0.01
    b = torch.zeros(state_dim,)

    probe = {
        "w":w,
        "b":b
    }

    return probe

# Step 28 - train_linear_probe
def train_linear_probe(embeddings: torch.Tensor, states: torch.Tensor, probe_params: dict, num_steps: int = 100, lr: float = 1e-2) -> dict:
    # TODO: Train the linear probe via MSE regression from frozen embeddings to true agent states.
    w = probe_params['w'].detach().clone().requires_grad_(True)
    b = probe_params['b'].detach().clone().requires_grad_(True)

    for n in range(num_steps):
        pred = embeddings @ w.T + b
        loss = torch.mean((pred-states) ** 2)
        loss.backward()

        with torch.no_grad():
            w -= lr*w.grad
            b -= lr*b.grad
        w.grad = None
        b.grad = None

    params = {"w":w.detach().clone(), "b":b.detach().clone()}
    
    return params

# Step 29 - probe_state_recovery
def probe_state_recovery(dataset: dict, encoder_params: dict, probe_params: dict | None = None, num_probe_steps: int = 100) -> dict:
    # TODO: Encode observations, train linear probe, report state recovery metrics
    
    obs = dataset['observations']
    states = dataset['states']

    embeddings = encode_batch(obs, encoder_params).detach()
    D = embeddings.shape[1]

    if probe_params is None:
        probe_params = init_linear_probe(D, states.shape[-1], 0)

    # raise ValueError(f"w: {probe_params['w'].shape}") # [2,32]
    # raise ValueError(f"embeddings: {embeddings.shape}") # [16,32]

    trained_probe = train_linear_probe(embeddings, states, probe_params, num_probe_steps)

    pred = embeddings@trained_probe['w'].T + trained_probe['b']
    mse = torch.mean((pred-states)**2).item()
    mae = torch.mean(torch.abs(pred-states)).item()

    d = {
        "mse":mse,
        "mean_abs_error":mae,
        "probe_params":trained_probe
    }

    return d

# Step 30 - encode_goal
def encode_goal(goal_state: torch.Tensor, encoder_params: dict, room_size: int = 8) -> torch.Tensor:
    # TODO: Convert a desired agent position into a latent goal embedding.
    obs = render_observation(goal_state, room_size)
    enc = encoder_forward(obs.unsqueeze(0), encoder_params).squeeze(0)

    return enc

# Step 31 - latent_cost
def latent_cost(latents, goal_embedding):
    # TODO: Compute squared L2 distance from each latent embedding to a goal embedding...
    return ((latents - goal_embedding)**2).sum(dim=-1)

# Step 32 - sample_action_sequences
def sample_action_sequences(n_sequences, horizon, n_actions):
    # TODO: Sample random discrete action sequences for random-shooting MPC...
    return torch.randint(0, n_actions, (n_sequences, horizon))

# Step 33 - score_action_sequences
def score_action_sequences(start_embedding, action_sequences, goal_embedding, predictor_params):
    # TODO: Score each action sequence by cumulative latent distance to the goal...
    N = action_sequences.shape[0]
    start = start_embedding.unsqueeze(0).expand(N,-1)

    latents = rollout_latent_dynamics(start, action_sequences, predictor_params)
    costs = latent_cost(latents[1:], goal_embedding).sum(dim=0)

    return costs

# Step 34 - select_best_plan
def select_best_plan(action_sequences, costs):
    # TODO: Return the action sequence with the lowest cost from the candidates.
    idx = torch.argmin(costs).item()
    return action_sequences[idx]

# Step 35 - mpc_step
def mpc_step(start_embedding, goal_embedding, predictor_params, n_sequences, horizon, n_actions):
    # TODO: Perform one random-shooting MPC step; return first action of best plan
    
    seq = sample_action_sequences(n_sequences, horizon, n_actions)
    scores = score_action_sequences(start_embedding, seq, goal_embedding, predictor_params)

    plan = select_best_plan(seq, scores)
    action = plan[0].item()
    # raise ValueError(f"action :{action}")

    return action

# Step 36 - run_mpc_episode
def run_mpc_episode(encoder_params, predictor_params, goal_pos, room_size, agent_size, max_steps, n_sequences, horizon, n_actions):
    # TODO: Run a closed-loop random-shooting MPC episode toward a goal position.
    

    goal = torch.tensor(goal_pos, dtype=torch.float32)
    

    state, obs = env_reset(room_size)
    

    def reached(state):
        return int(state[0])==int(goal[0]) and int(state[1])==int(goal[1])

    steps = 0
    with torch.no_grad():
        goal_embedding = encode_goal(goal, encoder_params, room_size)
        success = reached(state)
        result = {
            'success':success,
            'final_distance':0.0,
            'steps':steps,
            'trajectory':[(state[0].item(),state[1].item())]
        }
        while not success and steps < max_steps:
            
            start_embedding = encode_batch(obs.unsqueeze(0), encoder_params).squeeze(0)

            action = mpc_step(start_embedding, goal_embedding, predictor_params, n_sequences, horizon, n_actions)

            state, obs = env_step(state, action, room_size)
            result['trajectory'].append((state[0].item(),state[1].item()))

            success = reached(state)
            steps+=1
            
        result['success'] = success
        result['final_distance'] = torch.sqrt((state[0]-goal[0])**2 + (state[1]-goal[1])**2).item()
        result['steps'] = steps
        
    
    return result

# Step 37 - evaluate_planner
def evaluate_planner(encoder_params, predictor_params, room_size, agent_size, n_episodes, max_steps, n_sequences, horizon, n_actions):
    # TODO: Evaluate the random-shooting MPC planner over multiple random start-goal episodes
    
    success_count = 0
    step_count = 0
    total_dist = 0.0

    for n in range(n_episodes):
        goal_pos = torch.randint(0, room_size, (2,)).float()

        res = run_mpc_episode(encoder_params, predictor_params, goal_pos, room_size, agent_size, max_steps, n_sequences, horizon, n_actions)

        if res['success']:
            success_count+=1 
        step_count+=res['steps']
        total_dist+=res['final_distance']

    return {
        'mean_final_distance':(total_dist/n_episodes),
        'mean_steps':step_count/n_episodes,
        'success_rate':success_count/n_episodes
    }

# Step 38 - jepa_world_model_experiment (not yet solved)
# TODO: implement

