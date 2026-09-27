# Deliverable 2: Formal MDP Specification and Simulation Dynamics
**Chapter:** Methodology / Theoretical Framework  
**Project:** Precision Agriculture Crop Recommendation via Reinforcement Learning and Gradient Boosted Surrogates  
**Target Codebase:** [agricultural_reinforcement_learning](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning)  
**Implementation Source:** [src/envs/crop_env.py](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/envs/crop_env.py)

---

## 1. Mathematical Formalization of the Agricultural Decision Process

The agricultural planting decision problem is formalized as a **Markov Decision Process (MDP)** defined by the 5-tuple:

$$\mathcal{M} = \left(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma\right)$$

Because the agricultural planting cycle operates as an episodic seasonal allocation where pedoclimatic, soil, and regional conditions are evaluated prior to sowing and produce a harvest payoff at the end of the cultivation window, the system belongs to the specialized class of **Contextual Multi-Armed Bandits** or **Single-Stage Contextual Markov Decision Processes (CMDP)** with horizon $T=1$.

```mermaid
graph TD
    subgraph Environment ["Gymnasium Environment: CropRecommendationEnv"]
        Context["Context Generation s ~ D_s"] --> OBS["Observation State s in R^36"]
        OBS --> Agent["DQN Policy pi(a | s)"]
        Agent --> Act["Selected Crop Action a in {0..5}"]
        Act --> FeatureRep["Feature Reparameterization phi(s, a)"]
        FeatureRep --> Surrogate["XGBoost Surrogate Model f_XGB"]
        Surrogate --> Yield["Biophysical Yield: Y_hat (ton/ha)"]
        Yield --> EconEngine["Economic Reward Engine"]
        EconEngine --> Rew["Reward: R = Net Profit / 100"]
        EconEngine --> Term["Terminated: True"]
    end
```

---

## 2. State Space ($\mathcal{S}$)

### 2.1 Dimensionality, Data Representation, and Bounds
The state space $\mathcal{S} \subset \mathbb{R}^{36}$ is continuous and bounded, encapsulating the static pedological properties, dynamic meteorological parameters, geographic markers, and operational farm conditions. 

In [src/envs/crop_env.py](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/src/envs/crop_env.py#L27-L35), the observation space is registered as a Gymnasium `Box`:
$$\mathcal{S} = \left\{ s \in \mathbb{R}^{36} \;\middle|\; s_{\min} \le s \le s_{\max}, \; \text{dtype} = \texttt{float32} \right\}$$

The 36-dimensional state vector is partitioned into two distinct functional segments:
1. **$s_{[0:22]}$ (Categorical Indicators, $\mathbb{B}^{22}$):** One-hot encoded representations of soil taxonomy, irrigation infrastructure, crop category template, agricultural season, and geographic region.
2. **$s_{[22:36]}$ (Physicochemical & Meteorological Telemetry, $\mathbb{R}^{14}$):** Continuous measurements of soil chemistry, atmospheric parameters, and input allocations.

### 2.2 Complete State Feature Catalog

| Index | Feature Name | Space / Type | Operational Range $[s_{\min}, s_{\max}]$ | Empirical Mean | Units / Physical Interpretation |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | `Soil_Type_Clay` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Indicator for heavy clay soil texture |
| **1** | `Soil_Type_Loamy` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Indicator for balanced loamy soil texture |
| **2** | `Soil_Type_Sandy` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Indicator for coarse sandy soil texture |
| **3** | `Soil_Type_Silt` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Indicator for fine silt soil texture |
| **4** | `Irrigation_Canal` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Surface gravity canal water delivery |
| **5** | `Irrigation_Drip` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Micro-irrigation pressurized drip lines |
| **6** | `Irrigation_Rainfed` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Purely pluviometric rainfall supply |
| **7** | `Irrigation_Sprinkler`| Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.25$ | Pressurized overhead sprinkler coverage |
| **8** | `Crop_Cotton` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Cotton |
| **9** | `Crop_Maize` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Maize |
| **10** | `Crop_Potato` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Potato |
| **11** | `Crop_Rice` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Rice |
| **12** | `Crop_Sugarcane` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Sugarcane |
| **13** | `Crop_Wheat` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.167$ | State slot representing Wheat |
| **14** | `Season_Kharif` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.333$ | Monsoon/wet cropping season |
| **15** | `Season_Rabi` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.333$ | Winter/dry cropping season |
| **16** | `Season_Zaid` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.333$ | Summer transition cropping season |
| **17** | `Region_Central` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.20$ | Geographic zone: Central agricultural valley |
| **18** | `Region_East` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.20$ | Geographic zone: Eastern lowlands/Amazon |
| **19** | `Region_North` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.20$ | Geographic zone: Northern highland zone |
| **20** | `Region_South` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.20$ | Geographic zone: Southern coastal plain |
| **21** | `Region_West` | Binary $\{0, 1\}$ | $[0.0, 1.0]$ | $0.20$ | Geographic zone: Western coastal valleys |
| **22** | `N` | Continuous | $[30.0, 179.0]$ | $104.98$ | Available soil Nitrogen ($\text{kg/ha}$) |
| **23** | `P` | Continuous | $[15.0, 99.0]$ | $56.81$ | Available soil Phosphorus ($\text{kg/ha}$) |
| **24** | `K` | Continuous | $[20.0, 149.0]$ | $85.01$ | Available soil Potassium ($\text{kg/ha}$) |
| **25** | `Soil_pH` | Continuous | $[4.80, 8.20]$ | $6.50$ | Potential of Hydrogen (soil acidity/alkalinity) |
| **26** | `Soil_Moisture` | Continuous | $[15.00, 64.99]$ | $40.08$ | Volumetric soil moisture content ($\%$) |
| **27** | `Organic_Carbon` | Continuous | $[0.30, 1.60]$ | $0.96$ | Soil organic carbon concentration ($\%$) |
| **28** | `Temperature` | Continuous | $[10.00, 40.00]$ | $25.10$ | Mean ambient air temperature ($^\circ\text{C}$) |
| **29** | `Humidity` | Continuous | $[30.01, 89.99]$ | $59.89$ | Relative atmospheric humidity ($\%$) |
| **30** | `Rainfall` | Continuous | $[300.70, 2799.26]$ | $1546.69$ | Cumulative precipitation ($\text{mm}$) |
| **31** | `Sunlight_Hours` | Continuous | $[4.00, 11.00]$ | $7.51$ | Mean photoperiod exposure ($\text{hours/day}$) |
| **32** | `Wind_Speed` | Continuous | $[1.00, 18.00]$ | $9.50$ | Surface wind velocity ($\text{km/h}$) |
| **33** | `Altitude` | Continuous | $[0.0, 2199.0]$ | $1103.36$ | Elevation above sea level ($\text{m a.s.l.}$) |
| **34** | `Fertilizer_Used` | Continuous | $[60.00, 349.96]$ | $205.99$ | Chemical fertilizer amendment ($\text{kg/ha}$) |
| **35** | `Pesticide_Used` | Continuous | $[0.00, 25.00]$ | $12.53$ | Chemical crop protection applied ($\text{kg/ha}$) |

### 2.3 Observability Classification (MDP vs. POMDP)
The environment satisfies the **Markov Property under Full Observability**:

$$\mathbb{P}\left(R_{t+1}, S_{t+1} \;\middle|\; S_t, A_t, S_{t-1}, A_{t-1}, \dots, S_0, A_0\right) = \mathbb{P}\left(R_{t+1}, S_{t+1} \;\middle|\; S_t, A_t\right)$$

Because the state observation $s_t$ fully identifies the pedoclimatic and operational context needed by the surrogate model $f_{\text{XGB}}$ to determine expected harvest biomass without latent variables or hidden state estimators, the environment is strictly an **MDP**, not a POMDP.

---

## 3. Action Space ($\mathcal{A}$)

### 3.1 Formal Definition and Bounds
The action space is defined as a finite discrete set:

$$\mathcal{A} = \left\{0, 1, 2, 3, 4, 5\right\} \equiv \mathcal{C}$$

Where each discrete integer $a \in \mathcal{A}$ uniquely maps to one candidate agricultural crop species:

$$\mathcal{C} = \left\{ \text{Cotton}, \text{Maize}, \text{Potato}, \text{Rice}, \text{Sugarcane}, \text{Wheat} \right\}$$

In Gymnasium, this is specified as:
```python
self.action_space = spaces.Discrete(6)
```

### 3.2 Action Semantics and Mapping

| Action Index ($a$) | Crop Label | Agronomic Category | Economic Market Price $p_m(a)$ ($\$/\text{unit}$) | Input Production Cost $c_{\text{in}}(a)$ ($\$/\text{ha}$) |
| :---: | :--- | :--- | :---: | :---: |
| **$0$** | Cotton (*Gossypium hirsutum*) | Fiber Cash Crop | $\$296.00$ | $\$148.00$ |
| **$1$** | Maize (*Zea mays*) | Cereal Grain | $\$18.26$ | $\$18.26$ |
| **$2$** | Potato (*Solanum tuberosum*) | Starch Tuber | $\$38.00$ | $\$760.00$ |
| **$3$** | Rice (*Oryza sativa*) | Cereal Grain | $\$36.00$ | $\$108.00$ |
| **$4$** | Sugarcane (*Saccharum officinarum*) | Sugar / Biomass | $\$41.18$ | $\$20.59$ |
| **$5$** | Wheat (*Triticum aestivum*) | Cereal Grain | $\$23.00$ | $\$69.00$ |

*Market price and cost parameters are sourced from the municipal agricultural market database ([database/insert.sql](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/database/insert.sql)), referencing Ecuadorian agricultural statistics.*

---

## 4. Reward Function Formulation ($\mathcal{R}$)

### 4.1 Mathematical Formulation
The scalar reward $R(s, a, s')$ quantifies the net economic return per hectare resulting from planting crop $a$ under context $s$.

$$\hat{Y}(s, a) = \max\left(0, \; f_{\text{XGB}}\left(\phi(s, a)\right)\right)$$

$$\text{Gross Revenue}(s, a) = \hat{Y}(s, a) \cdot p_{\text{market}}(a)$$

$$\text{Net Profit}(s, a) = \text{Gross Revenue}(s, a) - c_{\text{input}}(a) = \hat{Y}(s, a) \cdot p_{\text{market}}(a) - c_{\text{input}}(a)$$

$$R(s, a) = \frac{\text{Net Profit}(s, a)}{\sigma_R} = \frac{\hat{Y}(s, a) \cdot p_{\text{market}}(a) - c_{\text{input}}(a)}{100.0}$$

Where:
- $\phi: \mathcal{S} \times \mathcal{A} \to \mathbb{R}^{36}$ represents the feature reparameterization operator:
  $$\phi(s, a)_i = \begin{cases} 0.0 & \text{for } i \in \{8, 9, 10, 11, 12, 13\} \setminus \{8 + a\} \\ 1.0 & \text{for } i = 8 + a \\ s_i & \text{otherwise} \end{cases}$$
- $f_{\text{XGB}}: \mathbb{R}^{36} \to \mathbb{R}$ is the frozen pre-trained surrogate regressor ([models/xgb_regressor.pkl](file:///c:/Users/jairo/Documents/GitHub/agricultural_reinforcement_learning/models/xgb_regressor.pkl)).
- $\max(0, \cdot)$ enforces non-negativity of biological harvest biomass.
- $p_{\text{market}}(a)$ is the market price per unit of harvested yield.
- $c_{\text{input}}(a) = p_{\text{market}}(a) \cdot \text{units\_required}(a)$ is the operational cost of seeds, fertilizers, and field preparation per hectare.
- $\sigma_R = 100.0$ is the reward scaling denominator.

### 4.2 Reward Shaping Rationale
1. **Biological Realism:** Enforcing $\hat{Y} \ge 0$ prevents negative physical yields in anomalous weather states.
2. **Economic Trade-off:** By explicitly deducting production costs ($c_{\text{input}}$), crops requiring heavy seed capital (such as Potato at $\$760.00/\text{ha}$) are penalized unless expected yield exceeds the break-even threshold:
   $$\hat{Y}_{\text{break-even}}(a) = \frac{c_{\text{input}}(a)}{p_{\text{market}}(a)}$$
3. **Variance Normalization:** Unscaled raw agricultural profits vary between $-\$760.00$ and $+\$3,500.00\ \$/\text{ha}$. Passing unscaled rewards into a neural network destabilizes TD loss gradients ($\mathbb{E}[\delta^2] \approx 10^7$). Dividing by $\sigma_R = 100.0$ rescales the reward into $[-7.6, +35.0]$, placing gradients into a stable operational range for the Adam optimizer without altering the optimal policy:
   $$\arg\max_{\pi} \mathbb{E}\left[\frac{R}{\sigma_R}\right] \equiv \arg\max_{\pi} \mathbb{E}[R]$$

---

## 5. Discount Factor ($\gamma$) and Horizon ($T$)

### 5.1 Episode Horizon and Truncation
- **Episode Length:** $T = 1$ interaction step per episode.
- **Termination Flag (`terminated`):** Set to `True` at the completion of step 1.
- **Truncation Flag (`truncated`):** Set to `False` (no artificial timeout interruption).
- **Terminal State:** Absorbing terminal state $\emptyset$.

### 5.2 Theoretical Discount Factor
The discount factor is set to:

$$\gamma = 0.0$$

#### Formal Justification:
In multi-stage continuous RL problems ($T \to \infty$), $\gamma \in (0, 1)$ establishes the present discounted value of future states $\sum_{t=0}^{\infty} \gamma^t R_{t+1}$. For a single-stage contextual decision problem:
$$G_t = \sum_{k=0}^{T - t - 1} \gamma^k R_{t+k+1} = \gamma^0 R_{t+1} = R_{t+1}$$
Because there are no subsequent actions in the trajectory, $\gamma = 0.0$ prevents the agent from attempting to bootstrap value from terminal states, collapsing the Bellman optimality equation into exact action-value regression:
$$Q^*(s, a) = R(s, a)$$

---

## 6. Environment Dynamics and State Transition ($\mathcal{P}$)

### 6.1 State Transition Probability Function
The transition kernel $\mathcal{P}(s' \mid s, a)$ is given by:

$$\mathcal{P}(s' \mid s, a) = \begin{cases} 1.0 & \text{if } s' = \emptyset \; (\text{absorbing terminal state}) \\ 0.0 & \text{otherwise} \end{cases}$$

Upon environment reset, a new pedoclimatic context $s_0$ is sampled from the empirical empirical distribution $\mathcal{D}_s$:

$$s_0 \sim \mathcal{D}_s \equiv \mathcal{U}\left(\left[s_{\min}, s_{\max}\right]\right)$$

### 6.2 Step Execution Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor Agent as RL Agent (DQN Policy)
    participant Env as CropRecommendationEnv
    participant Preproc as Feature Operator phi(s, a)
    participant Surrogate as XGBoost Surrogate (f_XGB)
    participant RewardEngine as Economic Profit Engine

    Agent->>Env: step(action a in {0..5})
    Note over Env: 1. Validate & clamp action index
    Env->>Preproc: Pass current_state s and action a
    Note over Preproc: 2. Zero one-hot slice s[8:14], set s[8+a] = 1.0
    Preproc->>Surrogate: Query predict(features, is_preprocessed=True)
    Surrogate-->>Env: Raw predicted yield Y_hat in ton/ha
    Note over Env: 3. Rectify yield: max(0.0, Y_hat)
    Env->>RewardEngine: Compute: Gross = Y_hat * p_market[a]
    RewardEngine->>RewardEngine: Compute: Profit = Gross - c_input[a]
    RewardEngine-->>Env: Scaled reward: R = Profit / 100.0
    Note over Env: 4. Build info dict, set terminated=True
    Env-->>Agent: (current_state, reward, terminated=True, truncated=False, info)
```

### 6.3 Algorithmic Execution Logic

```python
# Algorithmic Specification: Environment Step Function
def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
    # Phase 1: Action Validation
    assert self.action_space.contains(action), f"Invalid action {action}"

    # Phase 2: Feature Reparameterization (phi(s, a))
    features = self.current_state.copy().reshape(1, -1)
    features[0, 8:14] = 0.0          # Clear all crop one-hot indicators
    features[0, 8 + action] = 1.0    # Set selected crop indicator

    # Phase 3: Surrogate Biophysical Inference
    raw_yield = float(self.yield_model.predict(features, is_preprocesed=True)[0])
    predicted_yield = max(0.0, raw_yield)

    # Phase 4: Economic Reward Engine
    gross_revenue = predicted_yield * self.crop_market_prices[action]
    net_profit = gross_revenue - self.crop_input_costs[action]
    reward = net_profit / 100.0

    # Phase 5: Termination Flags & Diagnostics
    terminated = True
    truncated = False
    info = {
        "crop": self.crop_labels[action],
        "predicted_yield_ton_ha": predicted_yield,
        "net_profit": net_profit
    }

    return self.current_state, reward, terminated, truncated, info
```

---

## 7. Diagnostic Info Payload Specification

Every transition emits a telemetry dictionary `info` containing ground-truth agronomic and monetary metrics for auditability:

```json
{
  "crop": "Sugarcane",
  "predicted_yield_ton_ha": 74.3218,
  "net_profit": 3039.6892
}
```

- **`crop` ($\texttt{str}$):** Common name of the recommended crop.
- **`predicted_yield_ton_ha` ($\texttt{float}$):** Estimated biophysical biomass yield.
- **`net_profit` ($\texttt{float}$):** Unscaled net farm income in USD per hectare ($\$/\text{ha}$).
