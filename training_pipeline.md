# Panda-gym — training & evaluation process map

Left→right pipeline with **alternate routes** (if/else branches) for the environment
configuration, the control mode, and the controller/"algorithm" at evaluation time.
Render on GitHub, in mermaid.live, or with a VS Code Mermaid extension.

Honesty notes encoded below:
- There is **one robot** (Panda). The "different robot" variation is really its **control
  mode** (`ee` = 3-D xyz vs `joints` = 7-D), so that's the branch.
- The only **training** algorithm is **TQC + HER**. The "multiple algos" fan-out happens at
  **control/eval** time: the trained TQC policy *or* 1 of 4 distilled classical models.

```mermaid
flowchart LR
    S([" Goal: train and evaluate the Panda arm "]):::se

    %% ===== 1 · choose the environment (24 combos) =====
    subgraph CFG["1 · Configure environment — 24 possible env IDs"]
        direction TB
        TASK{"Which task?"}:::dec
        REW{"Reward type?"}:::dec
        CTL{"Control mode?"}:::dec
        ENVID["env_id =<br/>Panda{Task}{Joints}{Dense}-v3<br/>6 tasks × 2 rewards × 2 controls = 24"]:::cfg
        TASK -->|Reach| ENVID
        TASK -->|Push| ENVID
        TASK -->|Slide| ENVID
        TASK -->|PickAndPlace| ENVID
        TASK -->|Stack| ENVID
        TASK -->|Flip| ENVID
        REW -->|sparse 0 / -1| ENVID
        REW -->|dense ⇒ +Dense| ENVID
        CTL -->|ee — 3-D xyz| ENVID
        CTL -->|joints ⇒ +Joints, 7-D| ENVID
    end

    %% ===== 2 · build env (composition pattern) =====
    subgraph BUILD["2 · Build env (composition)"]
        direction TB
        PANDA[["Panda robot<br/>the only robot"]]:::rl
        TOBJ[["Task object<br/>goal · reward · is_success"]]:::rl
        RTE{{"RobotTaskEnv<br/>robot + task"}}:::rl
        ENV(["Dict obs:<br/>observation /<br/>achieved_goal /<br/>desired_goal"]):::rl
        PANDA --> RTE
        TOBJ --> RTE
        RTE --> ENV
    end

    %% ===== 3 · train the RL policy =====
    subgraph TRAINS["3 · Train RL policy"]
        direction TB
        TRAIN["train_tqc.py<br/>TQC + HER replay<br/>ETA + optional checkpoints"]:::rl
        ZIP[("models/⟨env⟩/tqc.zip<br/>trained RL policy")]:::data
        TRAIN --> ZIP
    end

    %% ===== 4 · use / evaluate the RL policy =====
    subgraph EVAL["4 · Use the RL policy"]
        direction TB
        USE{"How to use it?"}:::dec
        ENJOY["enjoy.py<br/>quick success rate"]:::rl
        TEST["test.py<br/>per-step rollout logging"]:::rl
        CSV[/"results/log_test_⟨env⟩_TQC_*.csv"/]:::io
        RLPLOT[/"CDF + histogram PNGs"/]:::io
        USE -->|just check| ENJOY
        USE -->|log + plot| TEST
        USE -->|distill it| TEST
        TEST --> CSV
        TEST --> RLPLOT
    end

    %% ===== 5 · distill into classical ML (optional, downstream) =====
    subgraph MLD["5 · Distill policy → classical ML (optional)"]
        direction TB
        FEAT["feature engineering<br/>goal_error · goal_dist · progress<br/>ee_accel · prev_action → delta_action"]:::ml
        HOW{"notebook or<br/>script?"}:::dec
        NB["ml-linking.ipynb<br/>interactive"]:::ml
        DS["distill.py --env<br/>headless / parallel"]:::ml
        FIT["train 4 regressors<br/>80/20 split, predict delta_action"]:::ml
        MLR[("models/LR")]:::data
        MSVM[("models/SVM")]:::data
        MRF[("models/RF")]:::data
        MXGB[("models/XGBoost")]:::data
        FEAT --> HOW
        HOW -->|interactive| NB
        HOW -->|headless| DS
        NB --> FIT
        DS --> FIT
        FIT -->|LinearRegression| MLR
        FIT -->|SVR rbf| MSVM
        FIT -->|RandomForest| MRF
        FIT -->|XGBRegressor| MXGB
    end

    %% ===== 6 · drive the env with a distilled model =====
    subgraph DRIVE["6 · Drive env with a distilled model"]
        direction TB
        PICK{"Which distilled<br/>controller?"}:::dec
        TESTML["test_ml.py<br/>build features live →<br/>predict delta → clip → step env"]:::ml
        CSV2[/"results/log_test_⟨env⟩_⟨MODEL⟩_*.csv"/]:::io
        PICK -->|LR / SVM / RF / XGBoost| TESTML
        TESTML --> CSV2
    end

    %% ===== 7 · compare all controllers =====
    subgraph COMPARE["7 · Compare"]
        direction TB
        CMP["compare_plot.py<br/>rolling success rate per model"]:::cmp
        FINAL([compare_⟨env⟩.png<br/>TQC vs LR/SVM/RF/XGBoost]):::se
        CMP --> FINAL
    end

    %% ----- cross-stage wiring (the left→right spine) -----
    S --> TASK
    S --> REW
    S --> CTL
    ENVID --> PANDA
    ENVID --> TOBJ
    ENV --> TRAIN
    ZIP --> USE
    CSV --> FEAT
    MLR --> PICK
    MSVM --> PICK
    MRF --> PICK
    MXGB --> PICK
    CSV --> CMP
    CSV2 --> CMP

    %% ----- styling -----
    classDef se   fill:#d7f5dd,stroke:#1b7f37,stroke-width:2px,color:#06310f;
    classDef dec  fill:#fff2cc,stroke:#d6b656,stroke-width:1.5px,color:#5a4500;
    classDef cfg  fill:#e8e0ff,stroke:#7a5af0,stroke-width:1.5px,color:#23145e;
    classDef rl   fill:#dbe9ff,stroke:#2f6fd0,stroke-width:1.5px,color:#0b2e5e;
    classDef ml   fill:#f3dcff,stroke:#9b3fd0,stroke-width:1.5px,color:#3d0a5e;
    classDef data fill:#eeeeee,stroke:#777777,stroke-width:1.5px,color:#222222;
    classDef io   fill:#fde8d0,stroke:#cc7a00,stroke-width:1.3px,color:#5a3300;
    classDef cmp  fill:#d9f7f3,stroke:#179e8c,stroke-width:1.5px,color:#06453d;
```

## Shape & colour legend

| Shape | Meaning | Mermaid token |
|---|---|---|
| Stadium (green) | start / final artifact | `([ ])` |
| Diamond (yellow) | decision / if-else branch | `{ }` |
| Hexagon | composition step (`RobotTaskEnv`) | `{{ }}` |
| Subroutine box | sub-component (robot, task) | `[[ ]]` |
| Cylinder (grey) | saved model / data store on disk | `[( )]` |
| Parallelogram (orange) | CSV / plot output | `[/ /]` |
| Rectangle | a script / process step | `[ ]` |

**Colour families:** blue = RL track (`train_tqc.py` → `enjoy.py`/`test.py`),
purple = ML-distillation track (`ml-linking.ipynb`/`distill.py` → `test_ml.py`),
teal = comparison, grey = on-disk artifacts, orange = run logs/plots.

## The three "alternate route" axes you asked for

1. **Environment** (stage 1): `task` ×6 · `reward` ×2 · `control` ×2 → 24 env IDs.
2. **Control mode = the robot variation** (stage 1, `CTL`): `ee` (3-D) vs `joints` (7-D) —
   there is only the one Panda robot.
3. **Controller / "algorithm"** (stages 4 & 6): the **TQC** policy itself, or 1 of 4
   **distilled** models (LR / SVM / RF / XGBoost). Training is always TQC+HER; the
   multi-algorithm choice is at evaluation time.
