# Snake Game AI — Deep Q-Learning (PyTorch)

An autonomous Snake game agent trained using **Deep Q-Learning (Reinforcement Learning)** in Python. The agent learns to navigate the grid, avoid collisions with walls and its own body, and maximize its score over time, while live training metrics are plotted in real time.

## Project Structure

```text
snalegameAI/
├── agent.py       # Reinforcement learning agent, state extraction, epsilon-greedy policy, and training loop
├── game.py        # Pygame Snake environment (SnakeGameAI), collision logic, and reward system
├── model.py       # PyTorch neural network (Linear_QNet) and Bellman Q-Learning trainer (QTrainer)
├── helper.py      # Live Matplotlib visualization of game scores and mean scores
├── arial.ttf      # TrueType font file used by Pygame to render the in-game score
└── .venv/         # Local Python virtual environment
````
## How It Works

1. **State Representation (11 Boolean Features):**
   The agent observes its immediate environment via an 11-element binary state vector:
   * Danger straight ahead, to the right, or to the left (`3` values)
   * Current moving direction: left, right, up, or down (`4` values)
   * Food location relative to the snake's head: left, right, up, or down (`4` values)

2. **Neural Network Architecture (`Linear_QNet`):**
   * **Input Layer:** 11 neurons (state vector)
   * **Hidden Layer:** 256 neurons with ReLU activation
   * **Output Layer:** 3 neurons representing the Q-values for `[straight, right turn, left turn]`

3. **Training & Memory:**
   * **Exploration vs. Exploitation:** Uses an $\epsilon$-greedy strategy ($\epsilon = 80 - \text{games}$) that shifts from random exploration in early games to model-driven decisions as training progresses.
   * **Experience Replay:** Stores up to `100,000` transitions in a `deque` buffer, training on single steps (`train_short_memory`) during gameplay and replaying batches of `1,000` past experiences (`train_long_memory`) after each game over.
   * **Model Saving:** Automatically saves the neural network weights (`model/model.pth`) whenever a new high score is achieved.

## Prerequisites & Setup

1. **Navigate to the project directory:**
   ```bash
   cd D:\snalegameAI
   ```

2. **Activate the virtual environment (Windows PowerShell):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If you do not have a virtual environment yet, create one with `python -m venv .venv` before activating.)*

3. **Install required dependencies:**
   ```bash
   pip install torch pygame numpy matplotlib
   ```

## Usage

Run the training script from inside the project directory so Pygame can locate `arial.ttf`:

```bash
python agent.py
```

### What to Expect
* **Pygame Window:** Opens the Snake game board where the agent plays automatically.
* **Terminal Output:** Displays the game number, current score, and all-time record after each round (`Game <n> Score <s> Record: <r>`).
* **Live Training Graph:** A Matplotlib window updates after every completed game, plotting individual game scores (blue) alongside the cumulative mean score (orange).
* **Stopping Training:** Close the Pygame window or press `Ctrl + C` in the terminal to stop the loop.
