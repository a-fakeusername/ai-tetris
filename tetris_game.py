import json
import random
from pathlib import Path
from dataclasses import dataclass, asdict
import sys
import os
from dotenv import load_dotenv

import gymnasium as gym
import numpy as np

load_dotenv()
MODEL_TYPE = os.environ.get("MODEL")

# --- Game Constants ---
BOARD_WIDTH = 10
BOARD_HEIGHT = 20
EMPTY_CELL = 0
# Score multiplier per line cleared at once
LINE_SCORES = {1: 40, 2: 100, 3: 300, 4: 1200}
POSSIBLE_ACTIONS = ['move_left', 'move_right', 'move_down', 'hard_drop', 'rotate', 'rotate_reverse', 'rotate_180', 'no_op']
PIECE_ORDER = ['I', 'O', 'T', 'S', 'Z', 'J', 'L']
ROTATIONS = ['no_op', 'rotate', 'rotate_180', 'rotate_reverse']
PIECE_INDEXES = {piece: i for i, piece in enumerate(PIECE_ORDER)}

# RL and legacy training bonuses, independent of teacher scores and game points.
LINE_REWARDS = np.array([0., 1., 2.2, 3.5, 5])


# Yiyuan Lee's genetic algorithm weights, evaluated on post-clear boards.
# https://codemyroad.wordpress.com/2013/04/14/tetris-ai-the-near-perfect-player/
@dataclass(frozen=True)
class HeuristicWeights:
    lines: float = .760666
    height: float = -.510066
    holes: float = -.356630
    bumpiness: float = -.184483

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding='utf-8'))['weights']
        if set(values) != set(asdict(cls())) or not all(
                type(v) in (int, float) and np.isfinite(v) for v in values.values()):
            raise ValueError('Expected four finite heuristic weights')
        return cls(**values)


_weights_path = os.getenv('TETRIS_HEURISTIC_WEIGHTS')
TEACHER_WEIGHTS = HeuristicWeights.load(_weights_path) if _weights_path else HeuristicWeights()


def heuristic_score(heights, filled, cleared, weights=TEACHER_WEIGHTS):
    """Score the final board and all lines cleared along a search branch."""
    height = heights.sum(axis=-1)
    holes = height - filled
    bumpiness = np.abs(np.diff(heights, axis=-1)).sum(axis=-1)
    # Keep a floating score even for integer coefficients (invalid moves use -inf).
    return (float(weights.lines) * cleared + weights.height * height
            + weights.holes * holes + weights.bumpiness * bumpiness)


# One RL decision places a piece, so survival cannot be farmed by waiting.
RL_SURVIVAL_REWARD = 1.0
RL_SHAPING_LIMIT = 0.5
RL_TOP_OUT_PENALTY = 100.0

HIGH_COL_THRESHOLD = .4 # Height threshold for high columns
LOOK_AHEAD = 0 # How many pieces to look ahead for heuristics

SCORE_HISTORY = []
REWARD_HISTORY = []


@dataclass(frozen=True)
class EnvConfig:
    """Serialized with each model so resumed runs keep their reward settings."""
    observation: str = 'board'
    actions: str = 'placement'
    reward: str = 'heuristic'
    preview: bool = False
    gamma: float = .995
    max_steps: int = 0
    numeric_board: bool = False

    def __post_init__(self):
        for name, choices in [('observation', ('board', 'features')),
                              ('actions', ('placement', 'primitive')),
                              ('reward', ('heuristic', 'survival', 'lines', 'potential'))]:
            if getattr(self, name) not in choices:
                raise ValueError(f'{name} must be one of {choices}')
        if not 0 < self.gamma <= 1 or self.max_steps < 0:
            raise ValueError('Require 0 < gamma <= 1 and max_steps >= 0')

    def to_dict(self):
        return asdict(self)

# --- Tetromino Shapes ---
# Define shapes as matrices (0 = empty, 1 = block)
# Rotations are defined clockwise
TETROMINOES = {
    'I': {
        'shape': [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
        'color': '#00FFFF' # Cyan
    },
    'O': {
        'shape': [[1, 1], [1, 1]],
        'color': '#FFFF00' # Yellow
    },
    'T': {
        'shape': [[0, 1, 0], [1, 1, 1], [0, 0, 0]],
        'color': '#800080' # Purple
    },
    'S': {
        'shape': [[0, 1, 1], [1, 1, 0], [0, 0, 0]],
        'color': '#008000' # Green
    },
    'Z': {
        'shape': [[1, 1, 0], [0, 1, 1], [0, 0, 0]],
        'color': '#FF0000' # Red
    },
    'J': {
        'shape': [[1, 0, 0], [1, 1, 1], [0, 0, 0]],
        'color': '#0000FF' # Blue
    },
    'L': {
        'shape': [[0, 0, 1], [1, 1, 1], [0, 0, 0]],
        'color': '#FFA500' # Orange
    }
}

# Add rotated versions to each tetromino definition for easier lookup
def get_rotations(shape):
    """Generates all 4 rotations for a given shape matrix."""
    rotations = [shape]
    
    current_shape = shape
    for _ in range(3):
        rows, cols = len(current_shape), len(current_shape[0])
        new_shape = [[0] * rows for _ in range(cols)]
        for r in range(rows):
            for c in range(cols):
                new_shape[c][rows - 1 - r] = current_shape[r][c]
        if new_shape not in rotations: # For O piece duplicates only
            rotations.append(new_shape)
        current_shape = new_shape
    return rotations

for key in TETROMINOES:
    if ('rotations' not in TETROMINOES[key]):
        TETROMINOES[key]['rotations'] = get_rotations(TETROMINOES[key]['shape'])
    # Set initial shape to the first rotation
    TETROMINOES[key]['shape'] = TETROMINOES[key]['rotations'][0]
    TETROMINOES[key]['cells'] = [
        tuple((r, c) for r, row in enumerate(shape) for c, cell in enumerate(row) if cell)
        for shape in TETROMINOES[key]['rotations']
    ]

# --- Helper Functions ---
def create_empty_board():
    """Creates a new empty game board."""
    # Use numpy array for board; dtype=object to allow storing color strings
    return np.full((BOARD_HEIGHT, BOARD_WIDTH), EMPTY_CELL, dtype=object)

def generate_7bag():
    """Generates a random sequence of tetrominoes in a 7-bag format."""
    pieces = list(TETROMINOES.keys())
    random.shuffle(pieces)
    return pieces

def get_piece_info(piece_type: str):
    piece_data = TETROMINOES[piece_type]
    return {
        'type': piece_type,
        'rotations': piece_data['rotations'],
        'rotation_index': 0,
        'shape': piece_data['rotations'][0], # Current shape based on rotation
        'color': piece_data['color'],
        'x': BOARD_WIDTH // 2 - len(piece_data['rotations'][0][0]) // 2, # Start roughly centered
        'y':0 # Start at the top
    }

def create_new_piece(game):
    """Creates the next piece and sets its starting position."""
    # if (game.piece_queue.empty()):
        # Generate a new 7-bag if the queue is empty
        # new_pieces = generate_7bag()
        # for piece in new_pieces:
        #     game.piece_queue.put(piece)
    # piece_type = game.piece_queue.get()

    if game.config.preview:
        piece_type = game.next_piece
        game.next_piece = game.rng.choice(PIECE_ORDER)
    else:
        piece_type = game.rng.choice(PIECE_ORDER) # Independent uniform pieces
    return get_piece_info(piece_type)

def is_valid_position(board, piece, offset_x=0, offset_y=0, rotation_offset=0):
    """Checks if a piece's potential position/rotation is valid."""
    new_x = piece['x'] + offset_x
    new_y = piece['y'] + offset_y
    new_rotation_index = (piece['rotation_index'] + rotation_offset) % len(piece['rotations'])
    for r, c in TETROMINOES[piece['type']]['cells'][new_rotation_index]:
        board_y = new_y + r
        board_x = new_x + c
        if not (0 <= board_x < BOARD_WIDTH and 0 <= board_y < BOARD_HEIGHT):
            return False
        if board[board_y, board_x] != EMPTY_CELL:
            return False
    return True

def freeze_piece(board, piece):
    """Locks the current piece onto the board."""
    shape = piece['shape']
    color_value = piece['color'] if board.dtype == object else PIECE_INDEXES[piece['type']] + 1
    for r, row in enumerate(shape):
        for c, cell in enumerate(row):
            if cell:
                board_y = piece['y'] + r
                board_x = piece['x'] + c
                # Prevent writing outside bounds (safety check)
                if 0 <= board_y < BOARD_HEIGHT and 0 <= board_x < BOARD_WIDTH:
                    board[board_y, board_x] = color_value # Use color or index
    return board

def clear_lines(board):
    """Checks for completed lines, clears them, and returns the number cleared."""
    # Rows that are not completely filled (i.e., have at least one EMPTY_CELL)
    mask = np.any(board == EMPTY_CELL, axis=1)
    lines_cleared = BOARD_HEIGHT - int(np.count_nonzero(mask))

    if lines_cleared > 0:
        empty_rows = np.zeros((lines_cleared, BOARD_WIDTH), dtype=board.dtype)
        new_board = np.vstack([empty_rows, board[mask]])
    else:
        new_board = board

    return new_board, lines_cleared

def calculate_speed(level):
    """Calculates game speed based on score. Returns delay in seconds."""
    # Example: Speed increases every 10 lines points, minimum delay 0.1s
    delay = max(0.1, 0.8 - level * 0.05)
    return delay

def count_holes(board):
    """Counts the number of holes in the board."""
    occupied = board != EMPTY_CELL
    return int(column_heights(board, occupied).sum() - np.count_nonzero(occupied))


def column_heights(board, occupied=None):
    """Compute the ten column heights with one board scan."""
    if occupied is None:
        occupied = board != EMPTY_CELL
    return np.where(occupied.any(axis=0), BOARD_HEIGHT - occupied.argmax(axis=0), 0)

def count_hole_score(board):
    """Calculates a score based on the number of holes."""
    score = 0
    for c in range(BOARD_WIDTH):
        col = board[:, c]
        depth = 0
        for cell in col:
            if cell == EMPTY_CELL:
                score += depth
            if cell != EMPTY_CELL or depth > 0:
                depth += 1
    return score / BOARD_HEIGHT

def calc_max_height(board):
    """Calculates the maximum height of the columns in the board."""
    return int(column_heights(board).max())

def count_high_columns(board):
    """Counts the number of high columns in the board."""
    high_columns = 0
    for c in range(BOARD_WIDTH):
        col = board[:, c]
        nz = np.where(col != EMPTY_CELL)[0]
        height = BOARD_HEIGHT - nz[0] if nz.size > 0 else 0
        if height > HIGH_COL_THRESHOLD * BOARD_HEIGHT:
            high_columns += 1
    return high_columns

def count_high_column_score(board):
    """Calculates a score based on the height of high columns."""
    score = 0
    for c in range(BOARD_WIDTH):
        col = board[:, c]
        nz = np.where(col != EMPTY_CELL)[0]
        height = BOARD_HEIGHT - nz[0] if nz.size > 0 else 0
        if height > HIGH_COL_THRESHOLD * BOARD_HEIGHT:
            score += (height - (HIGH_COL_THRESHOLD * BOARD_HEIGHT)) / (BOARD_HEIGHT - (HIGH_COL_THRESHOLD * BOARD_HEIGHT))
    return score

def count_uneven_height(board):
    """Calculates the uneven height score based on column heights."""
    return int(np.abs(np.diff(column_heights(board))).sum())

class TetrisGame(gym.Env):
    def __init__(self, sid=0, seed=None, weights=None, model_type=None, record_history=True, config=None):
        super().__init__()
        self.sid = sid
        self.mode = 'player'
        self.weights = list(weights) if weights is not None else None
        self.config = config if isinstance(config, EnvConfig) else EnvConfig(**(config or {}))
        self.model_type = MODEL_TYPE if model_type is None else model_type
        self.record_history = record_history
        self.rng = random.Random(seed)
        self.num_games = 0
        self.reset()
        if self.model_type == 'RL':
            # Occupancy retains cavities hidden by heights; all inputs are [0, 1].
            self.observation_space = gym.spaces.Box(
                low=0, high=1, shape=((200 if self.config.observation == 'board' else 0)
                                     + 27 + 7 * self.config.preview
                                     + 6 * (self.config.actions == 'primitive'),),
                dtype=np.float32)
            # Joint distribution can learn rotation-dependent column preferences.
            # action = rotation * BOARD_WIDTH + leftmost occupied column.
            self.action_space = gym.spaces.Discrete(40 if self.config.actions == 'placement' else 8)

    def _get_obs(self, heights=None):
        """Returns the current observation of the game."""
        if self.model_type == 'RL':
            occupied = self.board != EMPTY_CELL
            if heights is None:
                heights = column_heights(self.board, occupied)
            holes = heights - occupied.sum(axis=0)
            piece = np.zeros(7, dtype=np.float32)
            if self.current_piece:
                piece[PIECE_INDEXES[self.current_piece['type']]] = 1
            parts = [occupied.ravel()] if self.config.observation == 'board' else []
            parts.extend((heights / BOARD_HEIGHT, holes / BOARD_HEIGHT))
            if self.config.preview:
                preview = np.zeros(7, dtype=np.float32)
                preview[PIECE_INDEXES[self.next_piece]] = 1
                parts.append(preview)
            if self.config.actions == 'primitive':
                pose = np.zeros(6, dtype=np.float32)
                if self.current_piece:
                    pose[:2] = [(self.current_piece['x'] + 4) / 14, self.current_piece['y'] / 20]
                    pose[2 + self.current_piece['rotation_index']] = 1
                parts.append(pose)
            # Keep current piece last for the rotation-exploration policy.
            parts.append(piece)
            return np.concatenate(parts).astype(np.float32)
        # Convert board and piece to binary representation
        piece = PIECE_INDEXES[self.current_piece['type']] if self.current_piece else len(PIECE_ORDER) # piece is len(PIECE_ORDER) if doesn't exist
        obs = np.empty(BOARD_WIDTH + 1, dtype=np.int32)
        obs[:BOARD_WIDTH] = column_heights(self.board) if heights is None else heights
        obs[-1] = piece
        return obs
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        if seed is not None:
            self.rng.seed(seed)
        """Resets the game state."""
        self.board = (np.zeros((20, 10), dtype=np.uint8) if self.config.numeric_board
                      else create_empty_board())
        self.elapsed_steps = 0
        self.truncated = False
        self.score = 0
        self.total_reward = 0
        self.prev_board_reward = 0
        self.is_game_over = False
        self.game_active = True # Flag to stop the loop
        self.fall_delay = calculate_speed(0)
        self.lines_cleared = 0
        self.pieces = 0
        # self.piece_queue = Queue()
        self.next_piece = self.rng.choice(PIECE_ORDER) if self.config.preview else None
        self.current_piece = create_new_piece(self)

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def get_state(self):
        """Returns the current game state dictionary."""
        return {
            "board": self.board,
            # Send only necessary info about the current piece
            "current_piece": {
                "shape": self.current_piece['shape'],
                "x": self.current_piece['x'],
                "y": self.current_piece['y'],
                "color": self.current_piece['color']
            } if self.current_piece else None,
            "score": self.score,
            "lines_cleared": self.lines_cleared,
            "pieces": self.pieces,
            "total_reward": self.total_reward,
            "next_piece": self.next_piece,
            "is_game_over": self.is_game_over or self.truncated,
            "board_width": BOARD_WIDTH,
            "board_height": BOARD_HEIGHT
            # Optional: Add next_piece preview
        }

    def _get_info(self):
        """Returns additional game info."""
        return {
            'score': self.score,
            'lines_cleared': self.lines_cleared,
            'pieces': self.pieces
        }

    def move(self, dx, dy):
        """Attempts to move the current piece."""
        if self.current_piece and is_valid_position(self.board, self.current_piece, offset_x=dx, offset_y=dy):
            self.current_piece['x'] += dx
            self.current_piece['y'] += dy
            return True
        return False

    def rotate(self, amt = 1):
        """Attempts to rotate the current piece."""
        if self.current_piece and is_valid_position(self.board, self.current_piece, rotation_offset=amt):
            self.current_piece['rotation_index'] = (self.current_piece['rotation_index'] + amt) % len(self.current_piece['rotations'])
            self.current_piece['shape'] = self.current_piece['rotations'][self.current_piece['rotation_index']]
            return True, False
        return False

    def game_step(self):
        """Advances the game by one tick."""
        if self.is_game_over or not self.current_piece:
            return False, False # Game already ended or no piece

        # Try moving down
        if self.move(0, 1):
            return True, False # Piece moved down successfully
        else:
            # Piece couldn't move down, freeze it
            self.board = freeze_piece(self.board, self.current_piece)

            self.pieces += 1 # Increment piece count

            # Clear completed lines
            self.board, lines_cleared = clear_lines(self.board)
            if lines_cleared > 0:
                self.score += LINE_SCORES.get(lines_cleared, 0) * (self.lines_cleared // 10 + 1) # Add level bonus
                self.fall_delay = calculate_speed(self.lines_cleared // 10) # Update speed
                self.lines_cleared += lines_cleared # Track total lines cleared

            # Spawn a new piece
            self.current_piece = create_new_piece(self)

            # Check for game over (new piece overlaps immediately)
            if not is_valid_position(self.board, self.current_piece):
                self.is_game_over = True
                self.game_active = False # Stop the loop
                self.current_piece = None # No more falling piece
                self.num_games += 1
                # print(f"Game Over for SID: {self.sid}. Final Score: {self.score}")
                return False, True
            return True, True

    # Board heuristics can be added here
    def get_board_reward(self):
        reward = 0

        if self.model_type == 'HEURISTIC':
            if self.weights is None:
                return float(heuristic_score(column_heights(self.board), np.count_nonzero(self.board), 0))
            # Negative reward for holes
            reward += -count_hole_score(self.board) * self.weights[0] - count_holes(self.board) * self.weights[1]
            # Negative reward for high columns
            reward += -count_high_column_score(self.board) * self.weights[2]
            # Negative reward for uneven heights
            reward += -max(count_uneven_height(self.board) - self.weights[3], 0) * self.weights[4]
        else:
            # Negative reward for holes
            reward += -count_holes(self.board) / 4
            # Negative reward for high columns
            reward += -count_high_column_score(self.board) / 2
            # Negative reward for uneven heights
            reward += -max(count_uneven_height(self.board) - 10, 0) / 10
        
        # reward = 0
        # reward = hole_reward

        # print(f"Board Reward: {reward:.2f} (hole: {hole_reward:.2f}, density: {density_reward:.2f}, high_col: {high_col_reward:.2f}, uneven_height: {uneven_height_reward:.2f})") # Debugging

        return reward

    def _rl_board_cost(self, board, heights):
        holes = int(heights.sum() - np.count_nonzero(board))
        bumpiness = float(np.abs(np.diff(heights)).sum())
        if self.config.reward == 'heuristic':
            # Rounded board penalties derived from the original linear heuristic.
            # return .15 * holes + .03 * bumpiness
            return 0
        return .05 * float(heights.sum()) + .5 * holes + .05 * bumpiness

    def _step_rl(self, action, callback=None):
        """One placement per decision; no gravity ticks or horizontal move loops.

        Rotations are positioned above the selected column and dropped vertically.
        This placement abstraction excludes slides/tucks. Columns beyond the right
        edge clamp to the last fitting column; symmetric rotations may alias.
        Old MultiDiscrete checkpoints are intentionally incompatible.
        """
        if self.is_game_over or self.truncated:
            raise RuntimeError('Call reset() before stepping a terminal environment')
        if not self.action_space.contains(action):
            raise ValueError('RL action must be an integer in [0, 39]')
        rotation, column = divmod(int(action), BOARD_WIDTH)
        piece = self.current_piece
        rotation %= len(piece['rotations'])
        cells = TETROMINOES[piece['type']]['cells'][rotation]
        min_col = min(c for r, c in cells)
        max_col = max(c for r, c in cells)
        min_row = min(r for r, c in cells)
        x = min(column, BOARD_WIDTH - (max_col - min_col + 1)) - min_col
        heights = column_heights(self.board)
        old_cost = self._rl_board_cost(self.board, heights)
        y = min(BOARD_HEIGHT - int(heights[x + c]) - 1 - r for r, c in cells)
        cleared = 0
        if y + min_row < 0:
            self.is_game_over = True
        else:
            piece.update(rotation_index=rotation, shape=piece['rotations'][rotation], x=x, y=y)
            freeze_piece(self.board, piece)
            self.pieces += 1
            self.board, cleared = clear_lines(self.board)
            self.score += LINE_SCORES.get(cleared, 0) * (self.lines_cleared // 10 + 1)
            self.lines_cleared += cleared
            self.current_piece = create_new_piece(self)
            if not is_valid_position(self.board, self.current_piece):
                self.is_game_over = True
        heights = column_heights(self.board)
        return self._finish_rl(old_cost, cleared, heights, True, callback)

    def _finish_rl(self, old_cost, cleared, heights, locked, callback):
        """Survival/line bonuses require locks; potential shaping uses every transition."""
        # Unbounded damage costs made dying cheaper than continuing to play.
        # Every nonterminal placement now earns >= 0.5 before line bonuses.
        # Do not give survival/shaping bonuses for a fatal or rejected placement.
        if self.is_game_over:
            placement_reward = -RL_TOP_OUT_PENALTY
        elif locked:
            improvement = old_cost - self._rl_board_cost(self.board, heights)
            placement_reward = RL_SURVIVAL_REWARD + float(np.clip(
                improvement, -RL_SHAPING_LIMIT, RL_SHAPING_LIMIT))
        else:
            placement_reward = 0.0
        line_reward = float(LINE_REWARDS[cleared])
        reward = line_reward + placement_reward
        if self.config.reward == 'lines':
            reward = line_reward
        elif self.config.reward == 'potential':
            # Phi = -cost. Terminal potential is zero; truncations bootstrap.
            new_cost = 0 if self.is_game_over else self._rl_board_cost(self.board, heights)
            reward = float(line_reward + old_cost - self.config.gamma * new_cost)
        self.total_reward += reward
        self.elapsed_steps += 1
        self.truncated = bool(self.config.max_steps and self.elapsed_steps >= self.config.max_steps
                              and not self.is_game_over)
        if self.truncated:
            self.game_active = False
        if self.is_game_over:
            self.current_piece = None
            self.game_active = False
            if self.config.actions == 'placement':
                self.num_games += 1
            if self.record_history:
                SCORE_HISTORY.append(self.score)
                REWARD_HISTORY.append(self.total_reward)
        if callback:
            callback(self)
        return self._get_obs(heights), reward, self.is_game_over, self.truncated, self._get_info()

    def _step_primitive(self, action, callback=None):
        if self.is_game_over or self.truncated:
            raise RuntimeError('Call reset() before stepping a terminal environment')
        if not self.action_space.contains(action):
            raise ValueError('Primitive action must be an integer in [0, 7]')
        old_cost = self._rl_board_cost(self.board, column_heights(self.board))
        before_pieces, before_lines = self.pieces, self.lines_cleared
        self.do_action(POSSIBLE_ACTIONS[int(action)])
        # Exactly one gravity tick unless the action already locked a piece.
        if self.pieces == before_pieces and not self.is_game_over:
            self.game_step()
        return self._finish_rl(old_cost, self.lines_cleared - before_lines,
                               column_heights(self.board), self.pieces > before_pieces, callback)

    # Function that the model calls to train
    def step(self, action, callback=None):
        if self.model_type == 'RL':
            return (self._step_rl(action, callback) if self.config.actions == 'placement'
                    else self._step_primitive(action, callback))
        reward = 0

        old_score = self.score
        old_lines = self.lines_cleared

        rot = action[0]
        x_pos = action[1] - 5
        # slide_x = action[2] - 2
        # slide_rot = action[3]

        if self.do_action('move_down'):
            # Initial rotation and moving
            self.do_action(ROTATIONS[rot])
            for i in range(x_pos):
                self.do_action('move_right')
            for i in range(-x_pos):
                self.do_action('move_left')
            
            # Hard drop if no extra
            # if slide_x == 0 and slide_rot == 0:
            self.do_action('hard_drop')

                # while self.current_piece and is_valid_position(self.board, self.current_piece, offset_y=1):
                #     self.do_action('move_down')
                #     drop_count += 1

                # for i in range(slide_x):
                #     self.do_action('move_right')
                # for i in range(-slide_x):
                #     self.do_action('move_left')
                
                # self.do_action(ROTATIONS[slide_rot])
                # self.game_step()
                
                # for i in range(STEP_MOVES):
                #     old_piece_count = self.pieces
                #     self.do_action(POSSIBLE_ACTIONS[action[i]]) # Perform the action
                #     if self.pieces > old_piece_count:
                #         break
                #     success, frozen = self.game_step()

                #     if callback:
                #         # Call the callback function with the current state
                #         callback(self)

                #     if not success or frozen:
                #         break
        else:
            assert(False), "Failed to move down at start of step!"
        
        # if MODEL_TYPE == 'RL':
        #     if self.is_game_over:
        #         reward = -10000
        #     elif self.pieces >= 1000:
        #         reward = 0
        #     else:
        #         return self._get_obs(), 0, False, False, self._get_info()
        #     reward += self.lines_cleared * 100
        #     return self._get_obs(), reward, self.is_game_over, False, self._get_info()
            

        if self.is_game_over:
            if self.model_type == 'RL':
                reward = -1000
            else:
                reward = -10 * self.weights[5] if self.weights is not None else -10
        
        heights = None
        cleared = self.lines_cleared - old_lines
        if self.model_type == 'HEURISTIC' and self.weights is None:
            reward = -1000.0 if self.is_game_over else self.get_board_reward() + TEACHER_WEIGHTS.lines * cleared
        elif self.model_type == 'HEURISTIC':
            reward += min((self.score - old_score) * self.weights[6] / 100, self.weights[7] * 10)  # Reward for score increase
            reward += float(LINE_REWARDS[cleared]) * self.weights[8]
            reward += 1 # Small reward for each tick survived
            reward += self.get_board_reward() * self.weights[9] # Add board heuristics
        else:
            # reward += max(self.score - max(300, old_score), 0) / 1000  # Reward for score increase
            # reward += (self.lines_cleared - old_lines) * 50 # Reward for lines cleared

            reward += float(LINE_REWARDS[cleared])

            # reward += 1 # Small reward for each tick survived
            occupied = self.board != EMPTY_CELL
            heights = column_heights(self.board, occupied)
            reward -= int(heights.sum() - np.count_nonzero(occupied)) * 2
            reward += 5 - int(heights.max())
            # reward += self.get_board_reward() # Add board heuristics
            # if (self.pieces * 4 >= BOARD_HEIGHT * BOARD_WIDTH / 2):
            #     reward += 1
            # if (self.pieces * 4 >= BOARD_HEIGHT * BOARD_WIDTH):
            #     reward += 2 # Extra reward for placing pieces after filling board
        self.total_reward += reward

        if callback:
            # Call the callback function with the current state
            callback(self)

        observation = None
        if self.model_type == 'RL':
            observation = self._get_obs(heights)
        terminated = self.is_game_over
        truncated = False # Not used in this game
        info = self._get_info()
        return observation, reward, terminated, truncated, info

    def do_action(self, action: str, callback=None) -> bool:
        if action == 'restart':
            # Restart the game
            self.reset()
            return True

        updated = False

        if not self.is_game_over and self.current_piece:
            # print(f"Received action '{action}' from SID: {sid}") # Debug
            if action == 'move_left':
                updated = self.move(-1, 0)
            elif action == 'move_right':
                updated = self.move(1, 0)
            elif action == 'move_down':
                # Move down attempts to step, potentially freezing piece
                updated = self.game_step() # Use step logic for consistency
                self.score += 1
            elif action == 'rotate':
                updated = self.rotate()
            elif action == 'hard_drop':
                amt = 0
                while self.move(0, 1):
                    amt += 1
                updated = self.game_step() # Final step to freeze and check lines/game over
                self.score += amt * 2
            elif action == 'rotate_reverse':
                updated = self.rotate(3)
            elif action == 'rotate_180':
                updated = self.rotate(2)
            updated = updated or self.is_game_over
        if updated and callback:
            callback(self)
        return updated

    def heuristic_move(self, depth = 0):
        piece_type = self.current_piece['type']
        rewards = [-1e9] * 40
        for rot in range(4):
            if piece_type == 'O' and rot > 0:
                continue
            if piece_type in ['I', 'S', 'Z'] and rot >= 2:
                continue
            for pos in range(10):
                other_game = self.clone()
                observation, reward, terminated, truncated, info = other_game.step([rot, pos])
                if terminated or depth == LOOK_AHEAD:
                    rewards[rot * 10 + pos] = reward
                    continue
                
                piece_rewards = []
                for piece in PIECE_ORDER:
                    other_game.current_piece = get_piece_info(piece)
                    piece_rewards.append(other_game.heuristic_move(depth + 1))
                rewards[rot * 10 + pos] = (np.median(piece_rewards) + min(piece_rewards)) / 2 + reward
                    
        if depth > 0:
            return max(rewards)
        index = np.argmax(rewards)
        return [index // 10, index % 10]

    def clone(self):
        other = TetrisGame(weights=self.weights, model_type=self.model_type,
                           record_history=False, config=self.config)
        other.current_piece = self.current_piece.copy() if self.current_piece else None
        other.rng.setstate(self.rng.getstate())
        other.next_piece = self.next_piece
        other.elapsed_steps = self.elapsed_steps
        other.truncated = self.truncated
        other.score = self.score
        other.board = self.board.copy()
        other.lines_cleared = self.lines_cleared
        other.pieces = self.pieces
        other.prev_board_reward = self.prev_board_reward
        other.total_reward = self.total_reward
        other.is_game_over = self.is_game_over
        other.game_active = self.game_active
        return other
                
    def print(self):
        piece = self.current_piece
        print("Board State:")
        for i, row in enumerate(self.board):
            row_str = ""
            for j, cell in enumerate(row):
                if piece['y'] <= i and piece['y'] + len(piece['shape']) > i and piece['x'] <= j and piece['x'] + len(piece['shape'][0]) > j:
                    # Check if the cell is part of the current piece
                    piece_row = i - piece['y']
                    piece_col = j - piece['x']
                    if piece['shape'][piece_row][piece_col] == 1:
                        row_str += "%"
                        continue
                if cell == 0:
                    row_str += "."
                else:
                    row_str += "#"
            print(row_str)

    def close(self):
        """Cleans up the game state."""
        self.game_active = False
        self.is_game_over = True
        self.current_piece = None # No more falling piece
        self.board = None # Clear board reference

def simulate(env: TetrisGame, model_file = None):
    from stable_baselines3 import PPO
    model_file = model_file or "ppo_tetris_custom_net"
    loaded_model = PPO.load(model_file, env=env)
    obs, info = env.reset()
    print("\nInitial Observation:")
    env.print() # Using our basic render

    # Simulate a few steps
    for i in range(50):
        action, _states = loaded_model.predict(obs, deterministic=True)
        # action = env.action_space.sample() # Random action
        print(f"Step {i+1}, Piece: {env.current_piece['type']}\nAction: {action}")
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print("Game Over or Truncated!")
            break
        env.print()
        print(f"Reward: {reward}")
        print(f"Obs: {obs}")
        print(f"Board: {env.prev_board_reward}")

# --- Main Execution ---
if __name__ == '__main__':
    args = sys.argv[1:]

    env = TetrisGame()

    simulate(env, args[1] if len(args) > 1 else None)
    env.close()
