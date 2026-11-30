PITCH_X, PITCH_Y = 105.0, 68.0

# A scene is (T, N, 2) positions in metres from the pitch centre, with the agents in fixed slots:
# the ball (slot 0), the home players (1-11) and the away players (12-22).
TEAM_SIZE = 11
N_AGENTS = 1 + 2 * TEAM_SIZE
SEQ_LEN = 40
OBS_LEN = 10  # leading frames that every task observes
POS_SCALE = 52.5  # both axes are divided by this for the models (r_fact of the official loader)

POSS_THRESHOLD = 1.5  # metres between a player and the ball that still count as possession

DATA_DIRS = {"benchmark": "data/benchmark/sportec"}  # {split}.npy scenes of each dataset
FPS = {"benchmark": 6.25}

SAVED_DIR = "saved"
ANIM_DIR = "animations"
