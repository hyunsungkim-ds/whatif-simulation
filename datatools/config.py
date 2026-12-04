PITCH_X, PITCH_Y = 105.0, 68.0

# A scene is (T, N, C) features of the agents in fixed slots: the ball (slot 0), the home players (1-11) and
# the away players (12-22). The first two features are the position in metres from the pitch centre; the
# datasets built by datatools.preprocess carry all of KINEMATICS.
TEAM_SIZE = 11
N_AGENTS = 1 + 2 * TEAM_SIZE
OBS_LEN = 10  # leading frames that every task observes
KINEMATICS = ["x", "y", "vx", "vy", "speed", "accel"]

# Scales of the features for the models: POS_SCALE is the r_fact of the official loader
POS_SCALE = 52.5
MAX_SPEED = 12.0
MAX_ACCEL = 10.0
FEAT_SCALES = [POS_SCALE, POS_SCALE, MAX_SPEED, MAX_SPEED, MAX_SPEED, MAX_ACCEL]
FEAT_CLIP = 3.0  # scaled velocities, speeds and accelerations are clipped here (36 m/s, 30 m/s^2)

POSS_THRESHOLD = 1.5  # metres between a player and the ball that still count as possession

# {split}.npy scenes of each dataset: the public benchmark, and the ones built by datatools.preprocess
DATA_DIRS = {
    "benchmark": "data/benchmark/sportec",
    "custom": "data/custom/sportec",
    "custom_10s": "data/custom_10s/sportec",
}
FPS = {"benchmark": 6.25, "custom": 5.0, "custom_10s": 5.0}
WINDOW_SECONDS = {"custom": 8.0, "custom_10s": 10.0}  # of the datasets built by datatools.preprocess

# Raw Sportec data read by datatools.preprocess and datatools.action_guide
TRACKING_DIR = "data/sportec/tracking_processed"
EVENT_DIR = "data/sportec/event_synced"
META_DIR = "data/sportec/metadata"
RAW_FPS = 25.0
N_TRAIN, N_VALID = 5, 1  # matches in file order; the rest is the test split

# Slots of a team follow the DFL playing positions in this order (ties in the order of the match sheet),
# as inferred from the slots of the public benchmark.
POSITION_ORDER = [
    "TW", "IVL", "IVZ", "IVR", "LV", "RV", "DLM", "DMZ", "DML", "DMR", "DRM", "LM",
    "OLM", "LA", "RM", "HL", "ORM", "HR", "RA", "ZO", "STL", "STR", "STZ",
]  # fmt: skip

SAVED_DIR = "saved"
ANIM_DIR = "animations"
