from pathlib import Path
import os

ROOT = Path(os.environ.get('PCD_ROOT', Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get('PCD_DATA', ROOT / 'dataset'))
OUT = ROOT / 'outputs'
CACHE = OUT / 'cache'
WEIGHTS = ROOT / 'weights'
VIEWS = ('Endzone', 'Sideline')
N_PLAYERS = 22
RADIUS = 10
SEED = 2026

def folders():
    for p in (OUT, CACHE, WEIGHTS): p.mkdir(parents=True, exist_ok=True)
