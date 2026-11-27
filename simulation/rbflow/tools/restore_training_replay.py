"""Restore an explicitly hash-bound TRAIN archive manifest; never scan holdouts."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from toydrive.transitions import restore_training_manifest
from toydrive.storage import save_npz,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--capacity',type=int,default=100000)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    out=Path(args.out).resolve()
    if not out.is_relative_to(ROOT/'runs'):
        raise ValueError('Restored outputs must stay under ToyDrive/runs')
    replay,receipt=restore_training_manifest(args.manifest,args.capacity)
    out.mkdir(parents=True,exist_ok=False)
    save_npz(out/'replay.npz',**replay);write_json(out/'receipt.json',receipt)
    print(receipt['summary'])


if __name__=='__main__':main()
