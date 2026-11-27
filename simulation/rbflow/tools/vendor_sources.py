"""Copy exact upstream source bytes from the authorized user's local Git repo.

No network, no tests, no learning, no old file modifications. The code is already
in the source commit; vendoring makes an editable ToyDrive install self-contained.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from toydrive.sources import SOURCES,PREFIX,blob_id
from toydrive.config import SOURCE_COMMIT


def vendor(repo,destination):
    repo=Path(repo).resolve();destination=Path(destination).resolve()
    blobs={}
    for name,(rel,expected) in SOURCES.items():
        result=subprocess.run(['git','-C',str(repo),'show',SOURCE_COMMIT+':'+PREFIX+rel],check=True,stdout=subprocess.PIPE)
        if blob_id(result.stdout)!=expected: raise ValueError('Pinned source mismatch: '+name)
        target=destination/(name+'.py.txt')
        if target.exists() and target.read_bytes()!=result.stdout: raise FileExistsError('Will not overwrite '+str(target))
        blobs[target]=result.stdout
    destination.mkdir(parents=True,exist_ok=True)
    for target,raw in blobs.items():
        if not target.exists(): target.write_bytes(raw)
    print('VENDORED %d PINNED FILES; NO TESTS OR TRAINING EXECUTED'%len(blobs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--destination',type=Path,default=Path(__file__).resolve().parents[1]/'toydrive/_upstream')
    a=p.parse_args();vendor(a.repo,a.destination)
