"""Run three repeatable demos without replacing existing outputs."""
from pathlib import Path
from subprocess import run
from datetime import datetime
import sys

def main():
    base=Path(__file__).resolve().parent
    dest=base/'runs'/('demo_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    fixture=base/'fixture'
    def call(*args):
        run([sys.executable,'-X','utf8',*map(str,args)],cwd=base,check=True)
    if not fixture.is_dir(): call('samples.py',fixture)
    opts=['--focal','720','--quick','--features','1200','--overlap','3']
    call('run.py','uav',fixture/'uav',dest/'uav',*opts,'--nearby','6')
    call('run.py','video',fixture/'orbit.avi',dest/'video',*opts,'--fps','3')
    call('run.py','sat',fixture/'pair.json',dest/'sat')
    call('score.py',fixture,dest/'uav',dest/'video',dest/'sat')
    call('stereo.py','--test',dest/'confidence_test.json')
    print('结果保存至',dest)
if __name__=='__main__':main()
