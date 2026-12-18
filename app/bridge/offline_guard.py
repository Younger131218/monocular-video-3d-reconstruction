"""Refuse Python socket operations in the portable tools."""
import os
import sys


def block_connections(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.getaddrinfo',
                 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('Offline mode: '+event)


sys.addaudithook(block_connections)
os.environ.update(PYTHONNOUSERSITE='1', PIP_NO_INDEX='1', OMP_NUM_THREADS='4',
                  OPENBLAS_NUM_THREADS='1', OPEN3D_CPU_RENDERING='true')
