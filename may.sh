python3 -c "
import os, platform, subprocess

print('=== SYSTEM / CPU / MEM ===')
print('Platform:', platform.platform())
print('CPU cores:', os.cpu_count())
if os.path.exists('/proc/cpuinfo'):
    models = sorted({line.split(':', 1)[1].strip() for line in open('/proc/cpuinfo') if 'model name' in line})
    print('CPU model:', ', '.join(models))
if os.path.exists('/proc/meminfo'):
    mem = {k.strip(':'): v.strip() for k, v in (l.split(None, 1) for l in open('/proc/meminfo') if ':' in l)}
    print('MemTotal:', mem.get('MemTotal'), '| MemAvailable:', mem.get('MemAvailable'))

print('\n=== KEY PACKAGES ===')
for pkg in ['numpy', 'scipy', 'pandas', 'matplotlib', 'clarabel', 'cvxpy', 'pot', 'torch']:
    try:
        m = __import__(pkg)
        print(f'{pkg}: {getattr(m, \"__version__\", \"installed\")}')
    except ImportError:
        print(f'{pkg}: NOT installed')
"