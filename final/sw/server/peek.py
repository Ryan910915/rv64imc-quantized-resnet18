# Show how far run_full.sh has got, including lines still held in the simulators' output buffers.
# Read-only: it never pauses or changes the simulations.   Usage: python peek.py
import os, re
PAT = re.compile(br'OP (\d+)_(\w+) outputs=\d+ wrong=(\d+) macs=\d+ cycles=(\d+) instret=')
found = 0
for pid in sorted(p for p in os.listdir('/proc') if p.isdigit()):
    try:
        args = open('/proc/%s/cmdline' % pid, 'rb').read().split(b'\0')
        if os.stat('/proc/' + pid).st_uid != os.getuid(): continue
        name = [a[6:].decode() for a in args if a.startswith(b'+TEST=full')]
        if not name or not args[0].endswith(b'simv'): continue
        cwd = os.readlink('/proc/%s/cwd' % pid)
    except (IOError, OSError): continue
    found += 1; ops = {}; sizes = []; scanned = 0; err = None
    def scan(data):
        for m in PAT.finditer(data): ops[int(m.group(1))] = (m.group(2).decode(), int(m.group(3)), int(m.group(4)))
    for f in ('run.log', 'stdout.log'):
        p = os.path.join(cwd, f)
        if os.path.exists(p):
            d = open(p, 'rb').read(); sizes.append('%s %d bytes' % (f, len(d))); scan(d)
    try:
        mem = open('/proc/%s/mem' % pid, 'rb', 0)
        for line in open('/proc/%s/maps' % pid):
            f = line.split(); lo, hi = [int(x, 16) for x in f[0].split('-')]
            if not f[1].startswith('rw'): continue
            pos = lo; tail = b''
            while pos < hi:
                try:
                    mem.seek(pos); d = mem.read(min(1 << 22, hi - pos))
                except (IOError, OSError, OverflowError): break
                if not d: break
                scan(tail + d); tail = d[-400:]; pos += len(d); scanned += len(d)
    except (IOError, OSError) as e: err = e
    print('%s: %d/37 operators done   (%s; searched %d MB)' % (name[0], len(ops), ', '.join(sizes), scanned >> 20))
    if err: print('   cannot look inside the simulator: %s' % err)
    if ops:
        k = max(ops); print('   last: operator %d, %s' % (k, ops[k][0]))
        print('   cycles so far: %d   wrong outputs so far: %d' % (sum(v[2] for v in ops.values()), sum(v[1] for v in ops.values())))
if not found: print('no full-model simulation is running')
