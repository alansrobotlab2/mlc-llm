"""Count lost NVMe completion interrupts on this machine, without root.

The Orin's drive sometimes completes a read whose interrupt never produces a wake-up; the
reader then sleeps until the 30 s NVMe timeout ("nvme0: I/O tag ... timeout, completion
polled" in the kernel log). This reproduces it in under a minute and releases each stall
itself, so it can be used to tell whether a change (boot parameter, firmware) fixed it.

One thread pinned to --cpu (NVMe queue cpu+1). A burst = --burst cold pages of a large file
started together (POSIX_FADV_WILLNEED) and polled with RWF_NOWAIT reads. A burst that makes
no progress for 4 ms is a stall; it is released with one O_DIRECT read from --kick-cpu
(default: the same CPU; another CPU shows whether activity on a different queue helps).

  python3 scripts/nvme_lost_irq_probe.py dist/qwen4-35B-A3B-q4f16_1-dt/ngram_table_0.bin

Measured 2026-12-04 (WD SN850X fw 620361WD, MSI-X, nvme.use_threaded_interrupts=1, L4T R39):
  burst 16: ~2 stalls per 1000 bursts, with or without idle gaps (so not a power state)
  burst 1 and burst 2: 0 stalls in 65k bursts each (it needs several completions together)
  a read on another queue never releases a stall (94 of 94); one on the same queue always does
"""
import argparse, mmap, os, re, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--cpu", type=int, default=5)
ap.add_argument("--burst", type=int, default=16); ap.add_argument("--gap-ms", type=float, default=0)
ap.add_argument("--seconds", type=float, default=45); ap.add_argument("--kick-cpu", type=int, default=None)
ap.add_argument("--label", default="")
ap.add_argument("--no-kick", action="store_true", help="do not release stalls: time how long each one lasts (30 s each on an unprotected system)")
a = ap.parse_args()
STALL = 0.004
tid = os.gettid() if hasattr(os, "gettid") else 0
os.sched_setaffinity(0, {a.cpu})
fd = os.open(a.path, os.O_RDONLY); size = os.fstat(fd).st_size
dfd = os.open(a.path, os.O_RDONLY | os.O_DIRECT)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
pages = size // 4096
rng = np.random.default_rng(int(time.time() * 1000) % 2**32)
irq = None
for line in open("/proc/interrupts"):
    if line.rstrip().endswith(f"nvme0q{a.cpu + 1}"):
        irq = int(line.split(":")[0])
def irq_state():
    for line in open("/proc/interrupts"):
        if line.startswith(f"{irq}:"):
            n = sum(int(x) for x in line.split()[1:13]); break
    un = int(re.search(r"unhandled (\d+)", open(f"/proc/irq/{irq}/spurious").read()).group(1))
    return n, un
dbuf = mmap.mmap(-1, 4096); buf = bytearray(256)
bursts = reads = 0; stalls = []; normal = []; waits = []; t_end = time.time() + a.seconds
while time.time() < t_end:
    offs = [int(p) * 4096 for p in rng.integers(1, pages - 1, a.burst)]
    n0, u0 = irq_state()
    t0 = time.perf_counter()
    for off in offs: os.posix_fadvise(fd, off, 4096, os.POSIX_FADV_WILLNEED)
    pending = offs; last = time.perf_counter(); kicked = None
    while pending:
        nxt = []
        for off in pending:
            try: os.preadv(fd, [buf], off, os.RWF_NOWAIT)
            except BlockingIOError: nxt.append(off)
        now = time.perf_counter()
        if len(nxt) < len(pending):
            if a.no_kick and now - last > STALL: waits.append((now - last) * 1e3)
            last = now
        pending = nxt
        if pending and a.no_kick:
            if now - last > STALL: time.sleep(0.0002)  # a blocked reader sleeps; leave the CPU to whatever might rescue it
            continue
        if pending and kicked is None and now - last > STALL:
            n1, u1 = irq_state()
            kcpu = a.cpu if a.kick_cpu is None else a.kick_cpu
            os.sched_setaffinity(0, {kcpu}); os.preadv(dfd, [dbuf], int(rng.integers(1, pages - 1)) * 4096); os.sched_setaffinity(0, {a.cpu})
            kicked = (len(pending), n1 - n0, u1 - u0, time.perf_counter())
        elif pending and kicked is not None and now - kicked[3] > 0.02 and len(kicked) == 4:
            # the kick did not release it within 20 ms: kick from the home CPU as well
            os.preadv(dfd, [dbuf], int(rng.integers(1, pages - 1)) * 4096); kicked = kicked + ("second",)
    if not kicked:
        n1, u1 = irq_state(); normal.append((n1 - n0, u1 - u0))
    if kicked:
        stalls.append((kicked[0], kicked[1], kicked[2], (time.perf_counter() - kicked[3]) * 1e3, len(kicked) == 5))
    bursts += 1; reads += a.burst
    if a.gap_ms: time.sleep(a.gap_ms / 1e3)
print(f"{a.label or ''} cpu {a.cpu} burst {a.burst} gap {a.gap_ms} ms kick-cpu {a.kick_cpu if a.kick_cpu is not None else 'same'}: "
      f"{bursts} bursts, {reads} reads, {len(stalls)} stalls ({len(stalls) / max(reads, 1) * 1e4:.2f} per 10k reads, {len(stalls) / max(bursts, 1) * 1e3:.2f} per 1k bursts)")
if a.no_kick:
    w = np.array(waits) if waits else np.zeros(1)
    print(f"    not kicked: {len(waits)} stalls ({len(waits) / max(reads, 1) * 1e4:.2f} per 10k reads); each lasted median {np.median(w):.1f} ms, p90 {np.percentile(w, 90):.1f} ms, max {w.max():.1f} ms")
nm = np.array(normal) if normal else np.zeros((1, 2))
print(f"    normal bursts: interrupts per burst mean {nm[:,0].mean():.2f} (min {nm[:,0].min()}, max {nm[:,0].max()})")
if stalls:
    st = np.array([(x[1], x[2]) for x in stalls])
    print(f"    stalled bursts: interrupts before the kick mean {st[:,0].mean():.2f}; kick from --kick-cpu failed to release {sum(x[4] for x in stalls)} of {len(stalls)}")
for s in stalls[:3]:
    print(f"    stuck reads {s[0]}, irqs since burst start {s[1]}, unhandled +{s[2]}, released {s[3]:.2f} ms after kick{' (needed the home-CPU kick)' if s[4] else ''}")
