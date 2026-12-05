"""
MASTER - Distributed Matrix Computation (C = A x B) dengan arsitektur Master-Worker

Mode:
  sequential   : 1 proses, sebagai baseline
  local        : multiprocessing di satu komputer
  distributed  : Master + banyak Worker lewat jaringan (TCP socket)

Contoh:
  python master.py --mode sequential --size 500
  python master.py --mode local --size 500 --procs 4
  python master.py --mode distributed --size 500 --workers 9 --balance dynamic
  python master.py --mode distributed --size 500 --workers 9 --balance static

Catatan: komunikasi memakai pickle, jadi hanya jalankan di jaringan yang dipercaya (LAN kelompok).
"""
import argparse
import csv
import os
import pickle
import queue
import random
import socket
import struct
import threading
import time
from multiprocessing import Pool, Value, cpu_count
from operator import mul

try:
    import psutil
except ImportError:  # psutil opsional (pip install psutil)
    psutil = None


# ====================================================================
# Protokol pesan: [4 byte panjang][data pickle]
# ====================================================================
def send_msg(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise EOFError("koneksi terputus")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    (size,) = struct.unpack("!I", recv_exact(sock, 4))
    return pickle.loads(recv_exact(sock, size))


# ====================================================================
# Komputasi matriks (Python murni supaya beban CPU terasa)
# ====================================================================
def gen_matrix(n, seed):
    rnd = random.Random(seed)
    return [[rnd.randint(0, 9) for _ in range(n)] for _ in range(n)]


def transpose(m):
    return [list(c) for c in zip(*m)]


def mult_rows(rows, bt):
    """Kalikan beberapa baris A dengan B (B dalam bentuk transpose)."""
    return [[sum(map(mul, r, c)) for c in bt] for r in rows]


_BT = None


def _init_pool(bt, counter):
    global _BT
    _BT = bt
    with counter.get_lock():          # tandai: proses ini sudah siap
        counter.value += 1


def make_pool(bt, procs, max_wait=300):
    """Buat Pool lalu TUNGGU sampai semua proses benar-benar siap (penting di Windows/spawn)."""
    t0 = time.time()
    counter = Value("i", 0)
    pool = Pool(procs, initializer=_init_pool, initargs=(bt, counter))
    while counter.value < procs:
        if time.time() - t0 > max_wait:
            pool.terminate()
            raise RuntimeError(f"Pool belum siap setelah {max_wait} detik")
        time.sleep(0.02)
    return pool, time.time() - t0


def local_ip():
    """IP komputer ini di jaringan (tidak mengirim paket apa pun)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def _row(row):
    return [sum(map(mul, row, c)) for c in _BT]


# ====================================================================
# Pengukuran sumber daya & pencatatan hasil
# ====================================================================
def sys_cpu_start():
    if psutil:
        psutil.cpu_percent(interval=None)


def sys_cpu_end():
    return psutil.cpu_percent(interval=None) if psutil else None


def proc_mem_mb():
    if not psutil:
        return None
    p = psutil.Process()
    total = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.Error:
            pass
    return total / (1024 * 1024)


CSV_FIELDS = [
    "waktu", "mode", "balance", "node_atau_proses", "ukuran", "rows_per_task", "jumlah_task",
    "execution_time_s", "speedup", "efficiency", "throughput_task_per_s",
    "master_cpu_pct", "master_mem_mb", "worker_cpu_pct_avg", "worker_mem_mb_avg",
    "jumlah_kegagalan", "recovery_time_avg_s", "recovery_time_max_s", "hasil_valid",
    "transfer_B_avg_s", "task_per_worker",
    "startup_pool_avg_s", "startup_pool_max_s", "setup_s", "speedup_termasuk_setup",
]


def find_baseline(csv_path, size):
    """Ambil waktu sequential terakhir untuk ukuran matriks yang sama."""
    if not os.path.exists(csv_path):
        return None
    base = None
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("mode") == "sequential" and row.get("ukuran") == str(size):
                base = float(row["execution_time_s"])
    return base


def verify(a, b_t, c, samples=30):
    rnd = random.Random(1)
    n = len(a)
    for _ in range(samples):
        i, j = rnd.randrange(n), rnd.randrange(n)
        if c[i] is None or c[i][j] != sum(map(mul, a[i], b_t[j])):
            return False
    return True


def output_result(args, c):
    """Tampilkan pojok kiri atas matriks C (--show N) dan/atau simpan ke file (--save-result)."""
    if args.show:
        k = min(args.show, len(c))
        print(f"\nPojok kiri atas matriks C ({k}x{k} dari {len(c)}x{len(c)}):")
        for row in c[:k]:
            print("  " + " ".join(f"{v:7d}" for v in row[:k]))
    if args.save_result:
        with open(args.save_result, "w") as f:
            for row in c:
                f.write(" ".join(map(str, row)) + "\n")
        print(f"Matriks hasil lengkap disimpan ke {args.save_result}")


def show_input(args, a, b):
    """Tampilkan pojok kiri atas matriks input A dan B (--show-input N)."""
    k = min(args.show_input, len(a))
    if not k:
        return
    print(f"Isi A dan B dibangkitkan acak (angka 0-9), seed A={args.seed}, seed B={args.seed + 1}")
    for name, mat in (("A", a), ("B", b)):
        print(f"\nPojok kiri atas matriks {name} ({k}x{k} dari {len(mat)}x{len(mat)}):")
        for row in mat[:k]:
            print("  " + " ".join(f"{v:4d}" for v in row[:k]))
    print()


def report(args, mode, nodes, elapsed, total_tasks, valid, extra=None):
    extra = extra or {}
    baseline = args.baseline if args.baseline else find_baseline(args.csv, args.size)
    speedup = efficiency = None
    if mode == "sequential":
        speedup, efficiency = 1.0, 1.0
    elif baseline:
        speedup = baseline / elapsed
        efficiency = speedup / nodes  # efficiency = speedup / jumlah node (atau proses untuk mode local)
    throughput = total_tasks / elapsed
    setup_s = extra.get("setup_s")
    speedup_incl = None
    if mode != "sequential" and baseline and setup_s is not None:
        speedup_incl = baseline / (elapsed + setup_s)    # speedup jika waktu setup ikut dihitung

    def f(x, nd=3):
        return "-" if x is None else round(x, nd)

    row = {
        "waktu": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "balance": extra.get("balance", "-"),
        "node_atau_proses": nodes,
        "ukuran": args.size,
        "rows_per_task": args.rows_per_task,
        "jumlah_task": total_tasks,
        "execution_time_s": round(elapsed, 4),
        "speedup": f(speedup),
        "efficiency": f(efficiency),
        "throughput_task_per_s": round(throughput, 3),
        "master_cpu_pct": f(extra.get("cpu"), 1),
        "master_mem_mb": f(extra.get("mem"), 1),
        "worker_cpu_pct_avg": f(extra.get("w_cpu"), 1),
        "worker_mem_mb_avg": f(extra.get("w_mem"), 1),
        "jumlah_kegagalan": extra.get("failures", 0),
        "recovery_time_avg_s": f(extra.get("rec_avg"), 4),
        "recovery_time_max_s": f(extra.get("rec_max"), 4),
        "hasil_valid": "ya" if valid else "TIDAK",
        "transfer_B_avg_s": f(extra.get("cfg_avg"), 4),
        "task_per_worker": extra.get("per_worker", "-"),
        "startup_pool_avg_s": f(extra.get("startup_avg"), 3),
        "startup_pool_max_s": f(extra.get("startup_max"), 3),
        "setup_s": f(setup_s, 3),
        "speedup_termasuk_setup": f(speedup_incl),
    }
    if os.path.exists(args.csv):
        with open(args.csv, newline="") as fh:
            old_header = next(csv.reader(fh), [])
        if old_header != CSV_FIELDS:      # format lama: cadangkan supaya kolom tidak bentrok
            backup = args.csv.replace(".csv", "_lama.csv")
            os.replace(args.csv, backup)
            print(f"(format {args.csv} lama, dicadangkan ke {backup})")
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)

    print("\n================ HASIL ================")
    bal = f" | {row['balance']}" if row["balance"] != "-" else ""
    print(f"{mode}{bal} | {nodes} {'proses' if mode != 'distributed' else 'Worker'} | "
          f"{args.size}x{args.size} | {args.rows_per_task} baris/task | {total_tasks} task")
    for k in ("execution_time_s", "speedup", "efficiency", "throughput_task_per_s", "setup_s",
              "master_cpu_pct", "worker_cpu_pct_avg", "worker_mem_mb_avg",
              "jumlah_kegagalan", "recovery_time_avg_s", "hasil_valid"):
        if row[k] != "-" or k in ("speedup", "efficiency"):
            print(f"{k:24}: {row[k]}")
    if mode != "sequential" and not baseline:
        print("(speedup kosong: jalankan --mode sequential dulu atau beri --baseline DETIK)")
    print(f"execution_time_s = waktu komputasi tanpa setup. Detail lengkap ada di {args.csv}")


# ====================================================================
# Mode sequential & local
# ====================================================================
def run_sequential(args, a, bt):
    sys_cpu_start()
    t0 = time.time()
    c = mult_rows(a, bt)
    elapsed = time.time() - t0
    tasks = -(-len(a) // args.rows_per_task)
    report(args, "sequential", 1, elapsed, tasks, verify(a, bt, c),
           {"cpu": sys_cpu_end(), "mem": proc_mem_mb()})
    output_result(args, c)


def run_local(args, a, bt):
    procs = args.procs or cpu_count()
    tasks = -(-len(a) // args.rows_per_task)
    print(f"Menyiapkan {procs} proses (multiprocessing) ...")
    pool, startup = make_pool(bt, procs)
    print(f"{procs} proses siap dalam {startup:.2f}s. Mulai komputasi.")
    sys_cpu_start()
    t0 = time.time()
    try:
        c = pool.map(_row, a, chunksize=args.rows_per_task)
        elapsed = time.time() - t0
        mem = proc_mem_mb()
    finally:
        pool.terminate()
        pool.join()
    report(args, "local", procs, elapsed, tasks, verify(a, bt, c),
           {"cpu": sys_cpu_end(), "mem": mem, "startup_avg": startup, "startup_max": startup, "setup_s": startup})
    output_result(args, c)


# ====================================================================
# Mode distributed
# ====================================================================
class Coordinator:
    def __init__(self, args, a, bt):
        self.args, self.A, self.BT = args, a, bt
        n = len(a)
        rpt = args.rows_per_task
        self.tasks = [(i, s, min(s + rpt, n)) for i, s in enumerate(range(0, n, rpt))]
        self.total = len(self.tasks)
        self.C = [None] * n

        self.lock = threading.Lock()
        self.done = set()
        self.retry = queue.Queue()      # task yang gagal -> dikerjakan worker lain (fault tolerance)
        self.shared = queue.Queue()     # antrean bersama (dynamic load balancing)
        self.own = {}                   # antrean per worker (static)
        self.workers = {}               # wid -> info
        self.per_worker = {}            # wid -> jumlah task selesai
        self.alive = 0
        self.next_wid = 0
        self.fail_time = {}             # task id -> waktu kegagalan terdeteksi
        self.recovery = []
        self.failures = 0
        self.stats = []                 # (cpu, mem) yang dilaporkan worker
        self.cfg_times = []             # waktu kirim matriks B per worker (perkiraan transfer)
        self.start_evt = threading.Event()
        self.finish_evt = threading.Event()
        self.end_time = None
        self.t_start = None
        self.startup = {}               # wid -> waktu Worker menyiapkan Pool (dilaporkan lewat READY)
        self.busy = {}                  # wid -> total waktu kerja (diukur Master)
        self.failed = set()             # wid Worker yang gagal saat komputasi
        self.cfg_by = {}                # wid -> waktu kirim matriks B
        self.next_report = 10

    # ---------- antrean ----------
    def prepare_queues(self):
        wids = sorted(w for w in self.workers if w in self.startup)
        if self.args.balance == "static":
            for w in wids:
                self.own[w] = queue.Queue()
            for k, t in enumerate(self.tasks):       # dibagi rata di awal
                self.own[wids[k % len(wids)]].put(t)
        else:
            for t in self.tasks:
                self.shared.put(t)

    def get_task(self, wid):
        try:
            return self.retry.get_nowait()
        except queue.Empty:
            pass
        q = self.own.get(wid) if self.args.balance == "static" else self.shared
        if q is not None:
            try:
                return q.get_nowait()
            except queue.Empty:
                pass
        return None

    def tlog(self, text):
        """log per task dengan waktu relatif sejak komputasi dimulai"""
        if self.args.verbose and self.t_start is not None:
            print(f"    [{time.time() - self.t_start:7.2f}s] {text}")

    def finished(self):
        return self.finish_evt.is_set()

    def record(self, wid, task, msg):
        tid, s, e = task
        now = time.time()
        with self.lock:
            if tid in self.done:
                return
            self.C[s:e] = msg["rows"]
            self.done.add(tid)
            self.per_worker[wid] = self.per_worker.get(wid, 0) + 1
            if tid in self.fail_time:
                self.recovery.append(now - self.fail_time[tid])
            if msg.get("cpu") is not None:
                self.stats.append((msg["cpu"], msg.get("mem")))
            pct = 100 * len(self.done) // self.total
            if not self.args.verbose and pct >= self.next_report:
                print(f"    progres {pct}% ({len(self.done)}/{self.total} task)")
                self.next_report = pct + 10
            if len(self.done) == self.total:
                self.end_time = now
                self.finish_evt.set()

    # ---------- satu thread per worker ----------
    def handle(self, conn, addr):
        wid, task, host = None, None, "?"
        try:
            hello = recv_msg(conn)
            host = hello.get("host", "?")
            hello["ip"] = addr[0]
            with self.lock:
                wid = self.next_wid
                self.next_wid += 1
                self.workers[wid] = hello
                self.alive += 1
            print(f"[+] Worker {wid} terhubung: {host} ({addr[0]}), {hello.get('procs')} proses")
            conn.settimeout(self.args.startup_timeout)
            t_cfg = time.time()
            send_msg(conn, {"type": "CONFIG", "BT": self.BT, "wid": wid})
            cfg_time = time.time() - t_cfg
            with self.lock:
                self.cfg_times.append(cfg_time)
                self.cfg_by[wid] = cfg_time
            if self.args.verbose:
                print(f"    Matriks B ({len(self.BT)}x{len(self.BT)}) dikirim ke Worker {wid} dalam {cfg_time:.3f}s; "
                      f"menunggu Worker menyiapkan proses ...")
            ready = recv_msg(conn)                       # READY: Pool di Worker sudah siap
            with self.lock:
                self.startup[wid] = ready.get("startup")
            print(f"[v] Worker {wid} ({host}) siap: {hello.get('procs')} proses aktif, startup {ready.get('startup', 0):.2f}s")
            conn.settimeout(self.args.timeout)
            self.start_evt.wait()
            while True:
                if self.finished():
                    send_msg(conn, {"type": "DONE"})
                    self.tlog(f"Worker {wid} diberi sinyal DONE (semua task selesai)")
                    break
                task = self.get_task(wid)
                if task is None:
                    time.sleep(0.05)     # mungkin ada task requeue dari worker lain yang gagal
                    continue
                tid, s, e = task
                t_task = time.time()
                self.tlog(f"Task {tid} (baris {s}-{e - 1}) dikirim ke Worker {wid} [{host}]")
                send_msg(conn, {"type": "TASK", "id": tid, "rows": self.A[s:e]})
                msg = recv_msg(conn)
                dt = time.time() - t_task
                with self.lock:
                    self.busy[wid] = self.busy.get(wid, 0.0) + dt
                self.record(wid, task, msg)
                self.tlog(f"Task {tid} selesai oleh Worker {wid} dalam {dt:.2f}s "
                          f"({len(self.done)}/{self.total} task)")
                task = None
        except (OSError, EOFError, pickle.UnpicklingError) as ex:   # termasuk socket.timeout
            if wid is not None and not self.start_evt.is_set():
                with self.lock:                  # putus sebelum komputasi dimulai: belum ada task yang hilang
                    self.workers.pop(wid, None)
                    self.startup.pop(wid, None)
                print(f"[!] Worker {wid} terputus sebelum komputasi dimulai ({type(ex).__name__}); menunggu Worker lain")
            elif wid is not None and not self.finished():
                with self.lock:
                    self.failures += 1
                    self.failed.add(wid)
                    if task is not None:
                        self.fail_time.setdefault(task[0], time.time())
                        self.retry.put(task)
                    own = self.own.get(wid)
                    while own is not None and not own.empty():   # task statis milik worker mati
                        try:
                            self.retry.put(own.get_nowait())
                        except queue.Empty:
                            break
                tid_txt = f"task {task[0]}" if task else "tanpa task aktif"
                print(f"[!] Worker {wid} gagal ({type(ex).__name__}); {tid_txt} dikembalikan ke antrean")
        finally:
            if wid is not None:
                with self.lock:
                    self.alive -= 1
            try:
                conn.close()
            except OSError:
                pass

    def serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.args.host, self.args.port))
        srv.listen(64)

        def accept_loop():
            while True:
                try:
                    conn, addr = srv.accept()
                except OSError:
                    return
                threading.Thread(target=self.handle, args=(conn, addr), daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        my_ip = local_ip()
        print(f"Master aktif di {self.args.host}:{self.args.port} | host: {socket.gethostname()} | IP: {my_ip} | "
              f"balance={self.args.balance} | {self.total} task | menunggu {self.args.workers} worker...")
        print(f"Di tiap Worker jalankan:  python worker.py --master {my_ip} --port {self.args.port}")
        while len(self.workers) < self.args.workers:
            time.sleep(0.2)
        t_connected = time.time()
        print("Semua Worker terhubung. Menunggu semua Worker siap (terima matriks B + menyiapkan proses) ...")
        while True:
            with self.lock:
                n_ready = sum(1 for w in self.workers if w in self.startup)
            if n_ready >= self.args.workers:
                break
            time.sleep(0.1)
        wait_ready = time.time() - t_connected

        with self.lock:
            self.prepare_queues()
        print(f"Semua {self.args.workers} Worker siap (menunggu siap setelah semua terhubung: {wait_ready:.2f}s). "
              f"Mulai komputasi ({self.args.size}x{self.args.size}); timer dimulai sekarang.")
        sys_cpu_start()
        t0 = time.time()
        self.t_start = t0
        if self.args.balance == "static":
            print("Mode STATIC: task dibagi rata di awal -> " +
                  ", ".join(f"Worker {w}: {q.qsize()} task" for w, q in sorted(self.own.items())))
        else:
            print("Mode DYNAMIC: semua task masuk satu antrean, Worker yang selesai langsung mengambil task berikutnya")
        if self.args.verbose:
            print("--- log task (waktu dihitung sejak komputasi dimulai) ---")
        self.start_evt.set()

        dead_since = None
        while not self.finish_evt.wait(0.5):
            if self.alive == 0:
                dead_since = dead_since or time.time()
                if time.time() - dead_since > self.args.abort_after:
                    print("Semua worker mati dan tidak ada yang bergabung kembali. Dibatalkan.")
                    return
            else:
                dead_since = None
        elapsed = self.end_time - t0
        cpu, mem = sys_cpu_end(), proc_mem_mb()
        time.sleep(0.5)    # beri waktu pesan DONE terkirim ke worker
        srv.close()

        print("\nRekap per Worker:")
        print(f"  {'Worker':<7}{'Host':<18}{'IP':<16}{'Core':>5}{'Task':>6}{'Waktu kerja(s)':>16}{'Startup(s)':>12}  Status")
        for wid in sorted(set(self.workers) | set(self.per_worker)):
            info = self.workers.get(wid, {})
            st = self.startup.get(wid)
            print(f"  {wid:<7}{str(info.get('host', '?'))[:16]:<18}{str(info.get('ip', '?')):<16}"
                  f"{info.get('procs', '?'):>5}{self.per_worker.get(wid, 0):>6}{self.busy.get(wid, 0.0):>16.2f}"
                  f"{('-' if st is None else format(st, '.2f')):>12}  {'GAGAL' if wid in self.failed else 'OK'}")
        valid = verify(self.A, self.BT, self.C)
        w_cpu = w_mem = None
        cpus = [s[0] for s in self.stats if s[0] is not None]
        mems = [s[1] for s in self.stats if s[1] is not None]
        if cpus:
            w_cpu = sum(cpus) / len(cpus)
        if mems:
            w_mem = sum(mems) / len(mems)
        extra = {
            "balance": self.args.balance, "cpu": cpu, "mem": mem, "w_cpu": w_cpu, "w_mem": w_mem,
            "failures": self.failures,
            "startup_avg": (sum(v for v in self.startup.values() if v is not None) / len(self.startup)) if self.startup else None,
            "startup_max": max((v for v in self.startup.values() if v is not None), default=None),
            # setup per Worker = kirim B + siapkan Pool; setup berjalan paralel, jadi diambil yang terlama
            "setup_s": max((self.cfg_by.get(w, 0.0) + s for w, s in self.startup.items() if s is not None), default=None),
            "cfg_avg": sum(self.cfg_times) / len(self.cfg_times) if self.cfg_times else None,
            "per_worker": ";".join(f"w{k}={v}" for k, v in sorted(self.per_worker.items())),
            "rec_avg": sum(self.recovery) / len(self.recovery) if self.recovery else None,
            "rec_max": max(self.recovery) if self.recovery else None,
        }
        report(self.args, "distributed", self.args.workers, elapsed, self.total, valid, extra)
        output_result(self.args, self.C)


# ====================================================================
def main():
    p = argparse.ArgumentParser(description="Master - Distributed Matrix Multiplication")
    p.add_argument("--mode", choices=["sequential", "local", "distributed"], default="distributed")
    p.add_argument("--size", type=int, default=500, help="ukuran matriks N x N")
    p.add_argument("--rows-per-task", type=int, default=5, help="jumlah baris A per task")
    p.add_argument("--workers", type=int, default=9, help="jumlah worker yang ditunggu (distributed)")
    p.add_argument("--procs", type=int, default=0, help="jumlah proses (mode local), default = jumlah core")
    p.add_argument("--balance", choices=["dynamic", "static"], default="dynamic")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--timeout", type=float, default=60, help="batas waktu worker membalas satu task (detik)")
    p.add_argument("--abort-after", type=float, default=30, help="batalkan jika semua worker mati selama N detik")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline", type=float, default=0, help="waktu sequential (detik) untuk hitung speedup")
    p.add_argument("--csv", default="results.csv")
    p.add_argument("--startup-timeout", type=float, default=180, help="batas waktu Worker menyiapkan proses setelah menerima B (detik)")
    p.add_argument("--show-input", type=int, default=0, help="tampilkan pojok kiri atas matriks input A dan B (N x N)")
    p.add_argument("--verbose", action="store_true", help="tampilkan log per task (default: ringkas, progres per 10%%)")
    p.add_argument("--quiet", action="store_true", help="(tetap diterima; tampilan default sudah ringkas)")
    p.add_argument("--show", type=int, default=0, help="tampilkan pojok kiri atas matriks hasil (N x N)")
    p.add_argument("--save-result", default="", help="simpan matriks hasil lengkap ke file teks")
    args = p.parse_args()

    print(f"Membuat matriks {args.size}x{args.size} ...")
    a = gen_matrix(args.size, args.seed)
    b = gen_matrix(args.size, args.seed + 1)
    bt = transpose(b)
    show_input(args, a, b)

    if args.mode == "sequential":
        run_sequential(args, a, bt)
    elif args.mode == "local":
        run_local(args, a, bt)
    else:
        Coordinator(args, a, bt).serve()


if __name__ == "__main__":
    main()