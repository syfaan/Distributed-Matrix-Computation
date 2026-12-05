#!/usr/bin/env python3
"""
WORKER - Distributed Matrix Computation

Jalankan di tiap komputer Worker (Master harus sudah jalan):
  python worker.py --master 192.168.1.10
  python worker.py --master 192.168.1.10 --procs 4

Simulasi kegagalan (untuk uji fault tolerance): worker mati mendadak setelah N task
  python worker.py --master 192.168.1.10 --die-after 5

Simulasi Worker lambat (untuk uji load balancing static vs dynamic):
  python worker.py --master 192.168.1.10 --delay 0.5

Alur: HELLO -> terima CONFIG (matriks B) -> siapkan Pool -> kirim READY -> terima task -> kirim hasil -> DONE
"""
import argparse
import os
import pickle
import socket
import struct
import time
from multiprocessing import Pool, Value, cpu_count
from operator import mul

try:
    import psutil
except ImportError:  # psutil opsional
    psutil = None


# ---------- protokol pesan (sama dengan master.py) ----------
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


# ---------- komputasi (dijalankan di proses-proses pool) ----------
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


def _row(row):
    return [sum(map(mul, row, c)) for c in _BT]


def resource_usage():
    if not psutil:
        return None, None
    p = psutil.Process()
    mem = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            mem += c.memory_info().rss
        except psutil.Error:
            pass
    return psutil.cpu_percent(interval=None), mem / (1024 * 1024)


def main():
    ap = argparse.ArgumentParser(description="Worker - Distributed Matrix Multiplication")
    ap.add_argument("--master", default="127.0.0.1", help="alamat IP Master")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--procs", type=int, default=0, help="jumlah proses multiprocessing, default = jumlah core")
    ap.add_argument("--die-after", type=int, default=0, help="simulasi gagal: mati mendadak setelah N task")
    ap.add_argument("--verbose", action="store_true", help="tampilkan log per task (default: ringkas)")
    ap.add_argument("--quiet", action="store_true", help="(tetap diterima; tampilan default sudah ringkas)")
    ap.add_argument("--delay", type=float, default=0, help="simulasi worker lambat: tidur N detik setiap selesai satu task")
    args = ap.parse_args()

    procs = args.procs or cpu_count()
    host = socket.gethostname()

    print(f"Menghubungi Master {args.master}:{args.port} ...")
    sock = None
    for _ in range(30):                       # coba ulang jika Master belum siap
        try:
            sock = socket.create_connection((args.master, args.port), timeout=5)
            break
        except OSError:
            time.sleep(1)
    if sock is None:
        print("Gagal terhubung ke Master.")
        return
    sock.settimeout(None)
    my_ip = sock.getsockname()[0]

    send_msg(sock, {"type": "HELLO", "host": host, "procs": procs})
    try:
        cfg = recv_msg(sock)
    except EOFError:
        print("Master menutup koneksi.")
        return

    n_b = len(cfg["BT"])
    print("=" * 64)
    print(f" WORKER {cfg.get('wid')} | host: {host} | IP: {my_ip} | Master: {args.master}:{args.port}")
    print("=" * 64)
    print(f"Matriks B ({n_b}x{n_b}) diterima. Menyiapkan {procs} proses (multiprocessing) ...")

    try:
        pool, startup = make_pool(cfg["BT"], procs)
    except Exception as ex:                   # mis. multiprocessing tidak didukung di perangkat ini
        print(f"Gagal menyiapkan multiprocessing: {ex}")
        return
    send_msg(sock, {"type": "READY", "startup": startup})
    print(f"{procs} proses siap dalam {startup:.2f}s. Menunggu task dari Master ...")

    if psutil:
        psutil.cpu_percent(interval=None)
    handled = 0
    total_busy = 0.0
    try:
        while True:
            msg = recv_msg(sock)
            if msg["type"] == "DONE":
                print("Master mengirim sinyal DONE: semua task selesai.")
                break
            t_task = time.time()
            rows = pool.map(_row, msg["rows"])          # multiprocessing di Worker
            if args.delay:
                time.sleep(args.delay)                  # simulasi Worker lambat
            cpu, mem = resource_usage()
            send_msg(sock, {"type": "RESULT", "id": msg["id"], "rows": rows, "cpu": cpu, "mem": mem})
            handled += 1
            dt = time.time() - t_task
            total_busy += dt
            if args.verbose:
                print(f"[task {msg['id']:>3}] terima {len(msg['rows'])} baris -> dihitung {procs} proses -> "
                      f"hasil dikirim ke Master | {dt:.2f}s | total {handled} task")
            elif handled % 10 == 0:
                print(f"  ... {handled} task selesai")
            if args.die_after and handled >= args.die_after:
                print(f"[SIMULASI] Worker mati mendadak setelah {handled} task.")
                os._exit(1)
    except (EOFError, OSError):
        print("Koneksi ke Master terputus.")
    finally:
        pool.terminate()
        pool.join()
    print(f"Selesai. Total task dikerjakan: {handled} | waktu menghitung: {total_busy:.2f}s"
          + (f" | rata-rata {total_busy / handled:.2f}s/task" if handled else ""))


if __name__ == "__main__":
    main()