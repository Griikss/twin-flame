#!/usr/bin/env python3
"""
Zengge / Magic Home LED под музыку (Wi-Fi контроллеры, TCP порт 5577).

Установка:   pip install numpy sounddevice
Поиск:       python zengge_music.py --discover
Запуск:      python zengge_music.py --ip 192.168.1.50
Устройства:  python zengge_music.py --list-devices
Системный звук (то, что играет на ПК):
  Windows: включить "Стерео микшер" и указать его через --device,
  macOS:   поставить BlackHole и указать его через --device,
  Linux:   --device с именем "monitor" из PulseAudio/PipeWire.
По умолчанию берётся микрофон.
"""
import argparse
import colorsys
import socket
import sys
import time

import numpy as np

PORT = 5577


# ---------- связь с контроллером ----------
def discover(timeout=3.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(timeout)
    s.sendto(b"HF-A11ASSISTHREAD", ("255.255.255.255", 48899))
    found, end = [], time.time() + timeout
    while time.time() < end:
        try:
            data, _ = s.recvfrom(1024)
            found.append(data.decode(errors="ignore"))  # "IP,MAC,MODEL"
        except socket.timeout:
            break
    return found


def frame(r, g, b, persist=False):
    # 0x41 - не писать во флеш (быстро, для потока); 0x31 - с сохранением
    body = bytes([0x31 if persist else 0x41, r, g, b, 0x00, 0xF0, 0x0F])
    return body + bytes([sum(body) & 0xFF])


class Strip:
    def __init__(self, ip, persist=False):
        self.persist = persist
        self.sock = socket.create_connection((ip, PORT), timeout=3)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.set(0, 0, 0)

    def set(self, r, g, b):
        self.sock.sendall(frame(int(r), int(g), int(b), self.persist))

    def close(self):
        try:
            self.set(0, 0, 0)
            self.sock.close()
        except OSError:
            pass


# ---------- анализ звука ----------
class Analyzer:
    """Блок звука -> (r, g, b). Басы=красный, середина=зелёный, верха=синий,
    плюс вспышка яркости на бите и плавный дрейф оттенка."""

    def __init__(self, rate, smooth=0.5, gain=1.0):
        self.rate, self.smooth, self.gain = rate, smooth, gain
        self.peak = 1e-6          # авто-усиление
        self.level = np.zeros(3)  # сглаженные уровни
        self.avg_bass = 1e-6
        self.hue = 0.0

    def process(self, block):
        x = block.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x *= np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1.0 / self.rate)
        bands = [(20, 250), (250, 2000), (2000, 12000)]
        e = np.array([spec[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in bands])
        e = np.sqrt(e)

        # авто-усиление: медленно "забываем" пик
        self.peak = max(e.max(), self.peak * 0.995)
        e = np.clip(e / self.peak * self.gain, 0, 1)

        # сглаживание: быстрый подъём, плавный спад
        up = e > self.level
        self.level = np.where(up, e, self.level * self.smooth + e * (1 - self.smooth))

        # бит: бас резко выше своего среднего
        beat = self.level[0] > self.avg_bass * 1.35 and self.level[0] > 0.3
        self.avg_bass = self.avg_bass * 0.9 + self.level[0] * 0.1

        r, g, b = self.level
        # лёгкая подмешка дрейфующего оттенка, чтобы не было просто RGB-столбиков
        self.hue = (self.hue + 0.002) % 1.0
        hr, hg, hb = colorsys.hsv_to_rgb(self.hue, 1, 1)
        r, g, b = r * 0.8 + hr * 0.2 * r, g * 0.8 + hg * 0.2 * g, b * 0.8 + hb * 0.2 * b
        v = np.array([r, g, b]) * 255
        if beat:
            v = np.minimum(v * 1.4 + 30, 255)
        return tuple(int(c) for c in np.clip(v, 0, 255))


# ---------- запуск ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", help="индекс или часть имени аудио-устройства")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gain", type=float, default=1.0, help="чувствительность")
    ap.add_argument("--smooth", type=float, default=0.5, help="0..1, больше = плавнее")
    ap.add_argument("--persist", action="store_true", help="команда 0x31 вместо 0x41")
    a = ap.parse_args()

    if a.discover:
        for d in discover():
            print(d)
        return
    import sounddevice as sd
    if a.list_devices:
        print(sd.query_devices())
        return
    if not a.ip:
        sys.exit("Укажите --ip (найти: --discover)")

    dev = a.device
    if dev is not None and dev.isdigit():
        dev = int(dev)
    info = sd.query_devices(dev, "input")
    rate = int(info["default_samplerate"])
    block = max(256, rate // a.fps)

    strip = Strip(a.ip, a.persist)
    an = Analyzer(rate, a.smooth, a.gain)
    print(f"Слушаю: {info['name']} @ {rate} Гц. Ctrl+C - выход.")
    try:
        with sd.InputStream(device=dev, channels=1, samplerate=rate,
                            blocksize=block) as st:
            while True:
                data, _ = st.read(block)
                strip.set(*an.process(data[:, 0]))
    except KeyboardInterrupt:
        pass
    finally:
        strip.close()


if __name__ == "__main__":
    main()
