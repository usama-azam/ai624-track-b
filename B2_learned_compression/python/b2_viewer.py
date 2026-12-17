"""Live B2 demo viewer (pygame). Covers the three required demonstrations.

    python b2_viewer.py --link ble --decab-dir ../runs/stage2/b2_out
    python b2_viewer.py --link serial
(defaults: --ckpt = main codec s222, --ckpt-fast = fast encoder p8; the firmware holds both encoders)

Keys
  S        start/stop the live stream
  UP/DOWN  raise/lower the emulated link budget (BW, bytes/s); 0 = budget off (all channels)
  1..9,+/- fixed prefix length k
  P        Demo 2: encode ONE live frame once, show reconstructions from 1..N channels
  E        switch the board's encoder: main codec (s222) <-> fast encoder (p8); each frame says which one
           made it and is decoded with the matching decoder
  R        Demo 3: grab one raw camera frame, reconstruct with the D1..D4 pairs at several k
           (needs --decab-dir with the decab_<enc>_D{1..4} checkpoints)
  Q/Esc    quit
Every received frame is logged to results/b2_live_<time>.csv (bytes, k, bpp, latency split).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pygame
import torch

import b2c
from b2_link import BleLink, SerialLink
from b2lib import Codec, tail_drop
from export_b2 import load_ckpt

HERE = Path(__file__).resolve().parent
BW_MAX = 4000   # B/s; 12 ch x 248 B at the fast encoder's ~1 fps is ~3,000 B/s (2026-12-14: UP grew to 13.9 MB/s)
SCALE = 3


def to_surface(img: np.ndarray, scale=SCALE):
    s = pygame.surfarray.make_surface(np.ascontiguousarray(img.transpose(1, 0, 2)))
    return pygame.transform.scale(s, (img.shape[1] * scale, img.shape[0] * scale))


@torch.no_grad()
def decode(model: Codec, codes: np.ndarray, k: int) -> np.ndarray:
    L = (1 << model.bits) - 1
    z = torch.from_numpy(codes.astype(np.float32) / L)[None]
    rec = model.decoder(tail_drop(z, k))[0].clamp(0, 1)
    return (rec.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def grid(images, labels, cols, font):
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    surf = pygame.Surface((cols * w * 2, rows * (h * 2 + 18)))
    surf.fill((20, 20, 20))
    for i, (im, lab) in enumerate(zip(images, labels)):
        x, y = (i % cols) * w * 2, (i // cols) * (h * 2 + 18)
        surf.blit(to_surface(im, 2), (x, y + 18))
        surf.blit(font.render(lab, True, (255, 255, 0)), (x + 4, y + 2))
    return surf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE.parent / "runs/stage2/b2_out/qat_s222_D3_b5/model.pt"),
                    help="decoder for encoder 0 (main codec, encoder_model.h)")
    ap.add_argument("--ckpt-fast", default=str(HERE.parent / "runs/stage3_fast/stage2/qat_p8_D3_b5/model.pt"),
                    help="decoder for encoder 1 (fast encoder, encoder_model_fast.h)")
    ap.add_argument("--link", default="serial", choices=["serial", "ble"])
    ap.add_argument("--port", default=None)
    ap.add_argument("--decab-dir", default="")
    ap.add_argument("--fps-target", type=float, default=0.4,
                    help="frame rate the link budget is shared over with the main encoder (measured 0.36 fps)")
    ap.add_argument("--fps-fast", type=float, default=1.0,
                    help="the same with the fast encoder (measured ~1.05 fps)")
    ap.add_argument("--gap-us", type=int, default=0,
                    help="BLE only: pause between notifications on the board in microseconds (firmware default 30000, "
                         "tuned on Windows). 2026-12-17 on macOS the 50 kB raw frame of demo 3 arrived incomplete at "
                         "30 ms; a larger gap trades frame rate for fewer lost notifications")
    a = ap.parse_args()

    models = [load_ckpt(a.ckpt), load_ckpt(a.ckpt_fast) if os.path.exists(a.ckpt_fast) else None]
    names = ["main " + Path(a.ckpt).parent.name.replace("qat_", "").split("_")[0],
             "fast " + Path(a.ckpt_fast).parent.name.replace("qat_", "").split("_")[0]]
    fps_of = [a.fps_target, a.fps_fast]
    enc_id = 0
    model = models[0]
    if a.link == "ble":
        try:
            link = BleLink()
        except RuntimeError:
            # usually a previous host session that died still holds the link: ask the board (USB) to drop it
            import serial
            from b2_link import find_serial
            print("BLE: board not advertising - sending DISC over USB and retrying")
            with serial.Serial(a.port or find_serial(), 115200, timeout=0.5) as s_:
                s_.write(b"STREAM 0\nDISC\n"); time.sleep(3)
            link = BleLink()
    else:
        link = SerialLink(a.port)

    def send(cmd):   # never let a dropped BLE link kill the demo; the loop below reconnects
        try:
            link.send(cmd); return True
        except Exception:  # noqa
            link.connected = False; return False

    send(f"ENC {enc_id}"); send(f"FPS {fps_of[enc_id]}")
    if a.gap_us and a.link == "ble":
        send(f"GAP {a.gap_us}")
    pygame.init()
    font = pygame.font.SysFont("consolas", 16)
    screen = pygame.display.set_mode((176 * SCALE + 360, 144 * SCALE + 40))
    pygame.display.set_caption(f"AI624 B2 viewer ({link.kind})")
    out = HERE.parent / "results"; out.mkdir(exist_ok=True)
    logf = open(out / f"b2_live_{time.strftime('%Y%m%d_%H%M%S')}.csv", "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "fid", "k", "N", "bits", "payload_bytes", "bpp", "capture_ms", "encode_ms", "transmit_ms",
                  "decode_ms", "display_ms", "fps", "bw", "encoder"])
    logf.flush()
    bw, k_fixed, streaming = 0, model.N, False
    last_img, stats, extra, times = None, {}, None, []
    texts = []
    running = True
    last_try, pending_log, rc_thread, restore = 0.0, False, None, False
    while running:
        # BLE dropped: reconnect in a background thread (the window keeps responding), then restore state
        if not link.connected and (rc_thread is None or not rc_thread.is_alive()) and time.time() - last_try > 3:
            last_try = time.time(); restore = True
            rc_thread = threading.Thread(target=link.reconnect, daemon=True); rc_thread.start()
        if restore and link.connected and (rc_thread is None or not rc_thread.is_alive()):
            restore = False
            send(f"ENC {enc_id}"); send(f"FPS {fps_of[enc_id]}")   # a reset board boots with encoder 0
            send(f"BW {bw}") if bw else send(f"K {k_fixed}")
            if streaming:
                send("STREAM 1")
            extra = None
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                key = ev.key
                if key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif key == pygame.K_s:
                    streaming = not streaming; send(f"STREAM {int(streaming)}")
                elif key == pygame.K_UP:   # capped: above ~4 kB/s every encoder already sends its 12 channels
                    bw = min(int(max(bw, 200) * 1.25), BW_MAX); send(f"BW {bw}")
                elif key == pygame.K_DOWN:
                    bw = int(max(bw, 250) / 1.25); send(f"BW {bw}")
                elif key == pygame.K_0:
                    bw = 0; send(f"K {k_fixed}")
                elif pygame.K_1 <= key <= pygame.K_9:
                    k_fixed = min(model.N, key - pygame.K_0); bw = 0; send(f"K {k_fixed}")
                elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    k_fixed = min(model.N, k_fixed + 1); bw = 0; send(f"K {k_fixed}")
                elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    k_fixed = max(1, k_fixed - 1); bw = 0; send(f"K {k_fixed}")
                elif key == pygame.K_e:
                    if models[1] is None:
                        texts = (texts + ["#HOST no --ckpt-fast decoder: cannot switch"])[-6:]
                    else:
                        enc_id ^= 1; send(f"ENC {enc_id}"); send(f"FPS {fps_of[enc_id]}")
                        if bw: send(f"BW {bw}")
                        texts = (texts + [f"#HOST encoder -> {names[enc_id]}"])[-6:]
                elif key == pygame.K_p:
                    send("SNAP"); extra = "snap"; texts = (texts + ["#HOST waiting for one full frame (~4 s)"])[-6:]
                elif key == pygame.K_r:
                    send("RAW"); extra = "raw"; texts = (texts + ["#HOST waiting for raw frame (~7 s over BLE)"])[-6:]
        try:
            while True:
                msg = link.q.get_nowait()
                if msg[0] == "text":
                    texts = (texts + [msg[1]])[-6:]
                elif msg[0] == "frame":
                    _, hdr, payload, t0, t1 = msg
                    codes = b2c.unpack(payload, hdr["N"], hdr["k"], hdr["bits"], hdr["H"], hdr["W"])
                    fm = hdr.get("model", 0)
                    if fm > 1 or models[fm] is None:
                        texts = (texts + [f"#HOST frame from encoder {fm}: no decoder loaded"])[-6:]; continue
                    model = models[fm]; stats_model = names[fm]
                    td = time.time()
                    if extra == "snap" and hdr["k"] == hdr["N"]:
                        ims = [decode(model, codes, k) for k in range(1, hdr["N"] + 1)]
                        g = grid(ims, [f"k={k}  {k * hdr['bits'] * hdr['H'] * hdr['W'] / (144 * 176):.3f} bpp" for k in range(1, hdr["N"] + 1)], 4, font)
                        pygame.image.save(g, str(out / f"b2_progressive_{time.strftime('%H%M%S')}.png"))
                        show_modal(screen, g); extra = None
                        continue
                    last_img = decode(model, codes, hdr["k"])
                    t_dec = time.time() - td
                    times = [t for t in times + [time.time()] if time.time() - t < 5]
                    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
                    nbytes = len(payload)
                    stats = dict(k=hdr["k"], N=hdr["N"], bytes=nbytes, bpp=nbytes * 8 / (144 * 176),
                                 cap=hdr["cap_us"] / 1e3, enc=hdr["enc_us"] / 1e3, tx=(t1 - t0) * 1e3,
                                 dec=t_dec * 1e3, fps=fps, enc_name=stats_model)
                    stats["_t"] = time.time(); pending_log = True
                elif msg[0] == "raw":
                    _, hdr, frame, t0, t1 = msg
                    rgb = b2c.rgb565_to_rgb888(frame)
                    if a.decab_dir:
                        g = decoder_capacity_grid(rgb, a.decab_dir, font)
                        pygame.image.save(g, str(out / f"b2_decoder_capacity_{time.strftime('%H%M%S')}.png"))
                        show_modal(screen, g)
                    else:
                        last_img = rgb
                    extra = None
        except queue.Empty:
            pass
        screen.fill((0, 0, 0))
        if last_img is not None:
            t_disp = time.time()
            screen.blit(to_surface(last_img), (0, 0))
            if stats and pending_log:   # one CSV row per received frame (was: one per redraw)
                pending_log = False
                disp = (time.time() - t_disp) * 1e3
                log.writerow([f"{time.time():.3f}", "", stats["k"], stats["N"], model.bits, stats["bytes"], f"{stats['bpp']:.4f}",
                              f"{stats['cap']:.1f}", f"{stats['enc']:.1f}", f"{stats['tx']:.1f}", f"{stats['dec']:.1f}",
                              f"{disp:.1f}", f"{stats['fps']:.2f}", bw, stats["enc_name"]])
                logf.flush()
        lines = [f"link {link.kind}{'' if link.connected else ' (DOWN)'}  stream {'ON' if streaming else 'off'}",
                 f"budget BW {bw} B/s" if bw else f"fixed k = {k_fixed}",
                 f"encoder {names[enc_id]} (E switch)"]
        if stats:
            lines += [f"last frame: {stats['enc_name']}", f"k {stats['k']}/{stats['N']}  {stats['bytes']} B/frame",
                      f"{stats['bpp']:.3f} bpp   {stats['fps']:.2f} fps",
                      f"capture  {stats['cap']:7.1f} ms", f"encode   {stats['enc']:7.1f} ms",
                      f"transmit {stats['tx']:7.1f} ms", f"decode   {stats['dec']:7.1f} ms",
                      f"total ~  {stats['cap'] + stats['enc'] + stats['tx'] + stats['dec']:7.1f} ms"]
        lines += ["", "S stream  UP/DN budget  0 off", "1-9 +/- k   P progressive", "E encoder  R decoder grid  Q quit", ""] + texts
        for i, s in enumerate(lines):
            screen.blit(font.render(s[:44], True, (220, 220, 220)), (176 * SCALE + 10, 10 + 20 * i))
        pygame.display.flip()
        time.sleep(0.01)
    send("STREAM 0")
    try:
        link.close()
    except Exception:  # noqa
        pass
    logf.close(); pygame.quit()


def show_modal(screen, surf):
    """show a grid until any key is pressed"""
    win = pygame.display.set_mode(surf.get_size())
    win.blit(surf, (0, 0)); pygame.display.flip()
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type in (pygame.KEYDOWN, pygame.QUIT):
                waiting = False
        time.sleep(0.02)
    pygame.display.set_mode((176 * SCALE + 360, 144 * SCALE + 40))


@torch.no_grad()
def decoder_capacity_grid(rgb: np.ndarray, decab_dir: str, font, ks=(1, 3, 6, 12)):
    """Demo 3: same frame, pairs trained with D1..D4 (same encoder arch + payload), several k."""
    x = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255
    ims, labels = [], []
    for ck in sorted(glob.glob(os.path.join(decab_dir, "decab_*_D?", "model.pt"))):
        m = load_ckpt(ck)
        z = m.latent(x)
        for k in ks:
            k = min(k, m.N)
            rec = m.decoder(tail_drop(z, k))[0].clamp(0, 1)
            ims.append((rec.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
            labels.append(f"{m.dec_name} k={k}")
    return grid(ims, labels, len(ks), font)


if __name__ == "__main__":
    main()
