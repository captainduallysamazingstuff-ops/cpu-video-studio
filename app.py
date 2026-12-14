"""CPU Video Studio - pick a photo, describe the motion, get a video. Runs on CPU with 8 GB RAM."""
import os, sys, threading, queue, time, subprocess, traceback
import multiprocessing
if sys.stderr is None: sys.stderr = open(os.devnull, "w")   # windowed exe has no console
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

OUT_DIR = os.path.join(os.path.expanduser("~"), "Videos", "CPU Video Studio")
BG, FG, ACC = "#101418", "#EAEFF4", "#4C9AFF"

def open_path(p):
    if os.name == "nt": os.startfile(p)
    else: subprocess.Popen(["xdg-open", p])

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CPU Video Studio"); self.geometry("560x720"); self.configure(bg=BG)
        self.q = queue.Queue(); self.photo = None; self.out = None; self.busy = False; self.thumb = None
        st = ttk.Style(self); st.theme_use("clam")
        st.configure("TLabel", background=BG, foreground=FG, font=("Segoe UI", 11))
        st.configure("H.TLabel", font=("Segoe UI", 20, "bold"))
        st.configure("S.TLabel", foreground="#9AA7B4", font=("Segoe UI", 10))
        st.configure("TCheckbutton", background=BG, foreground="#9AA7B4", font=("Segoe UI", 10))
        st.configure("TButton", font=("Segoe UI", 11), padding=8)
        st.configure("Go.TButton", font=("Segoe UI", 13, "bold"), padding=12, background=ACC, foreground="white")
        st.configure("Horizontal.TProgressbar", background=ACC, troughcolor="#1C232B")
        P = dict(padx=24)
        ttk.Label(self, text="CPU Video Studio", style="H.TLabel").pack(anchor="w", pady=(20, 0), **P)
        ttk.Label(self, text="Turn a photo into a short video.", style="S.TLabel").pack(anchor="w", pady=(0, 14), **P)

        ttk.Label(self, text="1. Choose a photo").pack(anchor="w", **P)
        self.pbtn = tk.Button(self, text="Click to choose a photo", command=self.pick, bg="#1C232B", fg=FG, relief="flat",
                              font=("Segoe UI", 11), cursor="hand2", height=11, compound="center", bd=0, activebackground="#26303A", activeforeground=FG)
        self.pbtn.pack(fill="x", pady=(4, 14), **P)

        ttk.Label(self, text="2. What should move?").pack(anchor="w", **P)
        self.motion = tk.Text(self, height=3, wrap="word", font=("Segoe UI", 11), bg="#1C232B", fg=FG, insertbackground=FG, relief="flat", padx=8, pady=8)
        self.motion.pack(fill="x", pady=(4, 4), **P)
        self.motion.insert("1.0", "gentle wind, slow camera zoom in")
        self.fast = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="Faster, lower quality", variable=self.fast).pack(anchor="w", pady=(0, 10), **P)

        self.go = ttk.Button(self, text="Make my video", style="Go.TButton", command=self.start); self.go.pack(fill="x", pady=4, **P)
        self.bar = ttk.Progressbar(self, maximum=100); self.bar.pack(fill="x", pady=(10, 2), **P)
        self.msg = ttk.Label(self, text="First time only: it downloads about 7 GB of models. Later videos take a few minutes.",
                             style="S.TLabel", wraplength=500); self.msg.pack(anchor="w", **P)
        row = tk.Frame(self, bg=BG); row.pack(fill="x", pady=12, **P)
        self.play_btn = ttk.Button(row, text="Play video", command=lambda: self.out and open_path(self.out), state="disabled"); self.play_btn.pack(side="left")
        ttk.Button(row, text="Open folder", command=lambda: (os.makedirs(OUT_DIR, exist_ok=True), open_path(OUT_DIR))).pack(side="left", padx=8)
        self.after(150, self.poll)

    def pick(self):
        f = filedialog.askopenfilename(title="Choose a photo", filetypes=[("Photos", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not f: return
        from PIL import Image, ImageTk
        self.photo = f
        im = Image.open(f).convert("RGB"); im.thumbnail((500, 230))
        self.thumb = ImageTk.PhotoImage(im); self.pbtn.config(image=self.thumb, text="", height=im.height)

    def start(self):
        if self.busy: return
        m = self.motion.get("1.0", "end").strip()
        if not self.photo: return messagebox.showinfo("Choose a photo", "Please choose a photo first.")
        if not m: return messagebox.showinfo("Describe the motion", "Tell me what should move.")
        os.makedirs(OUT_DIR, exist_ok=True)
        out = os.path.join(OUT_DIR, time.strftime("video_%Y%m%d_%H%M%S.mp4"))
        self.busy = True; self.go.config(state="disabled"); self.play_btn.config(state="disabled"); self.bar["value"] = 0
        size = 256 if self.fast.get() else 384
        threading.Thread(target=self.work, args=(self.photo, m, out, size), daemon=True).start()

    def work(self, photo, motion, out, size):
        try:
            import engine
            engine.generate(photo, motion, out, size=size, progress=lambda t, p: self.q.put(("p", t, p)))
            self.q.put(("done", out, 0))
        except Exception as e:
            traceback.print_exc()
            self.q.put(("err", f"{type(e).__name__}: {e}", 0))

    def poll(self):
        try:
            while True:
                k, a, b = self.q.get_nowait()
                if k == "p": self.msg.config(text=a); self.bar["value"] = b
                elif k == "done":
                    self.out = a; self.busy = False; self.go.config(state="normal"); self.play_btn.config(state="normal")
                    self.bar["value"] = 100; self.msg.config(text="Done. Saved to " + a); open_path(a)
                else:
                    self.busy = False; self.go.config(state="normal"); self.msg.config(text="Something went wrong.")
                    messagebox.showerror("Could not make the video", a + "\n\nTry closing other programs, or tick 'Faster, lower quality'. Check your internet connection for the first run.")
        except queue.Empty: pass
        self.after(150, self.poll)

def selftest(log):
    import importlib
    for m in ["numpy", "PIL", "torch", "safetensors", "huggingface_hub", "transformers", "diffusers", "accelerate", "imageio", "imageio_ffmpeg", "engine"]:
        importlib.import_module(m); log("import ok: " + m)
    import imageio_ffmpeg; log("ffmpeg " + imageio_ffmpeg.get_ffmpeg_exe())
    a = App(); a.update(); a.destroy(); log("window ok")
    log("SELFTEST OK")

def e2e(log):
    """Full generation test (used by CI): synthetic photo -> real video."""
    import psutil
    from PIL import Image, ImageDraw
    import engine
    d = os.path.join(os.path.expanduser("~"), "e2e"); os.makedirs(d, exist_ok=True)
    img = Image.new("RGB", (480, 360), (120, 180, 240)); dr = ImageDraw.Draw(img)
    dr.ellipse((190, 120, 290, 220), fill=(240, 200, 60)); dr.rectangle((0, 260, 480, 360), fill=(60, 140, 60))
    photo = os.path.join(d, "photo.png"); img.save(photo)
    global open_path
    open_path = lambda p: None
    errors = []
    messagebox.showerror = lambda t, m, **k: errors.append(m)
    messagebox.showinfo = lambda t, m, **k: errors.append(m)
    a = App(); a.photo = photo
    a.motion.delete("1.0", "end"); a.motion.insert("1.0", "the sun glows and clouds drift slowly")
    a.fast.set(False)                      # real default: 384px
    t = time.time(); peak = 0; last = ""
    a.start()
    while a.busy:
        a.update(); time.sleep(0.2)
        peak = max(peak, psutil.Process().memory_info().rss >> 20)
        m = a.msg.cget("text")
        if m != last: last = m; log("%s (RSS %d MB)" % (m, peak))
    a.update(); a.destroy()
    if errors: raise RuntimeError("UI error: " + errors[0])
    out = a.out; n = os.path.getsize(out)
    log("video bytes %d, secs %d, peak RSS MB %d" % (n, time.time() - t, peak))
    import imageio.v3 as iio
    fr = iio.imread(out); log("frames %s" % (fr.shape,))
    assert n > 5000 and fr.shape[0] >= 8 and fr.shape[1] == 384
    log("E2E OK")

def main(log=lambda m: None):
    if "--selftest" in sys.argv: selftest(log)
    elif "--e2e" in sys.argv: e2e(log)
    else: log("opening window"); App().mainloop()

if __name__ == "__main__":
    multiprocessing.freeze_support(); main()
