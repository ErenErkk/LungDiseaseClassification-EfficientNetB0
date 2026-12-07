"""Tkinter arayüzü: python app.py   (önce train.py ile model eğitilmiş olmalı)"""
import tkinter as tk
from tkinter import Button, Label, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

import common

DISCLAIMER = "Eğitim amaçlı bir modeldir, tıbbi tanı yerine geçmez."
SHOW = (300, 300)


def main() -> None:
    root = tk.Tk()
    root.title("Lung Image Classifier")
    root.geometry("460x600")

    try:
        model, cfg = common.load_trained()
    except Exception as e:  # dosya yok, yapı uyuşmuyor vb.
        messagebox.showerror("Model yüklenemedi", str(e))
        root.destroy()
        return

    panel = Label(root)
    result = Label(root, text="Bir görüntü seç", font=("Arial", 12), justify="left")
    state = {"orig": None, "heat": None, "show_heat": False}

    def refresh() -> None:
        img = state["heat"] if state["show_heat"] and state["heat"] is not None else state["orig"]
        if img is None:
            return
        photo = ImageTk.PhotoImage(Image.fromarray(img).resize(SHOW))
        panel.configure(image=photo)
        panel.image = photo  # referansı tut, yoksa görüntü kaybolur
        heat_btn.config(text="Orijinali göster" if state["show_heat"] else "Isı haritasını göster")

    def select_image() -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Görüntü", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tümü", "*.*")]
        )
        if not path:
            return
        try:
            label, conf, ranked = common.predict_path(model, cfg.class_names, path)
            with Image.open(path) as im:
                state["orig"] = np.asarray(im.convert("RGB").resize(SHOW))
            try:
                import gradcam

                _, state["heat"], _, _ = gradcam.explain(model, cfg.class_names, path)
            except Exception:  # ısı haritası başarısız olsa da tahmin gösterilir
                state["heat"] = None
        except Exception as e:
            messagebox.showerror("Görüntü işlenemedi", str(e))
            return
        state["show_heat"] = False
        lines = "\n".join(f"  {n}: %{p:.1f}" for n, p in ranked)
        result.config(text=f"Tahmin: {label} (%{conf:.1f})\n{lines}")
        refresh()

    def toggle_heat() -> None:
        if state["heat"] is None:
            messagebox.showinfo("Isı haritası", "Önce bir görüntü seç (ya da ısı haritası üretilemedi).")
            return
        state["show_heat"] = not state["show_heat"]
        refresh()

    Button(root, text="Görüntü seç", command=select_image).pack(pady=10)
    panel.pack()
    heat_btn = Button(root, text="Isı haritasını göster", command=toggle_heat)
    heat_btn.pack(pady=6)
    result.pack(pady=10)
    Label(root, text=DISCLAIMER, fg="gray").pack(side="bottom", pady=8)
    root.mainloop()


if __name__ == "__main__":
    main()
