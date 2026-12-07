"""Tkinter arayüzü: python app.py   (önce train.py ile model eğitilmiş olmalı)"""
import tkinter as tk
from tkinter import Button, Label, filedialog, messagebox

from PIL import Image, ImageTk

import common

DISCLAIMER = "Eğitim amaçlı bir modeldir, tıbbi tanı yerine geçmez."


def main() -> None:
    root = tk.Tk()
    root.title("Lung Image Classifier")
    root.geometry("460x520")

    try:
        model, cfg = common.load_trained()
    except Exception as e:  # dosya yok, yapı uyuşmuyor vb.
        messagebox.showerror("Model yüklenemedi", str(e))
        root.destroy()
        return

    panel = Label(root)
    result = Label(root, text="Bir görüntü seç", font=("Arial", 12), justify="left")

    def select_image() -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Görüntü", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tümü", "*.*")]
        )
        if not path:
            return
        try:
            with Image.open(path) as img:
                photo = ImageTk.PhotoImage(img.convert("RGB").resize((250, 250)))
            label, conf, ranked = common.predict_path(model, cfg.class_names, path)
        except Exception as e:
            messagebox.showerror("Görüntü işlenemedi", str(e))
            return
        panel.configure(image=photo)
        panel.image = photo  # referansı tut, yoksa görüntü kaybolur
        lines = "\n".join(f"  {n}: %{p:.1f}" for n, p in ranked)
        result.config(text=f"Tahmin: {label} (%{conf:.1f})\n{lines}")

    Button(root, text="Görüntü seç", command=select_image).pack(pady=10)
    panel.pack()
    result.pack(pady=10)
    Label(root, text=DISCLAIMER, fg="gray").pack(side="bottom", pady=8)
    root.mainloop()


if __name__ == "__main__":
    main()
