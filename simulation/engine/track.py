import numpy as np
from PIL import Image
import os

class Track:
    def __init__(self, image_path, ppm=10):
        self.ppm = ppm

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Nie znaleziono pliku trasy: {image_path}")

        # Wczytanie obrazu i konwersja do skali szarości
        img = Image.open(image_path).convert('L')

        # Konwersja na macierz NumPy - robimy transpozycję, bo domyślne indeksowanie w np to [y, x]
        img_array = np.array(img).T

        self.grid_w, self.grid_h = img_array.shape

        self.width_m = self.grid_w / self.ppm
        self.height_m = self.grid_h / self.ppm

        self.grid = np.zeros_like(img_array, dtype=np.uint8)

        # Jasne piksele oznaczamy jako ściany (1)
        # Ciemne pozostają drogą (0)
        # W przyszłości należy poprawić to rozwiązanie
        self.grid[img_array >= 122] = 1

    def is_collision(self, corners):
        for x, y in corners:
            gx = int(x * self.ppm)
            gy = int(y * self.ppm)

            if gx<0 or gy<0 or gx>=self.grid_w or gy>=self.grid_h:
                return True

            if self.grid[gx, gy] == 1:
                return True

        return False