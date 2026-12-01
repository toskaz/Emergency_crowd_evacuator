'''from colorsys import hsv_to_rgb
from enum import Enum

class Color(Enum):
    EMPTY = (232, 236, 241)
    WALL = (32, 34, 37)
    EVACUEE = (59, 130, 246)
    DRONE = (220, 20, 60)
    EXIT = (16, 185, 129)
    STAIRS = (245, 158, 11)
    DOOR = (160, 90, 210)
    TEMPORARY_WALL = (220, 85, 55)
    GRID = (218, 223, 230)
    NAVIGATION = (240, 150, 40)
    BACKGROUND = (22, 22, 22)
    TOPNAV_BG = (30, 30, 30)
    SIDEBAR_BG = (30, 30, 30)
    FLOORTABS_BG = (37, 37, 37)
    CARD_BG = (37, 37, 37)
    CARD_BORDER = (53, 53, 53)
    DIVIDER = (54, 54, 54)
    TEXT_MUTED = (163, 163, 163)
    TEXT_PRIMARY = (242, 242, 242)
    ACCENT_BLUE = (22, 101, 52)
    HEATMAP = (130, 45, 215)

def assignment_color(drone_id):
    if drone_id is None:
        return (135, 135, 135)
    hue = (0.58 + drone_id * 0.61803398875) % 1.0
    return tuple(round(channel * 255) for channel in hsv_to_rgb(hue, 0.75, 0.85))
'''
from colorsys import hsv_to_rgb
from enum import Enum

class Color(Enum):
    EMPTY = (230, 233, 238)        # Lekko przygaszone jasne tło mapy (mniej męczy oczy)
    WALL = (28, 30, 34)            # Ciemne ściany
    EVACUEE = (37, 99, 235)        # Wyraźny królewski błękit dla ewakuowanych
    SMART_EVACUEE = (126, 34, 206)
    DRONE = (245, 158, 11)         # Złoto-bursztynowy dla Guide Agent (zamiast czerwieni, żeby nie mylił się z zagrożeniem)
    EXIT = (0, 235, 23)            # Neonowa zieleń z ekranu startowego (#00EB17)
    STAIRS = (234, 179, 8)         # Ciepły żółto-pomarańczowy dla schodów
    DOOR = (160, 90, 210)
    TEMPORARY_WALL = (239, 68, 68) # Czerwień zarezerwowana dla przeszkód / zagrożeń
    GRID = (214, 219, 226)
    NAVIGATION = (0, 200, 25)      # Ścieżki nawigacji dopasowane do zieleni przewodniej
    BACKGROUND = (22, 24, 28)      # #16181C (identyczne jak ekran startowy)
    TOPNAV_BG = (22, 24, 28)       # #16181C
    SIDEBAR_BG = (26, 29, 34)      # Lekko oddzielony panel boczny
    FLOORTABS_BG = (30, 33, 38)    # #1E2126
    CARD_BG = (30, 33, 38)         # #1E2126
    CARD_BORDER = (48, 52, 60)
    DIVIDER = (45, 49, 56)
    TEXT_MUTED = (163, 168, 178)
    TEXT_PRIMARY = (242, 244, 247)
    ACCENT_BLUE = (0, 235, 23)     # Główny kolor wiodący UI -> Neon Exit Green (#00EB17)
    HEATMAP = (130, 45, 215)

def assignment_color(drone_id):
    if drone_id is None:
        return (135, 135, 135)
    hue = (0.58 + drone_id * 0.61803398875) % 1.0
    return tuple(round(channel * 255) for channel in hsv_to_rgb(hue, 0.75, 0.85))
