import io
import math
import time
import base64
import inspect
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import pandas as pd
import altair as alt
import pydeck as pdk
import matplotlib.pyplot as plt
import streamlit as st
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
import pystac_client
import planetary_computer

st.set_page_config(page_title="EcoSat AI — Геомониторинг", page_icon="🛰️", layout="wide")

def parse_version_tuple(v_str: str):
    nums = []
    for part in str(v_str).split(".")[:3]:
        dig = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(dig) if dig else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)

ST_SUPPORTS_STRETCH = parse_version_tuple(getattr(st, "__version__", "1.0.0")) >= (1, 50, 0)

def full_w(fn):
    try:
        params = inspect.signature(fn).parameters
        if ST_SUPPORTS_STRETCH and "width" in params:
            return {"width": "stretch"}
        if "use_container_width" in params:
            return {"use_container_width": True}
    except Exception:
        pass
    return {}

def get_stac_items(search_obj):
    if hasattr(search_obj, "item_collection"):
        return list(search_obj.item_collection())
    return list(search_obj.get_all_items())

css_rules = (
    "<style>"
    "@keyframes fadeInUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }"
    "@keyframes pulseGlow { 0% { box-shadow: 0 0 0 0 rgba(0,230,118,0.6); } 70% { box-shadow: 0 0 0 10px rgba(0,230,118,0); } 100% { box-shadow: 0 0 0 0 rgba(0,230,118,0); } }"
    "@keyframes gradientShift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }"
    ":root { color-scheme: dark !important; }"
    ".stApp, header[data-testid='stHeader'] { background: radial-gradient(circle at 15% 15%, rgb(13,25,35) 0%, rgb(9,12,18) 90%) !important; color: rgb(240,246,252) !important; }"
    "header[data-testid='stHeader'] button, header[data-testid='stHeader'] span, header[data-testid='stHeader'] svg { color: rgb(225,235,245) !important; fill: rgb(225,235,245) !important; }"
    "div[data-testid='stSidebarCollapsedControl'], div[data-testid='stExpandSidebarButton'] { width: auto !important; max-width: none !important; overflow: visible !important; z-index: 999999 !important; }"
    "div[data-testid='stSidebarCollapsedControl'] button, button[data-testid='stExpandSidebarButton'], div[data-testid='stExpandSidebarButton'] > button { width: auto !important; min-width: max-content !important; height: 40px !important; padding: 0 14px !important; border-radius: 12px !important; background: linear-gradient(90deg, rgba(0,230,118,0.22), rgba(0,176,255,0.22)) !important; border: 1.5px solid rgba(0,230,118,0.8) !important; box-shadow: 0 0 14px rgba(0,230,118,0.28) !important; display: inline-flex !important; align-items: center !important; gap: 6px !important; }"
    "div[data-testid='stSidebarCollapsedControl'] button::after, button[data-testid='stExpandSidebarButton']::after, div[data-testid='stExpandSidebarButton'] > button::after { content: 'Центр управления' !important; color: rgb(235,255,245) !important; font-size: 0.90rem !important; font-weight: 800 !important; white-space: nowrap !important; letter-spacing: 0.2px !important; }"
    "section[data-testid='stSidebar'] { background-color: rgb(14,18,26) !important; border-right: 1px solid rgba(255,255,255,0.08) !important; min-width: 320px !important; }"
    "@media (max-width: 640px) { section[data-testid='stSidebar'] { min-width: 86vw !important; } }"
    "section[data-testid='stSidebar'] * { color: rgb(230,237,243) !important; }"
    "section[data-testid='stSidebar'] div[data-testid='stSelectbox'] { margin-bottom: 10px !important; }"
    "section[data-testid='stSidebar'] div[data-testid='stSelectbox'] div[data-testid='stWidgetLabel'] p { font-size: 1.08rem !important; font-weight: 800 !important; color: rgb(0,230,118) !important; margin-bottom: 6px !important; }"
    "section[data-testid='stSidebar'] div[data-testid='stSelectbox'] div[data-baseweb='select'] > div { min-height: 56px !important; padding: 8px 12px !important; border-radius: 13px !important; border: 1.5px solid rgba(0,230,118,0.42) !important; background-color: rgb(22,30,42) !important; }"
    "section[data-testid='stSidebar'] div[data-testid='stSelectbox'] div[data-baseweb='select'] span, section[data-testid='stSidebar'] div[data-testid='stSelectbox'] div[data-baseweb='select'] div { font-size: 1.02rem !important; font-weight: 600 !important; line-height: 1.35 !important; white-space: normal !important; }"
    "div[data-baseweb='select'] > div, input, textarea { background-color: rgb(22,28,38) !important; border-color: rgba(255,255,255,0.15) !important; color: white !important; }"
    "div[data-baseweb='popover'], div[data-baseweb='popover'] > div, div[data-baseweb='menu'], ul[data-testid='stMainMenuList'], div[data-testid='stMainMenuPopover'], ul[role='listbox'], ul[role='menu'] { background-color: rgb(18,24,34) !important; color: rgb(235,242,250) !important; border-color: rgba(0,230,118,0.28) !important; }"
    "div[data-baseweb='popover'] *, ul[data-testid='stMainMenuList'] *, div[data-testid='stMainMenuPopover'] *, ul[role='listbox'] *, ul[role='menu'] * { color: rgb(235,242,250) !important; }"
    "div[data-testid='stMainMenuPopover'] button, div[data-baseweb='popover'] button { background-color: rgb(26,34,48) !important; color: rgb(235,242,250) !important; border-color: rgba(255,255,255,0.14) !important; }"
    "ul[role='listbox'] li { padding: 11px 14px !important; font-size: 0.98rem !important; line-height: 1.35 !important; }"
    "ul[role='listbox'] li:hover, ul[role='menu'] li:hover, ul[data-testid='stMainMenuList'] li:hover, div[data-baseweb='menu'] li:hover { background-color: rgba(0,230,118,0.18) !important; }"
    "div[data-testid='stExpander'] { background-color: rgba(20,27,38,0.85) !important; border: 1px solid rgba(255,255,255,0.12) !important; border-radius: 12px !important; margin-bottom: 8px !important; }"
    "div[data-testid='stExpander'] summary, div[data-testid='stExpander'] summary * { color: rgb(235,242,250) !important; font-weight: 700 !important; }"
    "div[data-testid='stAlert'] { background-color: rgba(22,30,44,0.92) !important; color: rgb(235,242,250) !important; border: 1px solid rgba(0,176,255,0.35) !important; border-radius: 12px !important; }"
    "div[data-testid='stAlert'] * { color: rgb(235,242,250) !important; }"
    "div[data-testid='stCaptionContainer'] * { color: rgb(165,180,200) !important; }"
    "div[data-testid='stWidgetLabel'] p, div[data-testid='stWidgetLabel'] label, div[data-testid='stCheckbox'] label p, div[role='radiogroup'] label, div[role='radiogroup'] p { color: rgb(225,235,245) !important; }"
    "div[data-testid='stNumberInput'] button { background-color: rgb(28,36,50) !important; color: rgb(235,242,250) !important; border-color: rgba(255,255,255,0.12) !important; }"
    "hr { margin: 0.5rem 0 0.7rem 0 !important; border-color: rgba(255,255,255,0.10) !important; }"
    ".nav-bar-title { color: rgb(0,230,118); font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; margin-top: 6px; margin-bottom: 2px; }"
    ".slim-sep { height: 1px; background: linear-gradient(90deg, rgba(0,230,118,0.35), rgba(0,176,255,0.18), rgba(255,255,255,0.04)); margin: -8px 0 4px 0; }"
    "button[data-baseweb='tab'] p { color: rgb(180,195,210) !important; font-weight: 600 !important; }"
    "button[data-baseweb='tab'][aria-selected='true'] p { color: rgb(0,230,118) !important; }"
    ".hero-box { background: linear-gradient(135deg, rgba(0,230,118,0.12), rgba(0,176,255,0.08)); border: 1px solid rgba(0,230,118,0.28); border-radius: 18px; padding: 18px 24px; margin-bottom: 14px; animation: fadeInUp 0.5s ease-out; backdrop-filter: blur(12px); }"
    ".hero-title { font-size: 2.15rem; font-weight: 900; background: linear-gradient(270deg, rgb(0,230,118), rgb(29,233,182), rgb(0,176,255), rgb(0,230,118)); background-size: 300% 300%; -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: gradientShift 6s ease infinite; margin: 0; line-height: 1.15; }"
    ".hero-sub { color: rgb(180,195,215); font-size: 0.98rem; margin-top: 6px; }"
    ".glass-card { background: rgba(22,28,38,0.82); border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 18px; transition: all 0.3s ease; animation: fadeInUp 0.6s ease-out; backdrop-filter: blur(10px); color: rgb(240,246,252); }"
    ".glass-card:hover { transform: translateY(-4px); border-color: rgba(0,230,118,0.5); box-shadow: 0 10px 24px rgba(0,230,118,0.15); }"
    ".db-banner { background: rgba(0,176,255,0.1); border-left: 4px solid rgb(0,176,255); padding: 12px 16px; border-radius: 8px; font-size: 0.92rem; color: rgb(210,230,245); margin-bottom: 14px; }"
    ".alert-banner { background: rgba(255,82,82,0.12); border-left: 4px solid rgb(255,82,82); padding: 12px 16px; border-radius: 8px; font-size: 0.92rem; color: rgb(255,215,215); margin-bottom: 14px; }"
    ".metric-title { color: rgb(145,160,180); font-size: 0.80rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }"
    ".metric-val { font-size: 1.9rem; font-weight: 800; color: rgb(245,250,255); }"
    ".metric-delta { font-size: 0.86rem; font-weight: 600; margin-top: 6px; }"
    "div[data-testid='stButton'], div[data-testid='stDownloadButton'], .stButton, .stDownloadButton { width: 100% !important; }"
    "div[data-testid='stButton'] > button, div[data-testid='stDownloadButton'] > button, .stButton>button, .stDownloadButton>button { width: 100% !important; border-radius: 12px; height: 3.1em; font-weight: 800; font-size: 1.0rem; background: linear-gradient(90deg, rgb(0,200,83), rgb(0,176,255)) !important; color: white !important; border: none !important; transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(0,200,83,0.25); }"
    "div[data-testid='stButton'] > button[kind='primary'], div[data-testid='stButton'] > button[data-testid='stBaseButton-primary'] { min-height: 4.5em !important; height: auto !important; padding: 0.95rem 1.25rem !important; font-size: 1.24rem !important; font-weight: 900 !important; letter-spacing: 0.3px !important; border-radius: 16px !important; box-shadow: 0 6px 26px rgba(0,230,118,0.42) !important; }"
    "div[data-testid='stButton'] > button:hover, div[data-testid='stDownloadButton'] > button:hover, .stButton>button:hover, .stDownloadButton>button:hover { transform: translateY(-2px) scale(1.01); box-shadow: 0 8px 25px rgba(0,230,118,0.45); color: white !important; }"
    "div[data-testid='stLinkButton'], .stLinkButton { width: 100% !important; }"
    "div[data-testid='stLinkButton'] > a, .stLinkButton>a { width: 100% !important; min-height: 3.1em; display: inline-flex; align-items: center; justify-content: center; border-radius: 12px; font-weight: 700; background: rgba(0,176,255,0.14) !important; color: rgb(180,235,255) !important; border: 1px solid rgba(0,176,255,0.45) !important; transition: all 0.25s ease; }"
    "div[data-testid='stLinkButton'] > a:hover, .stLinkButton>a:hover { background: rgba(0,176,255,0.28) !important; color: white !important; border-color: rgb(0,230,118) !important; }"
    ".progress-track { width: 100%; height: 12px; background: rgba(255,255,255,0.08); border-radius: 10px; overflow: hidden; margin: 8px 0 14px 0; }"
    ".progress-fill { height: 100%; border-radius: 10px; background: linear-gradient(90deg, rgb(0,176,255), rgb(0,230,118)); transition: width 0.8s ease-in-out; }"
    "</style>"
)
st.markdown(css_rules, unsafe_allow_html=True)

REGIONS = {
    "Парк Сокольники (Москва)": [37.6400, 55.7800, 37.7100, 55.8300],
    "Национальный парк Лосиный Остров": [37.7200, 55.8200, 37.8200, 55.8800],
    "Битцевский лесопарк": [37.5300, 55.5900, 37.5900, 55.6500],
    "Измайловский лесопарк": [37.7500, 55.7600, 37.8300, 55.8000],
    "Серебряный Бор": [37.4100, 55.7700, 37.4600, 55.7900],
    "🎯 Свободный выбор (Интерактивная карта мира)": None
}

JUMP_CUSTOM_LABEL = "— Текущая позиция на карте —"

WORLD_JUMPS = {
    "Москва (Центр и парк Зарядье)": (37.6285, 55.7510),
    "Санкт-Петербург (Центр, Летний сад и Петропавловская крепость)": (30.3250, 59.9450),
    "Санкт-Петербург (Елагин остров и ЦПКиО)": (30.2680, 59.9785),
    "Сочи (Центр и Дендрарий)": (39.7420, 43.5710),
    "Озеро Байкал (Листвянка и Прибайкальский нацпарк)": (104.8650, 51.8550),
    "Красноярск (Центр и остров Татышев)": (92.9300, 56.0120),
    "Казань (Центр и парк Горького)": (49.1460, 55.7960),
    "Екатеринбург (Центр и Харитоновский сад)": (60.6120, 56.8450),
    "Новосибирск (Центр и Заельцовский парк)": (82.8950, 55.0550),
    "Владивосток (Центр и бухта Золотой Рог)": (131.8950, 43.1150),
    "Южная Америка (Тропики Амазонии, Манаус)": (-60.0200, -3.1100)
}

DATABASES = {
    "Landsat 8/9 C2-L2 (NASA/USGS • 30 м/пикс — Стабильный спектр + маска QA)": "landsat",
    "Sentinel-2 L2A (ESA • 10 м/пикс — Максимальная детализация + маска SCL)": "sentinel",
    "Гармонизированный мульти-композит (Усреднение пролётов • Без теней)": "composite"
}

MAP_BASEMAPS = [
    "🌑 Тёмная схема",
    "🛰️ Спутник (Esri)",
    "🌍 Спутник + подписи (Google)"
]

RESULT_TABS = [
    "🗺️ Мультиспектральный радар",
    "🌐 3D-Голограмма и Углерод",
    "📊 Телеметрия и Очаги",
    "📈 Многолетний тренд",
    "🧠 ИИ-Аудит и Экспорт"
]

DARK_CARTO_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"

def deg2tile(lat_deg: float, lon_deg: float, zoom: int):
    lat_clamped = max(-85.0511, min(85.0511, float(lat_deg)))
    lat_rad = math.radians(lat_clamped)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    max_t = int(n) - 1
    return max(0, min(max_t, xtile)), max(0, min(max_t, ytile))

def tile2deg(xtile: int, ytile: int, zoom: int):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    return math.degrees(lat_rad), lon_deg

def download_tile_img(url: str):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=7) as resp:
                raw = resp.read()
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            if attempt == 0:
                time.sleep(0.15)
    return None

def fetch_sat_bitmap(bounds_tuple: tuple, mode_name: str, max_tiles: int = 36):
    if mode_name == "🌑 Тёмная схема":
        return None, None
    cache_dict = st.session_state.setdefault("sat_bitmap_cache", {})
    cache_key = (bounds_tuple, mode_name, max_tiles)
    if cache_key in cache_dict:
        return cache_dict[cache_key]
    min_lon, min_lat, max_lon, max_lat = bounds_tuple
    best_z = 4
    for z in range(4, 17):
        tx0, ty0 = deg2tile(max_lat, min_lon, z)
        tx1, ty1 = deg2tile(min_lat, max_lon, z)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= max_tiles:
            best_z = z
        else:
            break
    tx0, ty0 = deg2tile(max_lat, min_lon, best_z)
    tx1, ty1 = deg2tile(min_lat, max_lon, best_z)
    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    tasks = []
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if mode_name == "🛰️ Спутник (Esri)":
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{best_z}/{ty}/{tx}"
            else:
                srv = (tx + ty) % 4
                url = f"https://mt{srv}.google.com/vt/lyrs=y&hl=ru&x={tx}&y={ty}&z={best_z}"
            tasks.append((tx - tx0, ty - ty0, url))
    canvas = Image.new("RGB", (nx * 256, ny * 256), (14, 18, 26))
    ok_count = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        imgs = list(pool.map(lambda item: download_tile_img(item[2]), tasks))
    for (gx, gy, _), tile_im in zip(tasks, imgs):
        if tile_im is not None:
            canvas.paste(tile_im, (gx * 256, gy * 256))
            ok_count += 1
    if ok_count == 0:
        return None, None
    max_side = 1400
    cw, ch = canvas.size
    if max(cw, ch) > max_side:
        ratio = max_side / float(max(cw, ch))
        canvas = canvas.resize((max(1, int(cw * ratio)), max(1, int(ch * ratio))), Image.BILINEAR)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=84)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    n_lat, w_lon = tile2deg(tx0, ty0, best_z)
    s_lat, e_lon = tile2deg(tx1 + 1, ty1 + 1, best_z)
    result_pair = (f"data:image/jpeg;base64,{b64}", [w_lon, s_lat, e_lon, n_lat])
    if len(cache_dict) >= 16:
        first_k = next(iter(cache_dict))
        cache_dict.pop(first_k, None)
    cache_dict[cache_key] = result_pair
    return result_pair

def make_bitmap_layer(layer_id: str, img_uri: str, bounds_list: list, opacity_val: float):
    prefix_ok = '"' + img_uri[:24]
    try:
        from pydeck.types import String as PdkString
        img_val = PdkString(img_uri)
        lyr = pdk.Layer(
            "BitmapLayer",
            id=layer_id,
            data=None,
            image=img_val,
            bounds=bounds_list,
            opacity=opacity_val,
            pickable=False
        )
        js = lyr.to_json()
        if "@@=data:" not in js and prefix_ok in js:
            return lyr
    except Exception:
        pass
    try:
        lyr = pdk.Layer(
            "BitmapLayer",
            id=layer_id,
            data=None,
            bounds=bounds_list,
            opacity=opacity_val,
            pickable=False
        )
        lyr.__dict__["image"] = img_uri
        js = lyr.to_json()
        if "@@=data:" not in js and prefix_ok in js:
            return lyr
    except Exception:
        pass
    return None

def make_yandex_sat_url(bbox_coords):
    b0, b1, b2, b3 = bbox_coords
    c_lon = (b0 + b2) / 2.0
    c_lat = (b1 + b3) / 2.0
    span_km = max(1.0, abs(b3 - b1) * 111.32)
    z_val = int(max(9, min(15, round(15.2 - np.log2(span_km)))))
    return f"https://yandex.ru/maps/?ll={c_lon:.5f},{c_lat:.5f}&pt={c_lon:.5f},{c_lat:.5f},pm2blm&z={z_val}&l=sat,skl"

def make_yandex_point_url(lon: float, lat: float, zoom_val: int = 16):
    return f"https://yandex.ru/maps/?ll={lon:.5f},{lat:.5f}&pt={lon:.5f},{lat:.5f},pm2rdm&z={zoom_val}&l=sat,skl"

def calc_bbox_area_ha(bbox_coords):
    b0, b1, b2, b3 = bbox_coords
    mean_lat = (b1 + b3) / 2.0
    height_km = abs(b3 - b1) * 111.32
    width_km = abs(b2 - b0) * 111.32 * max(0.1, float(np.cos(np.radians(mean_lat))))
    return max(0.5, width_km * height_km * 100.0)

def calc_box_from_center(lon, lat, size_km):
    d_lat = (size_km / 111.32) / 2.0
    cos_lat = max(0.2, float(np.cos(np.radians(lat))))
    d_lon = (size_km / (111.32 * cos_lat)) / 2.0
    return [lon - d_lon, lat - d_lat, lon + d_lon, lat + d_lat]

def apply_bbox_now(coords, reset_jump: bool = False):
    b0 = round(float(coords[0]), 4)
    b1 = round(float(coords[1]), 4)
    b2 = round(float(coords[2]), 4)
    b3 = round(float(coords[3]), 4)
    if b0 > b2:
        b0, b2 = b2, b0
    if b1 > b3:
        b1, b3 = b3, b1
    st.session_state["b_min_lon"] = b0
    st.session_state["b_min_lat"] = b1
    st.session_state["b_max_lon"] = b2
    st.session_state["b_max_lat"] = b3
    if reset_jump:
        st.session_state["last_jump"] = JUMP_CUSTOM_LABEL
    st.session_state["map_rev"] = st.session_state.get("map_rev", 0) + 1

def bump_map_rev():
    st.session_state["map_rev"] = st.session_state.get("map_rev", 0) + 1

if "b_min_lon" not in st.session_state:
    apply_bbox_now(REGIONS["Парк Сокольники (Москва)"])
if "last_region" not in st.session_state:
    st.session_state["last_region"] = "Парк Сокольники (Москва)"
if "last_jump" not in st.session_state:
    st.session_state["last_jump"] = JUMP_CUSTOM_LABEL
if "box_km_val" not in st.session_state:
    st.session_state["box_km_val"] = 4.5
if "map_rev" not in st.session_state:
    st.session_state["map_rev"] = 0
if "saved_basemap" not in st.session_state:
    st.session_state["saved_basemap"] = "🛰️ Спутник (Esri)"
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = RESULT_TABS[0]
if "saved_radar_layer" not in st.session_state:
    st.session_state["saved_radar_layer"] = "Контур плотного леса (NDVI)"

with st.sidebar:
    st.markdown("<h3>🛰️ Центр управления</h3>", unsafe_allow_html=True)

    region_name = st.selectbox("📍 Сектор сканирования:", list(REGIONS.keys()))
    if region_name != st.session_state["last_region"]:
        st.session_state["last_region"] = region_name
        if REGIONS[region_name] is not None:
            apply_bbox_now(REGIONS[region_name], reset_jump=True)
        else:
            st.session_state["last_jump"] = JUMP_CUSTOM_LABEL
            bump_map_rev()

    if REGIONS[region_name] is not None:
        st.caption(f"Гео-квадрат: `{REGIONS[region_name]}`")
    else:
        st.caption("Режим: `Ручной выбор на карте мира`")

    db_label = st.selectbox("🗄️ База спутниковых снимков:", list(DATABASES.keys()))
    db_code = DATABASES[db_label]

    st.divider()
    with st.expander("📅 Срезы годов", expanded=False):
        year_1 = st.slider("📅 Базовый срез (Год):", 2017, 2025, 2020)
        year_2 = st.slider("📅 Целевой срез (Год):", 2018, 2026, 2025)

    with st.expander("⚙️ Калибровка сенсора", expanded=False):
        cloud_max = st.slider("Целевой порог облачности (%):", 5, 50, 15, 5)
        ndvi_cutoff = st.slider("Порог плотной биомассы (NDVI):", 0.20, 0.60, 0.35, 0.05)
        diff_cutoff = st.slider("Порог детекции вырубок (Δ NDVI):", 0.05, 0.25, 0.12, 0.01)
        stabilize_spec = st.checkbox("⚖️ Межгодовая стабилизация спектра", value=True)
        neural_sim = st.checkbox("⚡ Автономное нейро-моделирование", value=False)

st.markdown(
    "<div class='hero-box'>"
    "<h1 class='hero-title'>🌿 EcoSat AI</h1>"
    "<div class='hero-sub'>Спутниковый мониторинг зелёных зон и оценка углеродного баланса</div>"
    "</div>",
    unsafe_allow_html=True
)

scan_slot = st.container()

if REGIONS[region_name] is None:
    st.markdown("<h4 style='margin-top:8px;margin-bottom:4px;color:rgb(0,230,118);'>🗺️ Глобальная интерактивная карта захвата сектора</h4>", unsafe_allow_html=True)
    bm_idx = MAP_BASEMAPS.index(st.session_state["saved_basemap"]) if st.session_state["saved_basemap"] in MAP_BASEMAPS else 0
    basemap_mode = st.radio(
        "Подложка интерактивной карты:",
        MAP_BASEMAPS,
        index=bm_idx,
        horizontal=True
    )
    if basemap_mode != st.session_state["saved_basemap"]:
        st.session_state["saved_basemap"] = basemap_mode
        bump_map_rev()
        st.rerun()
    rev = st.session_state["map_rev"]
    col_map, col_coords = st.columns([1.65, 1])

    with col_map:
        b0, b1, b2, b3 = st.session_state["b_min_lon"], st.session_state["b_min_lat"], st.session_state["b_max_lon"], st.session_state["b_max_lat"]
        c_lon = (b0 + b2) / 2.0
        c_lat = (b1 + b3) / 2.0

        box_km_cur = float(st.session_state["box_km_val"])
        cos_c = max(0.2, float(np.cos(np.radians(c_lat))))
        zoom_lvl = max(7.4, min(11.8, 12.1 - np.log2(max(1.5, box_km_cur))))
        deg_per_px = 360.0 / (512.0 * (2.0 ** zoom_lvl))
        vis_half_lon = deg_per_px * 440.0
        vis_half_lat = deg_per_px * cos_c * 220.0
        lon_span = max((b2 - b0) * 1.4, vis_half_lon * 1.15)
        lat_span = max((b3 - b1) * 1.3, vis_half_lat * 1.15)

        g_lons, g_lats = np.meshgrid(
            np.linspace(c_lon - lon_span, c_lon + lon_span, 29),
            np.linspace(c_lat - lat_span, c_lat + lat_span, 21)
        )
        grid_df = pd.DataFrame({"lon": np.round(g_lons.ravel(), 4), "lat": np.round(g_lats.ravel(), 4)})

        poly_coords = [[[b0, b1], [b2, b1], [b2, b3], [b0, b3], [b0, b1]]]
        poly_df = pd.DataFrame({"polygon": poly_coords})

        is_sat = basemap_mode != "🌑 Тёмная схема"
        dot_rgba = [0, 220, 255, 95] if is_sat else [0, 176, 255, 65]
        box_fill_rgba = [0, 230, 118, 35] if is_sat else [0, 230, 118, 65]

        layer_grid = pdk.Layer(
            "ScatterplotLayer",
            id=f"sector_grid_{rev}",
            data=grid_df,
            get_position="[lon, lat]",
            get_radius=max(120, int(lat_span * 2400)),
            radius_min_pixels=5,
            radius_max_pixels=11,
            get_fill_color=dot_rgba,
            pickable=True,
            auto_highlight=True,
            highlight_color=[0, 230, 118, 240]
        )
        layer_box = pdk.Layer(
            "PolygonLayer",
            id=f"active_box_{rev}",
            data=poly_df,
            get_polygon="polygon",
            get_fill_color=box_fill_rgba,
            get_line_color=[0, 230, 118, 255],
            get_line_width=65,
            line_width_min_pixels=3,
            pickable=False
        )
        view_state = pdk.ViewState(longitude=c_lon, latitude=c_lat, zoom=float(zoom_lvl), pitch=0)
        sat_2d_req = (
            max(-179.5, round(c_lon - lon_span * 1.2, 3)),
            max(-82.0, round(c_lat - lat_span * 1.2, 3)),
            min(179.5, round(c_lon + lon_span * 1.2, 3)),
            min(82.0, round(c_lat + lat_span * 1.2, 3))
        )
        sat_uri_2d, sat_bounds_2d = fetch_sat_bitmap(sat_2d_req, basemap_mode, 36)
        layers_2d = []
        bm_2d_ok = False
        if sat_uri_2d is not None and sat_bounds_2d is not None:
            bm_layer_2d = make_bitmap_layer(f"sat_bg_2d_{rev}", sat_uri_2d, sat_bounds_2d, 0.98)
            if bm_layer_2d is not None:
                layers_2d.append(bm_layer_2d)
                bm_2d_ok = True
        layers_2d.extend([layer_grid, layer_box])
        deck = pdk.Deck(
            layers=layers_2d,
            initial_view_state=view_state,
            map_style=DARK_CARTO_STYLE,
            tooltip={"text": "Кликните, чтобы переместить квадрат сюда: {lat}, {lon}"}
        )

        map_widget_key = f"world_map_widget_{rev}"
        pdk_w = full_w(st.pydeck_chart)
        try:
            event = st.pydeck_chart(deck, key=map_widget_key, on_select="rerun", selection_mode="single-object", height=360, **pdk_w)
            if event and hasattr(event, "selection") and event.selection:
                objs = event.selection.get("objects", {})
                for obj_list in objs.values():
                    if obj_list and "lon" in obj_list[0] and "lat" in obj_list[0]:
                        k_lon, k_lat = float(obj_list[0]["lon"]), float(obj_list[0]["lat"])
                        if abs(k_lon - c_lon) > 1e-4 or abs(k_lat - c_lat) > 1e-4:
                            apply_bbox_now(calc_box_from_center(k_lon, k_lat, box_km_cur), reset_jump=True)
                            st.rerun()
        except TypeError:
            st.pydeck_chart(deck, key=map_widget_key, height=360, **pdk_w)
        if is_sat and not bm_2d_ok:
            st.caption("⚠️ Выбранный спутник недоступен в текущей сети — показана резервная тёмная схема.")

        nav1, nav2, nav3, nav4 = st.columns(4)
        btn_w = full_w(st.button)
        shift_lon = max(0.015, (b2 - b0) * 0.65)
        shift_lat = max(0.010, (b3 - b1) * 0.65)
        if nav1.button("⬅️ На запад", **btn_w):
            apply_bbox_now([b0 - shift_lon, b1, b2 - shift_lon, b3], reset_jump=True)
            st.rerun()
        if nav2.button("⬆️ На север", **btn_w):
            apply_bbox_now([b0, b1 + shift_lat, b2, b3 + shift_lat], reset_jump=True)
            st.rerun()
        if nav3.button("⬇️ На юг", **btn_w):
            apply_bbox_now([b0, b1 - shift_lat, b2, b3 - shift_lat], reset_jump=True)
            st.rerun()
        if nav4.button("➡️ На восток", **btn_w):
            apply_bbox_now([b0 + shift_lon, b1, b2 + shift_lon, b3], reset_jump=True)
            st.rerun()

    with col_coords:
        jump_options = [JUMP_CUSTOM_LABEL] + list(WORLD_JUMPS.keys())
        jump_idx = jump_options.index(st.session_state["last_jump"]) if st.session_state["last_jump"] in jump_options else 0
        jump_place = st.selectbox("🌍 Быстрый перелёт в любой регион России и мира:", jump_options, index=jump_idx, key=f"sel_jump_{rev}")
        if jump_place != st.session_state["last_jump"] and jump_place in WORLD_JUMPS:
            st.session_state["last_jump"] = jump_place
            j_lon, j_lat = WORLD_JUMPS[jump_place]
            apply_bbox_now(calc_box_from_center(j_lon, j_lat, box_km_cur), reset_jump=False)
            st.rerun()

        new_km = st.slider("📏 Размер стороны квадрата захвата (км):", 1.5, 25.0, box_km_cur, 0.5, key=f"sl_km_{rev}")
        if abs(new_km - box_km_cur) > 1e-3:
            st.session_state["box_km_val"] = float(new_km)
            apply_bbox_now(calc_box_from_center(c_lon, c_lat, float(new_km)), reset_jump=False)
            st.rerun()

        st.markdown("<b>🎯 Точные координаты углов сектора:</b>", unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        in_b0 = mc1.number_input("Мин. долгота (З)", value=float(b0), step=0.01, format="%.4f", key=f"ni_b0_{rev}")
        in_b1 = mc2.number_input("Мин. широта (Ю)", value=float(b1), step=0.01, format="%.4f", key=f"ni_b1_{rev}")
        in_b2 = mc1.number_input("Макс. долгота (В)", value=float(b2), step=0.01, format="%.4f", key=f"ni_b2_{rev}")
        in_b3 = mc2.number_input("Макс. широта (С)", value=float(b3), step=0.01, format="%.4f", key=f"ni_b3_{rev}")
        if abs(in_b0 - b0) > 1e-5 or abs(in_b1 - b1) > 1e-5 or abs(in_b2 - b2) > 1e-5 or abs(in_b3 - b3) > 1e-5:
            apply_bbox_now([in_b0, in_b1, in_b2, in_b3], reset_jump=True)
            st.rerun()

        cur_box_list = [b0, b1, b2, b3]
        cur_area_preview = calc_bbox_area_ha(cur_box_list)
        st.caption(f"Площадь выбранного сектора: ~{cur_area_preview:.0f} га. Кликните по синей точке на карте или сдвиньте квадрат кнопками.")
        st.link_button("🛰️ Открыть этот квадрат в Яндекс.Картах (Спутник)", make_yandex_sat_url(cur_box_list), **full_w(st.link_button))

    st.markdown("<div class='slim-sep'></div>", unsafe_allow_html=True)

if REGIONS[region_name] is not None:
    active_bbox = list(REGIONS[region_name])
else:
    active_bbox = [
        min(float(st.session_state["b_min_lon"]), float(st.session_state["b_max_lon"])),
        min(float(st.session_state["b_min_lat"]), float(st.session_state["b_max_lat"])),
        max(float(st.session_state["b_min_lon"]), float(st.session_state["b_max_lon"])),
        max(float(st.session_state["b_min_lat"]), float(st.session_state["b_max_lat"]))
    ]

def safe_norm_diff(a: np.ndarray, b: np.ndarray):
    np.seterr(divide="ignore", invalid="ignore")
    denom = a + b
    out = np.where(denom == 0, 0.0, (a - b) / denom)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)

def smooth_surface_2d(z: np.ndarray, passes: int = 2):
    out = z.astype(np.float32).copy()
    for _ in range(passes):
        p = np.pad(out, 1, mode="edge")
        out = (
            p[1:-1, 1:-1] * 4.0
            + (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 2.0
            + (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        ) / 16.0
    return out

def synthesize_bundle(year: int, label: str, clouds: int, db_type: str, bbox_coords: tuple):
    dim = 150 if db_type == "landsat" else 300
    coord_hash = int(abs(sum(bbox_coords)) * 1000)
    seed = sum(ord(ch) for ch in label) + coord_hash
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.linspace(-3, 3, dim), np.linspace(-3, 3, dim))

    water_zone = np.exp(-6.5 * ((xx + 1.5)**2 + (yy + 1.3)**2)) > 0.45
    base_ndvi = np.clip(np.exp(-0.2 * (xx**2 + yy**2)) * 0.76 + 0.12 * np.sin(3.0 * xx) * np.cos(3.0 * yy) + rng.normal(0, 0.025, (dim, dim)) - 0.05, -0.2, 0.88)

    rng_y = np.random.default_rng(seed + year + clouds)
    scale = 0.55 if db_type in ("landsat", "composite") else 0.90
    delta_t = max(0, year - 2020)
    loss_1 = -0.26 * scale * min(1.3, delta_t * 0.25) * np.exp(-5.0 * ((xx - 0.75)**2 + (yy + 0.55)**2))
    loss_2 = -0.20 * scale * min(1.2, delta_t * 0.22) * np.exp(-7.5 * ((xx + 0.35)**2 + (yy - 1.15)**2))
    gain = 0.18 * scale * min(1.2, delta_t * 0.22) * np.exp(-4.2 * ((xx + 1.05)**2 + (yy - 0.65)**2))
    cloud_haze = (clouds - 15) * 0.0010

    ndvi = np.clip(base_ndvi - delta_t * 0.002 * scale + loss_1 + loss_2 + gain - cloud_haze + rng_y.normal(0, 0.015, (dim, dim)), -0.25, 0.90)
    ndvi = np.where(water_zone, -0.18 + rng_y.normal(0, 0.02, (dim, dim)), ndvi).astype(np.float32)

    ndmi = np.clip(ndvi * 0.62 - 0.08 + loss_1 * 0.9 + rng_y.normal(0, 0.02, (dim, dim)), -0.5, 0.75)
    ndmi = np.where(water_zone, 0.42 + rng_y.normal(0, 0.02, (dim, dim)), ndmi).astype(np.float32)

    ndwi = np.clip(-ndvi * 0.65 + 0.05 + rng_y.normal(0, 0.02, (dim, dim)), -0.7, 0.8)
    ndwi = np.where(water_zone, 0.48 + rng_y.normal(0, 0.03, (dim, dim)), ndwi).astype(np.float32)

    tag = "Landsat-8/9 C2" if db_type == "landsat" else ("Multi-Composite" if db_type == "composite" else "Sentinel-2 L2A")
    info = f"{year}-07-{min(28, 10 + clouds // 3):02d} • {tag} [Симуляция, Обл: {clouds}%]"
    return {"ndvi": ndvi, "ndmi": ndmi, "ndwi": ndwi, "info": info, "is_sim": True}

def read_band(href: str, bbox_coords: tuple, shape: tuple):
    with rasterio.open(href) as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox_coords)
        s_left, s_bottom, s_right, s_top = src.bounds
        inter_l = max(left, s_left)
        inter_b = max(bottom, s_bottom)
        inter_r = min(right, s_right)
        inter_t = min(top, s_top)
        if inter_l >= inter_r or inter_b >= inter_t:
            return None
        box_area = max(1e-6, (right - left) * (top - bottom))
        inter_area = (inter_r - inter_l) * (inter_t - inter_b)
        if (inter_area / box_area) < 0.75:
            return None
        win = from_bounds(left, bottom, right, top, src.transform)
        arr = src.read(1, window=win, out_shape=shape, boundless=True, fill_value=0, resampling=Resampling.bilinear).astype(np.float32)
        if np.count_nonzero(arr) < (arr.size * 0.80):
            return None
        return arr

def read_bands_parallel(href_map: dict, bbox_coords: tuple, shape: tuple):
    keys = list(href_map.keys())
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        results = list(pool.map(lambda k: read_band(href_map[k], bbox_coords, shape) if href_map[k] else None, keys))
    return dict(zip(keys, results))

def read_scl_clear_ratio(sc, bbox_coords: tuple, shape: tuple):
    if "SCL" not in sc.assets:
        return None
    try:
        with rasterio.open(sc.assets["SCL"].href) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox_coords)
            win = from_bounds(left, bottom, right, top, src.transform)
            scl = src.read(1, window=win, out_shape=shape, boundless=True, fill_value=0, resampling=Resampling.nearest)
            bad_mask = np.isin(scl, [0, 1, 3, 8, 9, 10])
            return float(1.0 - np.mean(bad_mask))
    except Exception:
        return None

def read_landsat_clear_ratio(sc, bbox_coords: tuple, shape: tuple):
    qa_key = "qa_pixel" if "qa_pixel" in sc.assets else ("QA_PIXEL" if "QA_PIXEL" in sc.assets else None)
    if qa_key is None:
        return None
    try:
        with rasterio.open(sc.assets[qa_key].href) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox_coords)
            win = from_bounds(left, bottom, right, top, src.transform)
            qa = src.read(1, window=win, out_shape=shape, boundless=True, fill_value=1, resampling=Resampling.nearest).astype(np.uint16)
            bad_mask = (qa & np.uint16(31)) != 0
            return float(1.0 - np.mean(bad_mask))
    except Exception:
        return None

def scene_cover_ratio(scene, bbox_coords: tuple):
    if not scene.bbox or len(scene.bbox) < 4:
        return 1.0
    s0, s1, s2, s3 = scene.bbox
    b0, b1, b2, b3 = bbox_coords
    ov_x = max(0.0, min(s2, b2) - max(s0, b0))
    ov_y = max(0.0, min(s3, b3) - max(s1, b1))
    box_area = max(1e-9, (b2 - b0) * (b3 - b1))
    return float((ov_x * ov_y) / box_area)

def filter_covering_scenes(raw_scenes, bbox_coords: tuple):
    full_cover = [s for s in raw_scenes if scene_cover_ratio(s, bbox_coords) >= 0.90]
    if full_cover:
        return full_cover
    return [s for s in raw_scenes if scene_cover_ratio(s, bbox_coords) >= 0.75]

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_spectral_bundle(bbox_coords: tuple, year: int, clouds: int, sim_flag: bool, label: str, db_type: str):
    if sim_flag:
        return synthesize_bundle(year, label, clouds, db_type, bbox_coords)
    try:
        api = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
        if db_type == "landsat":
            scenes = []
            for lim in (max(clouds, 25), 65):
                search = api.search(collections=["landsat-c2-l2"], bbox=list(bbox_coords), datetime=f"{year}-05-15/{year}-09-15", query={"eo:cloud_cover": {"lt": lim}})
                scenes = filter_covering_scenes(get_stac_items(search), bbox_coords)
                if scenes:
                    break
            if not scenes:
                return synthesize_bundle(year, label, clouds, db_type, bbox_coords)
            sorted_ls = sorted(scenes, key=lambda s: s.properties.get("eo:cloud_cover", 100))
            shape = (140, 140)
            best_candidate = None
            best_clear = -1.0
            for scene in sorted_ls[:6]:
                cr = read_landsat_clear_ratio(scene, bbox_coords, (70, 70))
                score_cr = cr if cr is not None else max(0.0, 1.0 - scene.properties.get("eo:cloud_cover", 50) / 100.0)
                if score_cr > best_clear:
                    best_clear = score_cr
                    best_candidate = (scene, cr)
                if cr is not None and cr >= 0.94:
                    break
            ordered_try = [best_candidate] + [(s, None) for s in sorted_ls[:4] if best_candidate is None or s.id != best_candidate[0].id]
            for pair in ordered_try:
                if pair is None:
                    continue
                scene, local_cr = pair
                red_key = "red" if "red" in scene.assets else "SR_B4"
                nir_key = "nir08" if "nir08" in scene.assets else "SR_B5"
                green_key = "green" if "green" in scene.assets else "SR_B3"
                swir_key = "swir16" if "swir16" in scene.assets else "SR_B6"
                bands = read_bands_parallel({
                    "red": scene.assets[red_key].href if red_key in scene.assets else None,
                    "nir": scene.assets[nir_key].href if nir_key in scene.assets else None,
                    "green": scene.assets[green_key].href if green_key in scene.assets else None,
                    "swir": scene.assets[swir_key].href if swir_key in scene.assets else None
                }, bbox_coords, shape)
                red, nir, green, swir = bands["red"], bands["nir"], bands["green"], bands["swir"]
                if red is None or nir is None:
                    continue
                if np.mean(red) > 1000:
                    red = np.clip(red * 0.0000275 - 0.2, 0.001, 1.0)
                    nir = np.clip(nir * 0.0000275 - 0.2, 0.001, 1.0)
                    if green is not None:
                        green = np.clip(green * 0.0000275 - 0.2, 0.001, 1.0)
                    if swir is not None:
                        swir = np.clip(swir * 0.0000275 - 0.2, 0.001, 1.0)
                ndvi = safe_norm_diff(nir, red)
                ndmi = safe_norm_diff(nir, swir) if swir is not None else np.clip(ndvi * 0.55, -1.0, 1.0).astype(np.float32)
                ndwi = safe_norm_diff(green, nir) if green is not None else np.clip(-ndvi * 0.6, -1.0, 1.0).astype(np.float32)
                c_val = round((1.0 - local_cr) * 100.0, 1) if local_cr is not None else round(scene.properties.get("eo:cloud_cover", 0), 1)
                d_str = scene.datetime.strftime("%Y-%m-%d") if scene.datetime else f"{year}-07"
                return {"ndvi": ndvi, "ndmi": ndmi, "ndwi": ndwi, "info": f"{d_str} • Landsat 8/9 (30м, Лок. обл: {c_val}%)", "is_sim": False}
            return synthesize_bundle(year, label, clouds, db_type, bbox_coords)

        scenes = []
        for lim in (max(clouds, 25), 65):
            search = api.search(collections=["sentinel-2-l2a"], bbox=list(bbox_coords), datetime=f"{year}-05-20/{year}-09-05", query={"eo:cloud_cover": {"lt": lim}})
            scenes = filter_covering_scenes(get_stac_items(search), bbox_coords)
            if scenes:
                break
        if not scenes:
            return synthesize_bundle(year, label, clouds, db_type, bbox_coords)

        shape = (240, 240) if db_type == "composite" else (320, 320)
        sorted_scenes = sorted(scenes, key=lambda s: s.properties.get("eo:cloud_cover", 100))
        needed = 3 if db_type == "composite" else 1

        scored_scenes = []
        for sc in sorted_scenes[:8]:
            cr = read_scl_clear_ratio(sc, bbox_coords, (90, 90))
            score_cr = cr if cr is not None else max(0.0, 1.0 - sc.properties.get("eo:cloud_cover", 50) / 100.0)
            scored_scenes.append((score_cr, cr, sc))
            if needed == 1 and cr is not None and cr >= 0.95:
                break
        scored_scenes.sort(key=lambda item: item[0], reverse=True)

        ndvi_list, ndmi_list, ndwi_list, used_scenes = [], [], [], []
        best_local_clear = None
        for score_cr, clear_ratio, sc in scored_scenes:
            if len(ndvi_list) > 0 and clear_ratio is not None and clear_ratio < 0.70:
                continue
            bands = read_bands_parallel({
                "r": sc.assets["B04"].href if "B04" in sc.assets else None,
                "n": sc.assets["B08"].href if "B08" in sc.assets else None,
                "g": sc.assets["B03"].href if "B03" in sc.assets else None,
                "sw": sc.assets["B11"].href if "B11" in sc.assets else None
            }, bbox_coords, shape)
            r, n, g, sw = bands["r"], bands["n"], bands["g"], bands["sw"]
            if r is None or n is None:
                continue
            if year >= 2022 and np.percentile(r, 5) > 600:
                r, n = np.maximum(1.0, r - 1000.0), np.maximum(1.0, n - 1000.0)
                if g is not None:
                    g = np.maximum(1.0, g - 1000.0)
                if sw is not None:
                    sw = np.maximum(1.0, sw - 1000.0)
            arr_ndvi = safe_norm_diff(n, r)
            arr_ndmi = safe_norm_diff(n, sw) if sw is not None else np.clip(arr_ndvi * 0.55, -1.0, 1.0).astype(np.float32)
            arr_ndwi = safe_norm_diff(g, n) if g is not None else np.clip(-arr_ndvi * 0.6, -1.0, 1.0).astype(np.float32)
            ndvi_list.append(arr_ndvi)
            ndmi_list.append(arr_ndmi)
            ndwi_list.append(arr_ndwi)
            used_scenes.append(sc)
            if best_local_clear is None and clear_ratio is not None:
                best_local_clear = round((1.0 - clear_ratio) * 100.0, 1)
            if len(ndvi_list) >= needed:
                break

        if not ndvi_list:
            return synthesize_bundle(year, label, clouds, db_type, bbox_coords)

        ndvi = np.median(ndvi_list, axis=0).astype(np.float32) if len(ndvi_list) >= 3 else np.mean(ndvi_list, axis=0).astype(np.float32)
        ndmi = np.median(ndmi_list, axis=0).astype(np.float32) if len(ndmi_list) >= 3 else np.mean(ndmi_list, axis=0).astype(np.float32)
        ndwi = np.median(ndwi_list, axis=0).astype(np.float32) if len(ndwi_list) >= 3 else np.mean(ndwi_list, axis=0).astype(np.float32)
        c_val = best_local_clear if best_local_clear is not None else round(used_scenes[0].properties.get("eo:cloud_cover", 0), 1)
        d_str = used_scenes[0].datetime.strftime("%Y-%m-%d") if used_scenes[0].datetime else f"{year}-07"
        tag = f"Композит {len(used_scenes)} сн." if db_type == "composite" else "Sentinel-2 (10м)"
        return {"ndvi": ndvi, "ndmi": ndmi, "ndwi": ndwi, "info": f"{d_str} • {tag} (Лок. обл: {c_val}%)", "is_sim": False}
    except Exception:
        return synthesize_bundle(year, label, clouds, db_type, bbox_coords)

def align_spectra(m1: np.ndarray, m2: np.ndarray, stabilize: bool, db_type: str):
    if not stabilize:
        return m2
    mask = (m1 > 0.25) & (m2 > 0.25)
    if np.sum(mask) > 50:
        shift = float(np.median(m2[mask]) - np.median(m1[mask]))
        blend = 0.85 if db_type in ("landsat", "composite") else 0.70
        return np.clip(m2 - shift * blend, -1.0, 1.0).astype(np.float32)
    return m2

def detect_hotspots(ndvi_1, ndvi_2, ndwi_1, ndwi_2, bbox_coords, ndvi_cut, diff_cut, px_scale_ha):
    delta = ndvi_2 - ndvi_1
    smooth_d = smooth_surface_2d(delta, passes=2)
    water_mask = (ndwi_1 > 0.15) | (ndwi_2 > 0.15)
    core_mask = (
        (delta < -diff_cut)
        & (smooth_d < -diff_cut * 0.85)
        & (~water_mask)
        & (ndvi_1 > max(0.15, ndvi_cut * 0.7))
    )
    h, w = delta.shape
    min_px = max(12, int(h * w * 0.00035))
    visited = np.zeros((h, w), dtype=np.bool_)
    b0, b1, b2, b3 = bbox_coords
    candidates = []
    ys_all, xs_all = np.where(core_mask)
    for start_r, start_c in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[start_r, start_c]:
            continue
        stack = [(start_r, start_c)]
        visited[start_r, start_c] = True
        comp_r = []
        comp_c = []
        while stack:
            r, c = stack.pop()
            comp_r.append(r)
            comp_c.append(c)
            if r > 0 and core_mask[r - 1, c] and not visited[r - 1, c]:
                visited[r - 1, c] = True
                stack.append((r - 1, c))
            if r + 1 < h and core_mask[r + 1, c] and not visited[r + 1, c]:
                visited[r + 1, c] = True
                stack.append((r + 1, c))
            if c > 0 and core_mask[r, c - 1] and not visited[r, c - 1]:
                visited[r, c - 1] = True
                stack.append((r, c - 1))
            if c + 1 < w and core_mask[r, c + 1] and not visited[r, c + 1]:
                visited[r, c + 1] = True
                stack.append((r, c + 1))
        cnt = len(comp_r)
        if cnt < min_px:
            continue
        r_arr = np.array(comp_r, dtype=np.int32)
        c_arr = np.array(comp_c, dtype=np.int32)
        mean_drop = float(np.mean(delta[r_arr, c_arr]))
        peak_idx = int(np.argmin(smooth_d[r_arr, c_arr]))
        cy = float(r_arr[peak_idx])
        cx = float(c_arr[peak_idx])
        lat = round(b3 - (cy + 0.5) / h * (b3 - b1), 5)
        lon = round(b0 + (cx + 0.5) / w * (b2 - b0), 5)
        area_ha = round(cnt * px_scale_ha, 2)
        candidates.append({
            "row": cy,
            "col": cx,
            "lat": lat,
            "lon": lon,
            "area_ha": area_ha,
            "drop": round(mean_drop, 3),
            "score": cnt * abs(mean_drop)
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    selected = []
    min_dist = max(h, w) * 0.12
    for cand in candidates:
        too_close = False
        for prev in selected:
            if float(np.hypot(cand["row"] - prev["row"], cand["col"] - prev["col"])) < min_dist:
                too_close = True
                break
        if not too_close:
            selected.append(cand)
        if len(selected) >= 5:
            break
    return selected

def build_quad_maps(m1, m2, diff, ndmi_2, ndwi_2, y1, y2, d1, d2, cutoff, diff_lim, hotspots, layer_mode):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), dpi=140)
    bg = (0.055, 0.067, 0.09)
    fig.patch.set_facecolor(bg)
    for a in ax:
        a.set_facecolor(bg)
        a.axis("off")
    p1 = ax[0].imshow(m1, cmap="YlGn", vmin=-0.1, vmax=0.85)
    ax[0].set_title(f"NDVI Срез {y1}\n{d1}", fontsize=9.5, fontweight="bold", pad=10, color="white")
    plt.colorbar(p1, ax=ax[0], fraction=0.045, pad=0.03)

    p2 = ax[1].imshow(m2, cmap="YlGn", vmin=-0.1, vmax=0.85)
    ax[1].set_title(f"NDVI Срез {y2}\n{d2}", fontsize=9.5, fontweight="bold", pad=10, color="white")
    plt.colorbar(p2, ax=ax[1], fraction=0.045, pad=0.03)

    v_lim = max(0.18, diff_lim * 2.2)
    p3 = ax[2].imshow(diff, cmap="RdYlGn", vmin=-v_lim, vmax=v_lim)
    for idx, hs in enumerate(hotspots, start=1):
        ax[2].text(
            hs["col"],
            hs["row"],
            str(idx),
            color="white",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=0.26", facecolor=(0.05, 0.08, 0.13, 0.92), edgecolor=(1.0, 0.85, 0.25), linewidth=1.6)
        )
    ax[2].set_title(f"Вектор ΔNDVI (Порог: ±{diff_lim})\nМетки 1–5: Очаги деградации", fontsize=9.5, fontweight="bold", pad=10, color=(0, 0.9, 0.46))
    plt.colorbar(p3, ax=ax[2], fraction=0.045, pad=0.03)

    if layer_mode == "NDMI (Влажность и засуха)":
        p4 = ax[3].imshow(ndmi_2, cmap="YlGnBu", vmin=-0.35, vmax=0.55)
        ax[3].set_title(f"Влажность крон NDMI ({y2})\nСветлый: Засуха | Синий: Влага", fontsize=9.5, fontweight="bold", pad=10, color=(0, 0.7, 1.0))
    elif layer_mode == "NDWI (Водные объекты)":
        p4 = ax[3].imshow(ndwi_2, cmap="PuBu", vmin=-0.5, vmax=0.6)
        ax[3].contour(ndwi_2, levels=[0.15], colors=["cyan"], linewidths=1.0, alpha=0.9)
        ax[3].set_title(f"Водный индекс NDWI ({y2})\nЦиан: Граница акваторий", fontsize=9.5, fontweight="bold", pad=10, color=(0, 0.85, 1.0))
    else:
        p4 = ax[3].imshow(m2, cmap="magma", vmin=-0.1, vmax=0.85)
        ax[3].contour(m2, levels=[cutoff], colors=["cyan"], linewidths=1.1, alpha=0.9)
        ax[3].set_title(f"Контур биомассы (NDVI > {cutoff})\nЦиан: Граница плотного леса", fontsize=9.5, fontweight="bold", pad=10, color=(0, 0.7, 1.0))
    plt.colorbar(p4, ax=ax[3], fraction=0.045, pad=0.03)
    plt.tight_layout()
    return fig

def build_3d_surface(matrix, year):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(8, 4.8), dpi=130)
    bg = (0.055, 0.067, 0.09)
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(bg)
    step = max(1, matrix.shape[0] // 65)
    z = smooth_surface_2d(matrix[::step, ::step], passes=2)
    x, y = np.meshgrid(np.arange(z.shape[1]), np.arange(z.shape[0]))
    surf = ax.plot_surface(x, y, z, cmap="viridis", edgecolor="none", alpha=0.94, antialiased=True, rstride=1, cstride=1)
    ax.set_title(f"Сглаженная 3D-топология растительного купола ({year})", fontsize=11, fontweight="bold", pad=12, color="white")
    ax.set_zlim(-0.2, 0.9)
    ax.view_init(elev=36, azim=-52)
    ax.axis("off")
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.02)
    plt.tight_layout()
    return fig

current_params = (tuple(active_bbox), year_1, year_2, cloud_max, ndvi_cutoff, diff_cutoff, stabilize_spec, neural_sim, db_code, region_name)
invalid_years = year_1 >= year_2

with scan_slot:
    if invalid_years:
        st.warning("⚠️ Базовый год должен предшествовать целевому году для расчёта вектора изменений.")
    scan_clicked = st.button("🚀 Запустить мультиспектральное сканирование", type="primary", **full_w(st.button))

if scan_clicked:
    if invalid_years:
        st.error("Выберите целевой год строго больше базового года и нажмите кнопку снова.")
    else:
        with st.spinner("🛰️ Запрос к STAC-каталогу, фильтрация облаков над сектором, расчёт NDVI, NDMI и NDWI..."):
            b1_data = fetch_spectral_bundle(tuple(active_bbox), year_1, cloud_max, neural_sim, region_name, db_code)
            b2_data = fetch_spectral_bundle(tuple(active_bbox), year_2, cloud_max, neural_sim, region_name, db_code)
            ndvi_1 = b1_data["ndvi"]
            ndvi_2 = align_spectra(b1_data["ndvi"], b2_data["ndvi"], stabilize_spec, db_code)
            st.session_state["scan_result"] = {
                "ndvi_1": ndvi_1,
                "ndvi_2": ndvi_2,
                "ndmi_1": b1_data["ndmi"],
                "ndmi_2": b2_data["ndmi"],
                "ndwi_1": b1_data["ndwi"],
                "ndwi_2": b2_data["ndwi"],
                "info_1": b1_data["info"],
                "info_2": b2_data["info"],
                "is_sim": b1_data["is_sim"] or b2_data["is_sim"],
                "params": current_params
            }
            st.session_state.pop("trend_result", None)

if "scan_result" not in st.session_state:
    st.info("↖️ Чтобы выбрать лесопарк, спутник или период анализа, откройте **«Центр управления» (>>)** в левом верхнем углу экрана, затем нажмите кнопку сканирования выше.")
elif st.session_state["scan_result"]["params"] != current_params:
    st.warning("🔄 Параметры в **«Центре управления»** изменены. Нажмите **«Запустить мультиспектральное сканирование»** выше, чтобы обновить карты.")
else:
    res = st.session_state["scan_result"]
    ndvi_1, ndvi_2 = res["ndvi_1"], res["ndvi_2"]
    ndmi_1, ndmi_2 = res["ndmi_1"], res["ndmi_2"]
    ndwi_1, ndwi_2 = res["ndwi_1"], res["ndwi_2"]
    info_1, info_2 = res["info_1"], res["info_2"]
    saved_bbox, s_y1, s_y2, s_cloud, s_cut, s_diff_cut, s_stab, s_sim, s_db, s_reg = res["params"]

    total_area_ha = calc_bbox_area_ha(saved_bbox)
    px_scale_ha = total_area_ha / float(ndvi_2.size)
    water_mask = (ndwi_1 > 0.15) | (ndwi_2 > 0.15)
    delta = ndvi_2 - ndvi_1

    px_1 = int(np.sum((ndvi_1 > s_cut) & (~water_mask)))
    px_2 = int(np.sum((ndvi_2 > s_cut) & (~water_mask)))
    px_diff = px_2 - px_1
    ha_1, ha_2 = round(px_1 * px_scale_ha, 1), round(px_2 * px_scale_ha, 1)
    ha_diff = round(ha_2 - ha_1, 1)
    pct_diff = ((px_2 - px_1) / max(px_1, 1)) * 100.0
    mean_1, mean_2 = float(np.mean(ndvi_1)), float(np.mean(ndvi_2))
    mean_ndmi_2 = float(np.mean(ndmi_2[ndvi_2 > s_cut])) if px_2 > 10 else float(np.mean(ndmi_2))
    base_eco = min(98.0, (mean_2 / 0.58) * 96.0)
    drop_penalty = max(0.0, -pct_diff * 2.2)
    growth_bonus = min(4.0, max(0.0, pct_diff * 0.5))
    eco_score = int(np.clip(base_eco - drop_penalty + growth_bonus, 15, 100))

    co2_tons_yr = round(ha_2 * 7.2, 1)
    o2_tons_yr = round(ha_2 * 5.2, 1)
    co2_delta_tons = round(ha_diff * 7.2, 1)
    moisture_status = "Нормальная влажность" if mean_ndmi_2 >= 0.18 else ("Умеренный водный стресс" if mean_ndmi_2 >= 0.05 else "Высокий риск засухи/пожара")
    hotspots = detect_hotspots(ndvi_1, ndvi_2, ndwi_1, ndwi_2, saved_bbox, s_cut, s_diff_cut, px_scale_ha)

    if res["is_sim"]:
        st.markdown("<div class='alert-banner'>⚡ <b>Активен режим автономного нейро-моделирования:</b> используются синтезированные мультиспектральные матрицы (нет связи с API, не найдено безоблачных снимков или включён автономный режим).</div>", unsafe_allow_html=True)
    elif s_db == "landsat":
        st.markdown(f"<div class='db-banner'>ℹ️ <b>База NASA/USGS Landsat 8/9 C2-L2 (30 м/пикс + локальная маска QA) • Площадь сектора: {total_area_ha:.1f} га.</b> Автоматический отбор самого безоблачного кадра прямо над сектором.</div>", unsafe_allow_html=True)
    elif s_db == "composite":
        st.markdown(f"<div class='db-banner'>ℹ️ <b>Гармонизированный мульти-композит • Площадь сектора: {total_area_ha:.1f} га.</b> Медианное усреднение нескольких безоблачных пролётов устраняет локальные тени.</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='db-banner'>ℹ️ <b>База ESA Sentinel-2 L2A (10 м/пикс + локальная маска облаков SCL) • Площадь сектора: {total_area_ha:.1f} га.</b></div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("Вектор биомассы", f"{pct_diff:+.2f}%", f"{ha_diff:+.1f} га ({px_diff:+} пикс.)", "rgb(0,230,118)" if px_diff >= 0 else "rgb(255,82,82)"),
        (f"Плотный лес ({s_y2})", f"{ha_2} га", f"Было в {s_y1}: {ha_1} га | NDVI: {mean_2:.3f}", "rgb(0,176,255)"),
        ("Влажность крон (NDMI)", f"{mean_ndmi_2:+.3f}", moisture_status, "rgb(29,233,182)" if mean_ndmi_2 >= 0.18 else "rgb(255,193,7)"),
        ("Эко-индекс / CO2", f"{eco_score} / 100", f"Поглощение: ~{co2_tons_yr} т CO2/год", "rgb(255,215,64)")
    ]
    for col, (title, val, sub, color) in zip([c1, c2, c3, c4], cards):
        col.markdown(
            f"<div class='glass-card'><div class='metric-title'>{title}</div>"
            f"<div class='metric-val'>{val}</div>"
            f"<div class='metric-delta' style='color:{color};'>{sub}</div></div>",
            unsafe_allow_html=True
        )

    st.markdown("<div class='nav-bar-title'>📂 Раздел аналитики</div>", unsafe_allow_html=True)
    tab_idx = RESULT_TABS.index(st.session_state["active_tab"]) if st.session_state["active_tab"] in RESULT_TABS else 0
    selected_tab = st.radio(
        "Раздел аналитики:",
        RESULT_TABS,
        index=tab_idx,
        horizontal=True,
        key="result_nav_tabs",
        label_visibility="collapsed"
    )
    st.session_state["active_tab"] = selected_tab
    st.markdown("<div class='slim-sep'></div>", unsafe_allow_html=True)

    if selected_tab == RESULT_TABS[0]:
        radar_opts = ["Контур плотного леса (NDVI)", "NDMI (Влажность и засуха)", "NDWI (Водные объекты)"]
        rl_idx = radar_opts.index(st.session_state["saved_radar_layer"]) if st.session_state["saved_radar_layer"] in radar_opts else 0
        layer_mode = st.radio(
            "Четвёртый канал радара:",
            radar_opts,
            index=rl_idx,
            horizontal=True,
            key="w_radar_layer"
        )
        st.session_state["saved_radar_layer"] = layer_mode
        fig_quad = build_quad_maps(ndvi_1, ndvi_2, delta, ndmi_2, ndwi_2, s_y1, s_y2, info_1, info_2, s_cut, s_diff_cut, hotspots, layer_mode)
        st.pyplot(fig_quad, **full_w(st.pyplot))
        img_buf = io.BytesIO()
        fig_quad.savefig(img_buf, format="png", bbox_inches="tight", facecolor=(0.055, 0.067, 0.09))
        plt.close(fig_quad)
        b_dl, b_ym = st.columns([1.4, 1])
        b_dl.download_button("📥 Экспортировать радарную карту высокого разрешения (PNG)", data=img_buf.getvalue(), file_name=f"EcoSat_Radar_{s_y1}_{s_y2}.png", mime="image/png", **full_w(st.download_button))
        b_ym.link_button("🛰️ Сверить этот сектор в Яндекс.Картах (Спутник)", make_yandex_sat_url(saved_bbox), **full_w(st.link_button))

    elif selected_tab == RESULT_TABS[1]:
        col_3d, col_bal = st.columns([1.25, 1])
        with col_3d:
            fig_3d = build_3d_surface(ndvi_2, s_y2)
            st.pyplot(fig_3d, **full_w(st.pyplot))
            plt.close(fig_3d)
        with col_bal:
            st.markdown("<h4 style='color: white;margin-top:0;'>⚖️ Баланс трансформации ландшафта</h4>", unsafe_allow_html=True)
            loss_ha = round(int(np.sum((delta < -s_diff_cut) & (~water_mask))) * px_scale_ha, 2)
            gain_ha = round(int(np.sum((delta > s_diff_cut) & (~water_mask))) * px_scale_ha, 2)
            water_ha = round(int(np.sum(water_mask)) * px_scale_ha, 2)
            stable_ha = max(0.0, round(total_area_ha - loss_ha - gain_ha - water_ha, 2))
            bal_df = pd.DataFrame({
                "Категория": ["Утрата биомассы", "Регенерация (Прирост)", "Водные объекты", "Стабильное ядро"],
                "Площадь (га)": [loss_ha, gain_ha, water_ha, stable_ha],
                "Цвет": ["rgb(255,82,82)", "rgb(0,230,118)", "rgb(0,229,255)", "rgb(0,145,234)"]
            })
            chart_bal = alt.Chart(bal_df).mark_bar(cornerRadiusEnd=8, height=28).encode(
                x=alt.X("Площадь (га):Q", title="Площадь территории (Гектары)"),
                y=alt.Y("Категория:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                color=alt.Color("Цвет:N", scale=None),
                tooltip=["Категория", "Площадь (га)"]
            ).properties(height=210).configure_view(strokeWidth=0).configure_axis(labelColor="white", titleColor="white", gridColor="rgba(255,255,255,0.1)").configure(background="transparent")
            st.altair_chart(chart_bal, **full_w(st.altair_chart))
            st.markdown(
                f"<div class='glass-card' style='margin-top:8px;'>"
                f"<div class='metric-title'>🌱 Оценка углеродного баланса (Умеренный пояс)</div>"
                f"<div class='progress-track'><div class='progress-fill' style='width:{eco_score}%;'></div></div>"
                f"<div style='font-size:0.9rem;color:rgb(210,225,240);'>"
                f"Поглощение CO2: <b>{co2_tons_yr} т/год</b> ({co2_delta_tons:+.1f} т/год)<br>"
                f"Выработка O2: <b>{o2_tons_yr} т/год</b> • Деградация: <b>{loss_ha} га</b></div></div>",
                unsafe_allow_html=True
            )

    elif selected_tab == RESULT_TABS[2]:
        s1 = np.random.choice(ndvi_1.flatten(), min(2500, ndvi_1.size))
        s2 = np.random.choice(ndvi_2.flatten(), min(2500, ndvi_2.size))
        all_vals = np.concatenate([s1, s2])
        x_lo = max(-0.5, round(float(np.percentile(all_vals, 0.5)) - 0.10, 2))
        x_hi = min(1.0, round(float(np.percentile(all_vals, 99.8)) + 0.10, 2))
        if (x_hi - x_lo) < 0.35:
            mid_x = (x_lo + x_hi) / 2.0
            x_lo = max(-0.5, round(mid_x - 0.2, 2))
            x_hi = min(1.0, round(mid_x + 0.2, 2))
        hist_df = pd.DataFrame({"NDVI": all_vals, "Период": [f"{s_y1} год"] * len(s1) + [f"{s_y2} год"] * len(s2)})
        density_chart = alt.Chart(hist_df).transform_density(
            "NDVI",
            as_=["NDVI", "Плотность"],
            groupby=["Период"],
            extent=[x_lo, x_hi]
        ).mark_area(opacity=0.45, clip=True, line={"width": 2.5}).encode(
            x=alt.X("NDVI:Q", title="Спектральный индекс вегетации (NDVI)", scale=alt.Scale(domain=[x_lo, x_hi], nice=False)),
            y=alt.Y("Плотность:Q", title="Плотность", stack=None),
            color=alt.Color("Период:N", scale=alt.Scale(range=["rgb(0,176,255)", "rgb(0,230,118)"])),
            tooltip=["Период:N", alt.Tooltip("NDVI:Q", format=".2f"), alt.Tooltip("Плотность:Q", format=".2f")]
        ).properties(
            height=290,
            padding={"left": 24, "top": 12, "right": 14, "bottom": 10},
            title=alt.TitleParams("Интерактивная спектральная сигнатура территории", anchor="start", offset=10)
        ).configure_view(strokeWidth=0).configure_axis(labelColor="white", titleColor="white", gridColor="rgba(255,255,255,0.1)").configure_title(color="white", fontSize=15).configure_legend(labelColor="white", titleColor="white").configure(background="transparent")
        st.altair_chart(density_chart, **full_w(st.altair_chart))

        col_tbl, col_hs = st.columns([1, 1.25])
        with col_tbl:
            st.markdown("<h4 style='color:white;'>📋 Структура покрытия территории</h4>", unsafe_allow_html=True)
            total = float(ndvi_2.size)
            struct_df = pd.DataFrame({
                "Класс покрытия": [
                    "Водные объекты (NDWI > 0.15)",
                    "Застройка и открытый грунт (< 0.15)",
                    f"Разреженная растительность (0.15 - {s_cut})",
                    f"Плотный лесной массив (> {s_cut})"
                ],
                f"{s_y1} (%)": [
                    round(np.sum(ndwi_1 > 0.15) / total * 100, 1),
                    round(np.sum((ndvi_1 < 0.15) & (ndwi_1 <= 0.15)) / total * 100, 1),
                    round(np.sum((ndvi_1 >= 0.15) & (ndvi_1 <= s_cut) & (ndwi_1 <= 0.15)) / total * 100, 1),
                    round(np.sum((ndvi_1 > s_cut) & (ndwi_1 <= 0.15)) / total * 100, 1)
                ],
                f"{s_y2} (%)": [
                    round(np.sum(ndwi_2 > 0.15) / total * 100, 1),
                    round(np.sum((ndvi_2 < 0.15) & (ndwi_2 <= 0.15)) / total * 100, 1),
                    round(np.sum((ndvi_2 >= 0.15) & (ndvi_2 <= s_cut) & (ndwi_2 <= 0.15)) / total * 100, 1),
                    round(np.sum((ndvi_2 > s_cut) & (ndwi_2 <= 0.15)) / total * 100, 1)
                ]
            })
            st.dataframe(struct_df, hide_index=True, **full_w(st.dataframe))

        with col_hs:
            st.markdown("<h4 style='color:rgb(255,215,64);'>🎯 Авто-детекция очагов деградации</h4>", unsafe_allow_html=True)
            if hotspots:
                hs_rows = []
                for idx, hs in enumerate(hotspots, start=1):
                    hs_url = make_yandex_point_url(hs["lon"], hs["lat"], 16)
                    hs_rows.append({
                        "Метка": idx,
                        "Широта": hs["lat"],
                        "Долгота": hs["lon"],
                        "Площадь (га)": hs["area_ha"],
                        "Спад ΔNDVI": hs["drop"],
                        "Спутник": hs_url
                    })
                st.dataframe(
                    pd.DataFrame(hs_rows),
                    hide_index=True,
                    column_config={"Спутник": st.column_config.LinkColumn("Яндекс", display_text="📍 Точка")},
                    **full_w(st.dataframe)
                )
                st.caption("Номера очагов соответствуют контрастным меткам на радарной карте ΔNDVI. Кнопка «📍 Точка» ставит красную метку в Яндекс.Картах.")
            else:
                st.success("✅ Крупных очагов локальной вырубки выше заданного порога не обнаружено.")

    elif selected_tab == RESULT_TABS[3]:
        st.markdown("<h4 style='color:rgb(0,230,118);'>📈 Многолетний мониторинг и прогноз тренда</h4>", unsafe_allow_html=True)
        st.caption("Сканирует все годы выбранного диапазона, строит линию линейного тренда и отсеивает разовые засушливые сезоны.")
        if st.button("📈 Построить многолетний ряд по годам", **full_w(st.button)):
            years_span = list(range(s_y1, s_y2 + 1))
            if len(years_span) < 2:
                st.warning("Для построения тренда выберите интервал минимум в 2 года.")
            else:
                if len(years_span) > 8:
                    step_yr = max(1, len(years_span) // 7)
                    years_span = sorted(list(set(years_span[::step_yr] + [s_y2])))
                prog = st.progress(0, text="Загрузка многолетнего ряда...")
                series_rows = []
                for i_yr, yr in enumerate(years_span):
                    prog.progress(int((i_yr + 1) / len(years_span) * 100), text=f"Обработка среза {yr} года...")
                    b_yr = fetch_spectral_bundle(tuple(saved_bbox), yr, s_cloud, s_sim, s_reg, s_db)
                    yr_ndvi = b_yr["ndvi"]
                    yr_ndmi = b_yr["ndmi"]
                    yr_water = b_yr["ndwi"] > 0.15
                    forest_ha_yr = round(int(np.sum((yr_ndvi > s_cut) & (~yr_water))) * (total_area_ha / float(yr_ndvi.size)), 1)
                    series_rows.append({
                        "Год": int(yr),
                        "Средний NDVI": round(float(np.mean(yr_ndvi)), 4),
                        "Средний NDMI": round(float(np.mean(yr_ndmi)), 4),
                        "Плотный лес (га)": forest_ha_yr
                    })
                prog.empty()
                st.session_state["trend_result"] = pd.DataFrame(series_rows)

        if "trend_result" in st.session_state:
            tr_df = st.session_state["trend_result"]
            x_vals = tr_df["Год"].to_numpy(dtype=float)
            y_vals = tr_df["Средний NDVI"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x_vals, y_vals, 1)
            tr_df = tr_df.copy()
            tr_df["Линия тренда"] = np.round(slope * x_vals + intercept, 4)

            pred_year = int(x_vals[-1]) + 2
            pred_ndvi = round(float(np.clip(slope * pred_year + intercept, -0.2, 0.9)), 3)
            trend_word = "Положительный тренд восстановления" if slope > 0.002 else ("Отрицательный тренд деградации" if slope < -0.002 else "Стабильная динамика")

            line_ndvi = alt.Chart(tr_df).mark_line(point=True, strokeWidth=3, color="rgb(0,230,118)").encode(
                x=alt.X("Год:O", title="Год наблюдения"),
                y=alt.Y("Средний NDVI:Q", title="Индекс NDVI", scale=alt.Scale(zero=False)),
                tooltip=["Год", "Средний NDVI", "Средний NDMI", "Плотный лес (га)"]
            )
            line_fit = alt.Chart(tr_df).mark_line(strokeDash=[6, 4], strokeWidth=2, color="rgb(255,215,64)").encode(
                x=alt.X("Год:O"),
                y=alt.Y("Линия тренда:Q")
            )
            trend_chart = (line_ndvi + line_fit).properties(height=300, title="Многолетняя динамика NDVI (зелёная) и линейный тренд (жёлтая)").configure_view(strokeWidth=0).configure_axis(labelColor="white", titleColor="white", gridColor="rgba(255,255,255,0.1)").configure_title(color="white", fontSize=14).configure(background="transparent")
            st.altair_chart(trend_chart, **full_w(st.altair_chart))
            st.markdown(
                f"<div class='glass-card'><b>Вердикт временного ряда:</b> {trend_word} (скорость: <b>{slope:+.4f} NDVI/год</b>) • Прогноз на {pred_year} год: <b>NDVI ≈ {pred_ndvi}</b></div>",
                unsafe_allow_html=True
            )
            st.write("")
            st.dataframe(tr_df, hide_index=True, **full_w(st.dataframe))
        else:
            st.info("Нажмите кнопку выше, чтобы рассчитать сквозную динамику по каждому году.")

    elif selected_tab == RESULT_TABS[4]:
        status_label = "КРИТИЧЕСКАЯ ДЕГРАДАЦИЯ БИОМАССЫ" if pct_diff < -5 else ("ЛОКАЛЬНОЕ КОЛЕБАНИЕ ВЕГЕТАЦИИ" if pct_diff < 0 else "УСТОЙЧИВЫЙ ПРИРОСТ БИОМАССЫ")
        fields_eq = round(abs(ha_diff) / 0.7, 1)
        top_hs_text = f"Главный очаг спада: {hotspots[0]['lat']}, {hotspots[0]['lon']} (~{hotspots[0]['area_ha']} га, ΔNDVI {hotspots[0]['drop']})" if hotspots else "Критичных локальных очагов вырубки не выявлено."
        db_note = "Использована база NASA/USGS Landsat 8/9 C2-L2 (30 м/пикс) с локальной маской облаков QA_PIXEL." if s_db == "landsat" else "Использована база ESA Sentinel-2 L2A (10 м/пикс) с локальной маской облаков SCL и выравниванием спектра."
        report_html = (
            f"<div class='glass-card'>"
            f"<h3 style='margin-top:0;color:rgb(0,230,118);'>🧠 Аналитическое резюме EcoSat AI: {s_reg}</h3>"
            f"<p><b>Статус сектора:</b> {status_label} • <b>Площадь сектора:</b> {total_area_ha:.1f} га • <b>Координаты:</b> {list(saved_bbox)}</p>"
            f"<ul>"
            f"<li><b>Временной интервал:</b> {s_y1} — {s_y2} ({s_y2 - s_y1} лет) • <b>Снимки:</b> {info_1} / {info_2}</li>"
            f"<li><b>Динамика плотного леса (NDVI > {s_cut}):</b> {pct_diff:+.2f}% ({ha_diff:+.1f} га, эквивалент {fields_eq} футбольных полей)</li>"
            f"<li><b>Влажность крон (NDMI):</b> {mean_ndmi_2:+.3f} — {moisture_status}</li>"
            f"<li><b>Углеродный баланс:</b> поглощение ~{co2_tons_yr} т CO2/год, выработка ~{o2_tons_yr} т O2/год</li>"
            f"<li><b>Очаги деградации:</b> {top_hs_text}</li>"
            f"</ul>"
            f"<p><b>Методика данных:</b> {db_note}</p>"
            f"</div>"
        )
        st.markdown(report_html, unsafe_allow_html=True)
        st.write("")
        st.latex(r"\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} \quad ; \quad \text{NDMI} = \frac{\text{NIR} - \text{SWIR}_1}{\text{NIR} + \text{SWIR}_1} \quad ; \quad \text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}")

        hs_lines = "\n".join([f"  {i}. {h['lat']}, {h['lon']} | {h['area_ha']} га | dNDVI={h['drop']} | {make_yandex_point_url(h['lon'], h['lat'], 16)}" for i, h in enumerate(hotspots, start=1)]) if hotspots else "  Не выявлены"
        raw_report = (
            f"ОТЧЕТ ECOSAT AI\n"
            f"Сектор: {s_reg} {list(saved_bbox)}\n"
            f"Площадь сектора: {total_area_ha:.1f} га\n"
            f"База: {s_db}\n"
            f"Снимки: {info_1} -> {info_2}\n"
            f"Период: {s_y1}-{s_y2}\n"
            f"Плотный лес: {ha_1} га -> {ha_2} га ({pct_diff:+.2f}%, {ha_diff:+.1f} га)\n"
            f"Средний NDVI: {mean_1:.3f} -> {mean_2:.3f}\n"
            f"Влажность крон (NDMI): {mean_ndmi_2:+.3f} ({moisture_status})\n"
            f"Углеродный баланс: ~{co2_tons_yr} т CO2/год, ~{o2_tons_yr} т O2/год\n"
            f"Эко-индекс здоровья: {eco_score}/100\n"
            f"Выявленные очаги деградации:\n{hs_lines}\n"
        )
        if hotspots:
            csv_rows = []
            for idx, hs in enumerate(hotspots, start=1):
                csv_rows.append({
                    "Метка": idx,
                    "Сектор": s_reg,
                    "Период": f"{s_y1}-{s_y2}",
                    "Широта": hs["lat"],
                    "Долгота": hs["lon"],
                    "Площадь_га": hs["area_ha"],
                    "Спад_NDVI": hs["drop"],
                    "Яндекс_Карты": make_yandex_point_url(hs["lon"], hs["lat"], 16)
                })
            csv_df = pd.DataFrame(csv_rows)
        else:
            csv_df = pd.DataFrame([{
                "Сектор": s_reg,
                "Период": f"{s_y1}-{s_y2}",
                "Статус": "Крупных очагов деградации не выявлено",
                "Эко_индекс": eco_score
            }])
        ex1, ex2 = st.columns(2)
        ex1.download_button("📄 Скачать аналитический протокол (.txt)", data=raw_report.encode("utf-8"), file_name=f"EcoSat_Protocol_{s_y1}_{s_y2}.txt", mime="text/plain", **full_w(st.download_button))
        ex2.download_button("📊 Скачать таблицу очагов (.csv для Excel)", data=csv_df.to_csv(index=False, sep=";").encode("utf-8-sig"), file_name=f"EcoSat_Hotspots_{s_y1}_{s_y2}.csv", mime="text/csv", **full_w(st.download_button))
