"""Estilos de desenho aplicados sobre cada quadro do cutout.

Releituras leves (numpy + Pillow) de alguns estilos da claude-drawing-skill
(MIT, (c) 2026 cloveric). As texturas são fixas na tela para o vídeo não "ferver";
só variam, de propósito, nos estilos de traço vivo.
"""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageFilter

# ---------------------------------------------------------------- base
def cor(h):
    return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], np.float32) / 255

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def mix(a, b, k):
    if np.ndim(k) == 2: k = k[..., None]
    return a + (b - a) * k

def lum(a):
    return a[..., 0]*0.299 + a[..., 1]*0.587 + a[..., 2]*0.114

def unid(h, w):
    return min(h, w) / 1080

@lru_cache(maxsize=64)
def ruido(h, w, cel, seed=0, cel_x=None):
    """Ruído suave 0..1. cel/cel_x = tamanho da mancha em pixels (y, x)."""
    r = np.random.default_rng(seed)
    cx = cel_x or cel
    base = r.random((int(h / max(cel, 1)) + 3, int(w / max(cx, 1)) + 3), np.float32)
    n = np.asarray(Image.fromarray(base).resize((w, h), Image.BICUBIC), np.float32)
    return np.clip(n, 0, 1)

def u8(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

def filtrar(a, f):
    return np.asarray(u8(a).filter(f), np.float32) / 255

def bordas(a, forca=3.0):
    l = lum(a)
    gx = np.zeros_like(l); gy = np.zeros_like(l)
    gx[:, 1:-1] = l[:, 2:] - l[:, :-2]
    gy[1:-1] = l[2:] - l[:-2]
    return np.clip(np.hypot(gx, gy) * forca, 0, 1)

def engrossar(m, px):
    k = max(3, int(px) | 1)
    return filtrar(m, ImageFilter.MaxFilter(k))

def saturar(a, k):
    l = lum(a)[..., None]
    return np.clip(l + (a - l) * k, 0, 1)

def ondular(a, amp, cel, seed):
    h, w = a.shape[:2]
    dx = (ruido(h, w, cel, seed) - 0.5) * 2 * amp
    dy = (ruido(h, w, cel, seed + 1) - 0.5) * 2 * amp
    yy, xx = np.indices((h, w), np.float32)
    return a[np.clip(yy + dy, 0, h-1).astype(np.int32), np.clip(xx + dx, 0, w-1).astype(np.int32)]

def papel(h, w, tom='f4efe2', forca=0.08):
    u = unid(h, w)
    g = (ruido(h, w, max(1.5, 2*u), 11) - 0.5) * forca + (ruido(h, w, 140*u, 12) - 0.5) * forca * 0.8
    return np.clip(cor(tom) + g[..., None], 0, 1)

@lru_cache(maxsize=8)
def celulas(h, w, lado, irregular, seed=0):
    """Mapa de células (Voronoi em grade): base do vitral e do mosaico."""
    r = np.random.default_rng(seed)
    gh, gw = int(h / lado) + 3, int(w / lado) + 3
    py = (np.arange(gh)[:, None] - 1 + 0.5 + (r.random((gh, gw)) - 0.5) * irregular) * lado
    px = (np.arange(gw)[None, :] - 1 + 0.5 + (r.random((gh, gw)) - 0.5) * irregular) * lado
    yy, xx = np.indices((h, w), np.float32)
    iy, ix = (yy / lado).astype(np.int32) + 1, (xx / lado).astype(np.int32) + 1
    melhor = np.full((h, w), np.inf, np.float32)
    rot = np.zeros((h, w), np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            j, i = iy + dy, ix + dx
            d = (yy - py[j, i])**2 + (xx - px[j, i])**2
            m = d < melhor
            melhor = np.where(m, d, melhor).astype(np.float32)
            rot = np.where(m, j * gw + i, rot)
    junta = np.zeros((h, w), np.float32)
    junta[:, 1:][rot[:, 1:] != rot[:, :-1]] = 1
    junta[1:][rot[1:] != rot[:-1]] = 1
    return rot, gh * gw, junta

def media_celulas(a, rot, n):
    f = rot.ravel()
    q = np.maximum(np.bincount(f, minlength=n), 1)
    m = np.stack([np.bincount(f, a[..., k].ravel(), n) / q for k in range(3)], 1).astype(np.float32)
    return m[rot], m

# ---------------------------------------------------------------- estilos
# cada função recebe (imagem float RGB 0..1, tempo) e devolve a imagem
def aquarela(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    b = filtrar(a, ImageFilter.MedianFilter(max(3, int(7*u) | 1)))
    b = ondular(b, 6*u, 28*u, 3)
    borda = filtrar(bordas(b, 4), ImageFilter.GaussianBlur(2.5*u))
    b = mix(b, np.array([1, .98, .94], np.float32), 0.14)
    b *= 1 - 0.45 * borda[..., None]
    mancha = ruido(h, w, 90*u, 5) * 0.6 + ruido(h, w, 25*u, 6) * 0.4
    b = 1 - (1 - b) * (0.86 + 0.28 * mancha[..., None])
    return b * papel(h, w, 'fbf7ee', 0.14)

def giz_de_cera(a, t):
    h, w = a.shape[:2]; u = unid(h, w); v = int(t * 8) % 3
    b = ondular(a, 4*u, 16*u, 20 + v*2)
    b = saturar(b, 1.3)
    traco = ruido(h, w, max(2, 3*u), 30, cel_x=26*u)
    traco = np.roll(traco, (int(v*17*u), int(v*41*u)), (0, 1))
    grao = ruido(h, w, max(1.5, 2.5*u), 31)
    falha = smooth(0.52, 0.82, traco * 0.6 + grao * 0.4)
    pp = papel(h, w, 'f7f3e9', 0.10)
    s = mix(b, pp, falha * 0.75)
    linha = engrossar(smooth(0.2, 0.6, bordas(b)), 3*u) * (0.55 + 0.45*grao)
    return mix(s, cor('2e2430'), linha * 0.85)

def quadro_negro(a, t):
    h, w = a.shape[:2]; u = unid(h, w); v = int(t * 8) % 3
    b = ondular(a, 3*u, 12*u, 40 + v*2)
    lousa = cor('1f3b32') + (ruido(h, w, 220*u, 41) - 0.5)[..., None] * 0.09
    lousa += (smooth(0.55, 0.9, ruido(h, w, 40*u, 42, cel_x=260*u)) * 0.07)[..., None]
    giz = mix(saturar(b, 1.2), np.ones(3, np.float32), 0.35)
    grao = ruido(h, w, max(1.5, 2.5*u), 43)
    grao = np.roll(grao, v*13, 1)
    hach = ruido(h, w, max(2, 3*u), 44, cel_x=22*u)
    cheio = smooth(0.0, 0.8, lum(b)) * smooth(0.25, 0.75, grao*0.5 + hach*0.5) * 0.85
    s = mix(mix(lousa, saturar(b, 1.4), 0.4), giz, cheio * 0.75)
    linha = engrossar(smooth(0.15, 0.5, bordas(b)), 3*u) * smooth(0.15, 0.55, grao)
    return mix(s, cor('f2efe4'), linha * 0.95)

def lapis(a, t):
    h, w = a.shape[:2]; u = unid(h, w); v = int(t * 8) % 3
    b = ondular(a, 2.5*u, 14*u, 50 + v*2)
    l = lum(b)
    yy, xx = np.indices((h, w), np.float32)
    treme = ruido(h, w, 30*u, 51) * 9*u
    def hachura(sinal, passo):
        return smooth(0.35, 0.95, np.abs(np.sin((xx + sinal*yy + treme) * np.pi / (passo*u))))
    esc = 1 - l
    tom = hachura(1, 9) * smooth(0.25, 0.6, esc) * 0.55 + hachura(-1, 11) * smooth(0.55, 0.85, esc) * 0.5 + esc * 0.22
    linha = engrossar(smooth(0.1, 0.45, bordas(b)), 2*u)
    g = np.clip(tom + linha * 0.8, 0, 1) * (0.7 + 0.6 * ruido(h, w, max(1.5, 2*u), 52))
    s = mix(papel(h, w, 'f3efe6', 0.09), cor('35353c'), np.clip(g, 0, 1))
    return s * mix(np.ones(3, np.float32), saturar(b, 1.4) + 0.25, 0.22).clip(0, 1)

def quadrinhos(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    b = filtrar(a, ImageFilter.MedianFilter(3))
    b = saturar(np.clip((b - 0.5) * 1.15 + 0.54, 0, 1), 1.4)
    b = mix(b, np.round(b * 5) / 5, 0.45)   # cores chapadas sem faixas no céu
    yy, xx = np.indices((h, w), np.float32)
    p = max(4.0, 11*u)
    cx, cy = (xx + yy) * 0.7071, (xx - yy) * 0.7071
    d = np.hypot(np.mod(cx, p) - p/2, np.mod(cy, p) - p/2) / p
    esc = 1 - lum(a)
    ponto = smooth(0.0, 0.12, np.sqrt(np.clip(esc - 0.2, 0, 1)) * 0.52 - d)
    b *= 1 - 0.38 * ponto[..., None]
    linha = engrossar(smooth(0.32, 0.7, bordas(a)), 3*u)
    return mix(b * papel(h, w, 'f6ecd6', 0.09), cor('171216'), linha)

def cordel(a, t):
    """Xilogravura de cordel: preto entalhado, papel creme e um vermelho."""
    h, w = a.shape[:2]; u = unid(h, w)
    b = filtrar(a, ImageFilter.MedianFilter(3))
    l = lum(b)
    yy, xx = np.indices((h, w), np.float32)
    onda = yy + np.sin(xx / (38*u)) * 4*u + ruido(h, w, 60*u, 60) * 22*u
    fase = np.abs(np.mod(onda / (12*u), 1) - 0.5) * 2
    largura = np.clip((0.78 - l) * 1.7, 0, 1)
    tinta = smooth(-0.12, 0.12, largura - fase)
    tinta = np.maximum(tinta, smooth(0.26, 0.18, l))
    tinta = np.maximum(tinta, engrossar(smooth(0.2, 0.5, bordas(b)), 4*u))
    s = papel(h, w, 'eee3c8', 0.14)
    quente = smooth(0.18, 0.34, b[..., 0] - b[..., 2]) * smooth(0.2, 0.35, b[..., 0] - b[..., 1])
    s = mix(s, cor('b4432c'), quente * 0.9)
    falha = smooth(0.75, 0.95, ruido(h, w, max(2, 4*u), 61)) * 0.5
    return mix(s, cor('1c1714'), tinta * (1 - falha))

def vitral(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    rot, n, junta = celulas(h, w, max(6, int(38*u)), 0.9, 7)
    _, m = media_celulas(a, rot, n)
    m = np.clip(saturar(m, 1.55) * 1.08, 0, 1)
    veio = ruido(h, w, 14*u, 70, cel_x=44*u)
    s = m[rot] * (0.78 + 0.42 * veio)[..., None]
    s = mix(s, saturar(a, 1.4), 0.28)   # mantém rostos legíveis
    linha = engrossar(smooth(0.35, 0.75, bordas(a)), 3*u)
    chumbo = np.maximum(engrossar(junta, 3*u), linha)
    return mix(s, cor('15131a'), chumbo)

def mosaico(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    rot, n, junta = celulas(h, w, max(5, int(22*u)), 0.45, 9)
    _, m = media_celulas(a, rot, n)
    r = np.random.default_rng(80)
    m = np.clip(saturar(m, 1.2) + (r.random((n, 1), np.float32) - 0.5) * 0.24, 0, 1)
    s = mix(m[rot], a, 0.2)
    relevo = junta - np.roll(junta, (-2, -2), (0, 1))
    s = np.clip(s + relevo[..., None] * 0.14, 0, 1)
    return mix(s, cor('a8997d'), engrossar(junta, 3*u) * 0.9)

def pixel_art(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    k = max(2, round(7*u))
    p = u8(a).resize((w // k, h // k), Image.BOX)
    s = saturar(np.asarray(p, np.float32) / 255, 1.25)
    bayer = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16 - 0.47)
    ph, pw = s.shape[:2]
    bm = np.tile(bayer, (ph // 4 + 1, pw // 4 + 1))[:ph, :pw]
    s = np.round(np.clip(s + bm[..., None] * 0.11, 0, 1) * 6) / 6
    return np.asarray(u8(s).resize((w, h), Image.NEAREST), np.float32) / 255

def bordado(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    k = max(4, round(11*u))
    gh, gw = h // k + 1, w // k + 1
    p = np.asarray(u8(a).resize((gw, gh), Image.BOX), np.float32) / 255
    p = np.round(saturar(p, 1.3) * 20) / 20
    cores = np.repeat(np.repeat(p, k, 0), k, 1)[:h, :w]
    yy, xx = np.indices((h, w))
    fx, fy = ((xx % k) + 0.5) / k, ((yy % k) + 0.5) / k
    d1, d2 = np.abs(fx - fy), np.abs(fx + fy - 1)
    fio1 = smooth(0.42, 0.24, d1.astype(np.float32)); fio2 = smooth(0.42, 0.24, d2.astype(np.float32))
    pano = papel(h, w, 'e9dfc8', 0.12)
    furo = ((xx % k == 0) | (yy % k == 0)).astype(np.float32)
    pano = pano * (1 - 0.14 * furo)[..., None]
    s = mix(pano, cores * 0.72, fio1)
    return mix(s, np.clip(cores * 1.08 + 0.03, 0, 1), fio2)

def recorte_papel(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    b = ondular(a, 2.5*u, 9*u, 90)
    linha = smooth(0.14, 0.45, bordas(b))
    d = max(2, int(9*u))
    sombra = filtrar(np.roll(linha, (d, d), (0, 1)), ImageFilter.GaussianBlur(5*u))
    fibra = (ruido(h, w, max(1.5, 2*u), 91, cel_x=9*u) - 0.5) * 0.08 + (ruido(h, w, 30*u, 92) - 0.5) * 0.05
    s = b * (1 - np.clip(sombra * 1.6, 0, 0.45))[..., None]
    s = mix(s, np.array([1, .97, .92], np.float32), linha * 0.55)   # rasgado claro
    return s + fibra[..., None]

def cianotipo(a, t):
    h, w = a.shape[:2]; u = unid(h, w)
    l = np.clip((lum(a) - 0.5) * 1.25 + 0.5, 0, 1)
    l = np.clip(l + engrossar(smooth(0.18, 0.5, bordas(a)), 2*u) * 0.7, 0, 1)
    l = np.clip(l + (ruido(h, w, 120*u, 95) - 0.5) * 0.14 + (ruido(h, w, max(1.5, 2*u), 96) - 0.5) * 0.12, 0, 1)
    baixo = mix(cor('0b2247'), cor('2b63a0'), smooth(0.0, 0.55, l))
    return mix(baixo, cor('eef0e8'), smooth(0.5, 1.0, l))

def cinema_1930(a, t):
    h, w = a.shape[:2]; u = unid(h, w); q = int(t * 12)
    r = np.random.default_rng(1000 + q)
    l = np.clip((lum(a) - 0.5) * 1.2 + 0.52, 0, 1)
    dx, dy = int(r.integers(-2, 3) * u), int(r.integers(-3, 4) * u)
    l = np.roll(l, (dy, dx), (0, 1))
    grao = np.roll(ruido(h, w, max(1.5, 2.5*u), 100), (int(r.integers(h)), int(r.integers(w))), (0, 1))
    l = l * (0.93 + 0.09 * r.random()) + (grao - 0.5) * 0.22
    for _ in range(int(r.integers(1, 4))):
        x = int(r.integers(w - 4)); l[:, x:x + max(1, int(2*u))] += 0.22 * (1 if r.random() > 0.4 else -1)
    return np.clip(l, 0, 1)[..., None] * cor('f7f0e2')

def vhs(a, t):
    h, w = a.shape[:2]; u = unid(h, w); q = int(t * 30)
    r = np.random.default_rng(5000 + q)
    y = lum(a)
    macio = np.asarray(u8(a).resize((w // 4, h // 2), Image.BILINEAR).resize((w, h), Image.BILINEAR), np.float32) / 255
    croma = macio - lum(macio)[..., None]
    s = np.clip(y[..., None] * 0.92 + 0.05 + croma * 1.25, 0, 1)
    d = max(1, int(6*u))
    s[..., 0] = np.roll(s[..., 0], d, 1); s[..., 2] = np.roll(s[..., 2], -d, 1)
    s *= (1 - 0.16 * ((np.arange(h) // max(1, int(3*u))) % 2))[:, None, None]
    s += (r.random((h // 2 + 1, w // 2 + 1), np.float32).repeat(2, 0).repeat(2, 1)[:h, :w] - 0.5)[..., None] * 0.09
    faixa = int((t * 0.17 % 1) * h); alt = max(4, int(34*u))
    s[faixa:faixa + alt] = np.roll(s[faixa:faixa + alt], int(r.integers(4, 30) * u), 1) + 0.07
    return s

# nome: (função, fps do desenho ou None, atinge também os textos)
ESTILOS = {
    'normal':        (None,          None, False),
    'aquarela':      (aquarela,      None, False),
    'giz_de_cera':   (giz_de_cera,   12,   False),
    'quadro_negro':  (quadro_negro,  12,   False),
    'lapis':         (lapis,         12,   False),
    'quadrinhos':    (quadrinhos,    None, False),
    'cordel':        (cordel,        None, False),
    'vitral':        (vitral,        None, False),
    'mosaico':       (mosaico,       None, False),
    'bordado':       (bordado,       None, False),
    'pixel_art':     (pixel_art,     12,   False),
    'recorte_papel': (recorte_papel, 12,   False),
    'cianotipo':     (cianotipo,     None, False),
    'cinema_1930':   (cinema_1930,   12,   True),
    'vhs':           (vhs,           None, True),
}
ENTRADAS = ['corte', 'pintando']

# ---------------------------------------------------------------- aplicação
def ler(surf):
    surf.flush()
    h, w = surf.get_height(), surf.get_width()
    bgra = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride() // 4, 4)
    return bgra[:, :w]

def aplicar(surf, nome, t):
    """Aplica o estilo dentro da própria superfície do cairo."""
    fn = ESTILOS[nome][0]
    if fn is None: return
    v = ler(surf)
    a = v[..., 2::-1].astype(np.float32) / 255
    s = np.clip(fn(a, t), 0, 1)
    v[..., 2::-1] = (s * 255 + 0.5).astype(np.uint8)
    surf.mark_dirty()

def pintando(surf, k):
    """Entrada de cena: o desenho vai surgindo em pinceladas sobre o papel (k de 0 a 1)."""
    if k >= 1: return
    v = ler(surf)
    h, w = v.shape[:2]; u = unid(h, w)
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    ordem = 0.45 * ruido(h, w, 130*u, 200) + 0.25 * ruido(h, w, 14*u, 201, cel_x=110*u) + 0.3 * x
    m = smooth(ordem - 0.08, ordem + 0.08, np.float32(k * 1.16 - 0.08))[..., None]
    base = papel(h, w, 'f4efe2', 0.09)[..., ::-1] * 255
    v[..., :3] = (base + (v[..., :3] - base) * m).astype(np.uint8)
    surf.mark_dirty()
