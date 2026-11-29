#!/usr/bin/env python3
"""
Прямая сборка чистого бинарного модуля WebAssembly 1.0 + SIMD 128-bit (mpm.wasm)
на уровне сырых байтов опкодов W3C — без компиляторов, 0 импортов.

Реализует полноценный 2D MLS-MPM (Moving Least Squares Material Point Method,
Hu et al. SIGGRAPH 2018 / Disney) для несжимаемой жидкости с настраиваемой вязкостью:
- Квадратичный B-сплайн 3x3 (непрерывность C1 -> 0% видимой сетки!)
- 2-проходный P2G: гладкая плотность + уравнение состояния воды (Tait EOS) с мягким
  поверхностным натяжением + честный тензор вязкости (Навье-Стокс) + аффинный перенос APIC
- Обновление сетки: гравитация, тряска, интерактивная лопатка-палец, мягкие стенки
- G2P 3x3: восстановление скорости и аффинной матрицы вращения C (2x2) + интеграция позиции
- Сверхбыстрый 128-бит SIMD-рендер честных HD-точек через 256-цветную L1-палитру (без sqrt).
"""

import json
import os
import struct


def uleb(n: int) -> bytes:
    assert n >= 0
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and (b & 0x40) == 0) or (n == -1 and (b & 0x40) != 0):
            out.append(b)
            break
        out.append(b | 0x80)
    return bytes(out)


def f32_bytes(v: float) -> bytes:
    return struct.pack("<f", v)


def vec(items: list[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb(len(payload)) + payload


# --- Сырые опкоды W3C WebAssembly 1.0 ---
I32  = 0x7F
I64  = 0x7E
F32  = 0x7D
V128 = 0x7B
VOID = 0x40

def loop(bt=VOID): return bytes([0x03, bt])
def if_(bt=VOID):  return bytes([0x04, bt])
ELSE   = b"\x05"
END    = b"\x0B"
def br_if(d):      return b"\x0D" + uleb(d)
def call(idx):     return b"\x10" + uleb(idx)
SELECT = b"\x1B"

def lget(i): return b"\x20" + uleb(i)
def lset(i): return b"\x21" + uleb(i)
def ltee(i): return b"\x22" + uleb(i)
def gget(i): return b"\x23" + uleb(i)
def gset(i): return b"\x24" + uleb(i)

def i32_load(off=0):     return b"\x28\x02" + uleb(off)
def i64_load(off=0):     return b"\x29\x03" + uleb(off)
def f32_load(off=0):     return b"\x2A\x02" + uleb(off)
def i32_store(off=0):    return b"\x36\x02" + uleb(off)
def i64_store_a2(off=0): return b"\x37\x02" + uleb(off)
def i64_store_a3(off=0): return b"\x37\x03" + uleb(off)
def f32_store(off=0):    return b"\x38\x02" + uleb(off)

def i32_const(n): return b"\x41" + sleb(n)
def i64_const(n): return b"\x42" + sleb(n)
def f32_const(x): return b"\x43" + f32_bytes(x)

I32_EQZ   = b"\x45"
I32_EQ    = b"\x46"
I32_LT_S  = b"\x48"
I32_GT_S  = b"\x4A"
I32_LE_S  = b"\x4C"
I32_GE_S  = b"\x4E"

F32_LT    = b"\x5D"
F32_GT    = b"\x5E"

I32_ADD   = b"\x6A"
I32_SUB   = b"\x6B"
I32_MUL   = b"\x6C"
I32_AND   = b"\x71"
I32_OR    = b"\x72"
I32_XOR   = b"\x73"
I32_SHL   = b"\x74"
I32_SHR_U = b"\x76"

I64_OR    = b"\x84"
I64_SHL   = b"\x86"

F32_ABS   = b"\x8B"
F32_NEG   = b"\x8C"
F32_SQRT  = b"\x91"
F32_ADD   = b"\x92"
F32_SUB   = b"\x93"
F32_MUL   = b"\x94"
F32_DIV   = b"\x95"
F32_MIN   = b"\x96"
F32_MAX   = b"\x97"

I32_TRUNC_F32_S  = b"\xA8"
I64_EXTEND_I32_U = b"\xAD"
F32_CONV_I32_S   = b"\xB2"

# --- Сырые опкоды W3C WebAssembly SIMD 128-bit (0xFD + uleb128) ---
def simd(code: int) -> bytes:
    return b"\xFD" + uleb(code)

def v128_load(off=0):  return simd(0) + b"\x04" + uleb(off)
def v128_store(off=0): return simd(11) + b"\x04" + uleb(off)
def v128_const_zero(): return simd(12) + b"\x00" * 16

I32X4_SPLAT    = simd(17)   # 0x11
F32X4_SPLAT    = simd(19)   # 0x13
def i32x4_extract(lane: int): return simd(27) + bytes([lane])

I32X4_SHL      = simd(171)  # 0xAB
I32X4_ADD      = simd(174)  # 0xAE
I32X4_MUL      = simd(181)  # 0xB5
I32X4_MIN_S    = simd(182)  # 0xB6
I32X4_MAX_S    = simd(184)  # 0xB8

F32X4_ADD      = simd(228)  # 0xE4 0x01
F32X4_SUB      = simd(229)  # 0xE5 0x01
F32X4_MUL      = simd(230)  # 0xE6 0x01
F32X4_MIN      = simd(232)  # 0xE8 0x01
I32X4_TRUNC_SAT_F32X4_S = simd(248)  # 0xF8 0x01


# --- Карта линейной памяти (192 страницы = 12.0 МБ, всё выровнено на 64 КБ / 16 Б) ---
ADDR_PAL  = 0x001000  # 256 * u64 (2 КБ в L1-кэше: пары [col, col] для мгновенного 2x2 рендера)
ADDR_RGBA = 0x010000  # до 786 432 * u32 (3 МБ, HD-экран)

# SoA массивы до 262 144 частиц (по 1 МБ каждый)
ADDR_PX   = 0x310000
ADDR_PY   = 0x410000
ADDR_PVX  = 0x510000
ADDR_PVY  = 0x610000
ADDR_C00  = 0x710000
ADDR_C01  = 0x810000
ADDR_C10  = 0x910000
ADDR_C11  = 0xA10000

# Гладкая MPM-сетка (до 32 768 ячеек, по 128 КБ на слой)
ADDR_GM   = 0xB10000  # гладкая масса (для нормировки импульса)
ADDR_GVX  = 0xB30000  # импульс / скорость X
ADDR_GVY  = 0xB50000  # импульс / скорость Y
ADDR_GD   = 0xB70000  # зеркальная плотность у стенок (1.000 ровно до самого края!)

MEMORY_PAGES = 192  # 12.0 МБ

# Глобалы
G_NX        = 0
G_NY        = 1
G_RW        = 2
G_RH        = 3
G_N         = 4
G_RNG       = 5
G_REST_DENS = 6  # f32: равновесная плотность воды на ячейку
G_BG_U32    = 7  # i32: цвет фона

# Индексы функций
FN_RAND        = 0  # () -> i32
FN_SET_PALETTE = 1  # (style: i32) -> ()
FN_INIT        = 2  # (nx, ny, rw, rh, n, fill_mode, style) -> ()
FN_IMPULSE     = 3  # (cx, cy, rad, strength) -> ()
FN_STEP_MPM    = 4  # (gx, gy, dt, stiff, visc, damp, tx, ty, tvx, tvy, trad, tactive) -> ()
FN_RENDER      = 5  # (dot_mode: i32) -> ()


def encode_func(locals_spec: list[tuple[int, int]], body_parts: list[bytes]) -> bytes:
    loc_bytes = vec([uleb(count) + bytes([vtype]) for count, vtype in locals_spec])
    body = loc_bytes + b"".join(body_parts) + END
    return uleb(len(body)) + body


def clamp01() -> bytes:
    return f32_const(0.0) + F32_MAX + f32_const(1.0) + F32_MIN


def build_module() -> tuple[bytes, dict]:
    def ftype(params, results):
        return b"\x60" + uleb(len(params)) + bytes(params) + uleb(len(results)) + bytes(results)

    types = [
        ftype([], [I32]),                                                           # t0: rand
        ftype([I32], []),                                                           # t1: set_palette
        ftype([I32, I32, I32, I32, I32, I32, I32], []),                             # t2: init
        ftype([F32, F32, F32, F32], []),                                            # t3: impulse
        ftype([F32, F32, F32, F32, F32, F32, F32, F32, F32, F32, F32, I32], []),    # t4: step_mpm
        ftype([I32], []),                                                           # t5: render
    ]
    sec_type = section(0x01, vec(types))
    sec_func = section(0x03, vec([uleb(i) for i in range(6)]))
    sec_mem = section(0x05, vec([b"\x00" + uleb(MEMORY_PAGES)]))

    def mut_i32_g(v: int) -> bytes:
        return bytes([I32, 0x01]) + i32_const(v) + END

    def mut_f32_g(v: float) -> bytes:
        return bytes([F32, 0x01]) + f32_const(v) + END

    sec_global = section(0x06, vec([
        mut_i32_g(80),
        mut_i32_g(140),
        mut_i32_g(540),
        mut_i32_g(960),
        mut_i32_g(100000),
        mut_i32_g(0x13579BDF),
        mut_f32_g(12.0),
        mut_i32_g(-15726588),
    ]))

    def exp(name: str, kind: int, idx: int) -> bytes:
        nb = name.encode("ascii")
        return uleb(len(nb)) + nb + bytes([kind]) + uleb(idx)

    sec_export = section(0x07, vec([
        exp("memory",      0x02, 0),
        exp("set_palette", 0x00, FN_SET_PALETTE),
        exp("init",        0x00, FN_INIT),
        exp("impulse",     0x00, FN_IMPULSE),
        exp("step",        0x00, FN_STEP_MPM),
        exp("render",      0x00, FN_RENDER),
    ]))

    # =========================================================================
    # FN 0: rand() -> i32 (Xorshift32)
    # =========================================================================
    fn0 = encode_func([(1, I32)], [
        gget(G_RNG), lset(0),
        lget(0), lget(0), i32_const(13), I32_SHL,   I32_XOR, lset(0),
        lget(0), lget(0), i32_const(17), I32_SHR_U, I32_XOR, lset(0),
        lget(0), lget(0), i32_const(5),  I32_SHL,   I32_XOR, ltee(0),
        gset(G_RNG),
        lget(0),
    ])

    # =========================================================================
    # FN 1: set_palette(style: i32)
    # 256-цветная LUT-палитра скорости (64-битные пары [col, col] для мгновенного 2x2 рендера)
    # =========================================================================
    fn1 = encode_func([(1, I32), (5, F32), (1, I64)], [
        lget(0), i32_const(3), I32_EQ,
        if_(I32), i32_const(-16447214),  # #120905 мёд/золото
        ELSE,
            lget(0), i32_const(2), I32_EQ,
            if_(I32), i32_const(-15987699),  # #0d0c0c графит ртути
            ELSE, i32_const(-15726588),      # #040810 глубокий океан
            END,
        END,
        gset(G_BG_U32),

        i32_const(0), lset(1),
        loop(),
            lget(1), F32_CONV_I32_S, f32_const(1.0 / 255.0), F32_MUL, F32_SQRT, ltee(2),
            lget(2), F32_MUL, lset(3),

            lget(0), i32_const(0), I32_EQ,
            if_(),
                # 0: Вода (глубокий сапфир -> чистый аквамарин -> белый прибой)
                f32_const(0.05), lget(2), f32_const(0.18), F32_MUL, F32_ADD, lget(3), f32_const(0.77), F32_MUL, F32_ADD, lset(4),
                f32_const(0.32), lget(2), f32_const(0.62), F32_MUL, F32_ADD, lget(3), f32_const(0.06), F32_MUL, F32_ADD, lset(5),
                f32_const(0.84), lget(2), f32_const(0.16), F32_MUL, F32_ADD, lset(6),
            ELSE,
                lget(0), i32_const(1), I32_EQ,
                if_(),
                    # 1: Био-океан / ультрамарин -> циан -> яркая мята-белый
                    f32_const(0.06), lget(3), f32_const(0.88), F32_MUL, F32_ADD, lset(4),
                    f32_const(0.16), lget(2), f32_const(0.82), F32_MUL, F32_ADD, lset(5),
                    f32_const(0.66), lget(2), f32_const(0.34), F32_MUL, F32_ADD, lset(6),
                ELSE,
                    lget(0), i32_const(2), I32_EQ,
                    if_(),
                        # 2: Жидкая ртуть (сталь -> яркое серебро -> хром)
                        f32_const(0.30), lget(2), f32_const(0.68), F32_MUL, F32_ADD, lset(4),
                        f32_const(0.34), lget(2), f32_const(0.65), F32_MUL, F32_ADD, lset(5),
                        f32_const(0.42), lget(2), f32_const(0.58), F32_MUL, F32_ADD, lset(6),
                    ELSE,
                        # 3: Янтарный мёд / расплавленное золото
                        f32_const(0.76), lget(2), f32_const(0.24), F32_MUL, F32_ADD, lset(4),
                        f32_const(0.30), lget(2), f32_const(0.60), F32_MUL, F32_ADD, lget(3), f32_const(0.10), F32_MUL, F32_ADD, lset(5),
                        f32_const(0.03), lget(2), f32_const(0.15), F32_MUL, F32_ADD, lget(3), f32_const(0.76), F32_MUL, F32_ADD, lset(6),
                    END,
                END,
            END,

            lget(1), i32_const(3), I32_SHL,
            i32_const(-16777216),
            lget(6), clamp01(), f32_const(255.0), F32_MUL, I32_TRUNC_F32_S, i32_const(16), I32_SHL, I32_OR,
            lget(5), clamp01(), f32_const(255.0), F32_MUL, I32_TRUNC_F32_S, i32_const(8),  I32_SHL, I32_OR,
            lget(4), clamp01(), f32_const(255.0), F32_MUL, I32_TRUNC_F32_S, I32_OR,
            I64_EXTEND_I32_U, ltee(7), lget(7), i64_const(32), I64_SHL, I64_OR,
            i64_store_a3(ADDR_PAL),

            lget(1), i32_const(1), I32_ADD, ltee(1),
            i32_const(256), I32_LT_S, br_if(0),
        END,
    ])

    # =========================================================================
    # FN 2: init(nx, ny, rw, rh, n_particles, fill_mode, style)
    # Строго симметричная внутренняя область [2.5 .. nx-3.5] x [2.5 .. ny-3.5]:
    # левая стенка между узлами 2 и 3, правая ровно между nx-4 и nx-3!
    # params: 0=nx, 1=ny, 2=rw, 3=rh, 4=n, 5=fill_mode, 6=style
    # locals i32: 7=i, 8=off, 9=n4
    # locals f32: 10=fx, 11=fy, 12=iw, 13=ih, 14=r1, 15=r2
    # =========================================================================
    fn2 = encode_func([(3, I32), (6, F32)], [
        lget(4), i32_const(-4), I32_AND, ltee(9), gset(G_N),
        lget(0), gset(G_NX),
        lget(1), gset(G_NY),
        lget(2), gset(G_RW),
        lget(3), gset(G_RH),
        lget(6), call(FN_SET_PALETTE),

        # Внутренняя ширина и высота контейнера: (nx - 6), (ny - 6)
        lget(0), F32_CONV_I32_S, f32_const(6.0), F32_SUB, lset(12),
        lget(1), F32_CONV_I32_S, f32_const(6.0), F32_SUB, lset(13),

        # Равновесная плотность воды: N / (0.43 * iw * ih) — вода займёт ровно ~43% сосуда!
        lget(9), F32_CONV_I32_S,
        lget(12), lget(13), F32_MUL, f32_const(0.43), F32_MUL,
        F32_DIV, f32_const(1.5), F32_MAX,
        gset(G_REST_DENS),

        # Спавн n4 частиц с нулевой скоростью и нулевой аффинной матрицей C
        i32_const(0), lset(7),
        loop(),
            call(FN_RAND), i32_const(0xFFFF), I32_AND, F32_CONV_I32_S, f32_const(1.0 / 65536.0), F32_MUL, lset(14),
            call(FN_RAND), i32_const(0xFFFF), I32_AND, F32_CONV_I32_S, f32_const(1.0 / 65536.0), F32_MUL, lset(15),

            lget(5), i32_const(0), I32_EQ,
            if_(),
                # 0: Прорыв дамбы (66% ширины x 65% высоты = 42.9% объёма -> живая волна без захлопывания пузыря!)
                f32_const(2.5), lget(14), lget(12), f32_const(0.66), F32_MUL, F32_MUL, F32_ADD, lset(10),
                f32_const(2.5), lget(13), F32_ADD, lget(15), lget(13), f32_const(0.65), F32_MUL, F32_MUL, F32_SUB, lset(11),
            ELSE,
                lget(5), i32_const(1), I32_EQ,
                if_(),
                    # 1: Бассейн снизу (вся ширина x 43% высоты)
                    f32_const(2.5), lget(14), lget(12), F32_MUL, F32_ADD, lset(10),
                    f32_const(2.5), lget(13), F32_ADD, lget(15), lget(13), f32_const(0.43), F32_MUL, F32_MUL, F32_SUB, lset(11),
                ELSE,
                    # 2: Падающий блок сверху (сочный всплеск!)
                    f32_const(2.5), lget(12), f32_const(0.18), lget(14), f32_const(0.64), F32_MUL, F32_ADD, F32_MUL, F32_ADD, lset(10),
                    f32_const(2.5), lget(13), f32_const(0.06), lget(15), f32_const(0.67), F32_MUL, F32_ADD, F32_MUL, F32_ADD, lset(11),
                END,
            END,

            lget(7), i32_const(2), I32_SHL, ltee(8),
            lget(10), f32_store(ADDR_PX),
            lget(8), lget(11), f32_store(ADDR_PY),
            lget(8), f32_const(0.0), f32_store(ADDR_PVX),
            lget(8), f32_const(0.0), f32_store(ADDR_PVY),
            lget(8), f32_const(0.0), f32_store(ADDR_C00),
            lget(8), f32_const(0.0), f32_store(ADDR_C01),
            lget(8), f32_const(0.0), f32_store(ADDR_C10),
            lget(8), f32_const(0.0), f32_store(ADDR_C11),

            lget(7), i32_const(1), I32_ADD, ltee(7),
            lget(9), I32_LT_S, br_if(0),
        END,
    ])

    # =========================================================================
    # FN 3: impulse(cx, cy, rad, strength) — SIMD волновой толчок (без центрифужной дыры!)
    # =========================================================================
    fn3 = encode_func([(2, I32), (7, V128)], [
        gget(G_N), i32_const(2), I32_SHL, lset(5),
        lget(0), F32X4_SPLAT, lset(6),
        lget(1), F32X4_SPLAT, lset(7),
        lget(3), f32_const(0.010), F32_MUL, F32X4_SPLAT, lset(8),
        lget(3), f32_const(-0.52), F32_MUL, F32X4_SPLAT, lset(9),
        lget(3), f32_const(0.62),  F32_MUL, F32X4_SPLAT, lset(12),

        i32_const(0), lset(4),
        loop(),
            lget(4), v128_load(ADDR_PX), lget(6), F32X4_SUB, lset(10),
            lget(4), v128_load(ADDR_PY), lget(7), F32X4_SUB, lset(11),
            lget(4), lget(4), v128_load(ADDR_PVX), lget(12), lget(11), lget(8), F32X4_MUL, F32X4_ADD, F32X4_ADD, v128_store(ADDR_PVX),
            lget(4), lget(4), v128_load(ADDR_PVY), lget(9),  lget(10), lget(8), F32X4_MUL, F32X4_SUB, F32X4_ADD, v128_store(ADDR_PVY),

            lget(4), i32_const(16), I32_ADD, ltee(4),
            lget(5), I32_LT_S, br_if(0),
        END,
    ])

    # =========================================================================
    # FN 4: step_mpm(gx, gy, dt, stiff, visc, damp, tx, ty, tvx, tvy, trad, tactive)
    # Полноценный 2D MLS-MPM с квадратичным B-сплайном 3x3 (Hu et al. 2018):
    #   1) SIMD-обнуление сетки (ADDR_GM, ADDR_GVX, ADDR_GVY)
    #   2) P2G Pass 1: гладкий 3x3 колокол массы в ADDR_GM
    #   3) P2G Pass 2: чтение гладкой плотности -> давление Tait EOS + тензор вязкости
    #                  + аффинный перенос APIC -> 3x3 импульс в ADDR_GVX, ADDR_GVY
    #   4) Grid Update: нормализация, гравитация/тряска, палец-лопатка, гладкие стенки
    #   5) G2P 3x3: сбор новой скорости, аффинной матрицы C (вихри!), интеграция позиции
    #
    # params:
    #   0=gx, 1=gy, 2=dt, 3=stiff, 4=visc, 5=damp,
    #   6=tx, 7=ty, 8=tvx, 9=tvy, 10=trad, 11=tactive(i32)
    # locals i32:
    #   12=nx, 13=ny, 14=cells_bytes, 15=n_bytes, 16=p_off, 17=bx, 18=by,
    #   19=row0, 20=row1, 21=row2, 22=row_b, 23=i, 24=j, 25=off, 26=nx3, 27=ny3
    # locals f32:
    #   28=x, 29=y, 30=vx, 31=vy, 32=fx, 33=fy,
    #   34=wx0, 35=wx1, 36=wx2, 37=wy0, 38=wy1, 39=wy2,
    #   40=dx0, 41=dx1, 42=dx2, 43=dy0, 44=dy1, 45=dy2,
    #   46=c00, 47=c01, 48=c10, 49=c11,
    #   50=a00, 51=a01, 52=a10, 53=a11,
    #   54=dens, 55=press, 56=w, 57=gvx, 58=gvy,
    #   59=inv_rest, 60=neg_4dt, 61=min_pos, 62=max_x, 63=max_y, 64=trad2, 65=tmp
    # locals v128:
    #   66=vzero
    # =========================================================================

    def compute_bspline_weights() -> bytes:
        """
        Из x(28), y(29) вычисляет:
        bx(17)=trunc(x-0.5), by(18)=trunc(y-0.5),
        fx(32)=x-bx, fy(33)=y-by,
        wx0..wx2 (34..36), wy0..wy2 (37..39),
        row0..row2 (19..21) — байтовые адреса 3 строк сетки начиная с (bx, by+0..2).
        """
        return b"".join([
            lget(28), f32_const(0.5), F32_SUB, I32_TRUNC_F32_S, ltee(17),
            F32_CONV_I32_S, lget(28), F32_SUB, F32_NEG, lset(32),  # fx = x - bx

            lget(29), f32_const(0.5), F32_SUB, I32_TRUNC_F32_S, ltee(18),
            F32_CONV_I32_S, lget(29), F32_SUB, F32_NEG, lset(33),  # fy = y - by

            # wx0 = 0.5*(1.5 - fx)^2, wx1 = 0.75 - (fx - 1)^2, wx2 = 0.5*(fx - 0.5)^2
            f32_const(1.5), lget(32), F32_SUB, ltee(65), lget(65), F32_MUL, f32_const(0.5), F32_MUL, lset(34),
            f32_const(0.75), lget(32), f32_const(1.0), F32_SUB, ltee(65), lget(65), F32_MUL, F32_SUB, lset(35),
            lget(32), f32_const(0.5), F32_SUB, ltee(65), lget(65), F32_MUL, f32_const(0.5), F32_MUL, lset(36),

            # wy0, wy1, wy2
            f32_const(1.5), lget(33), F32_SUB, ltee(65), lget(65), F32_MUL, f32_const(0.5), F32_MUL, lset(37),
            f32_const(0.75), lget(33), f32_const(1.0), F32_SUB, ltee(65), lget(65), F32_MUL, F32_SUB, lset(38),
            lget(33), f32_const(0.5), F32_SUB, ltee(65), lget(65), F32_MUL, f32_const(0.5), F32_MUL, lset(39),

            # row0 = ((by * nx + bx) << 2), row1 = row0 + row_b, row2 = row1 + row_b
            lget(18), lget(12), I32_MUL, lget(17), I32_ADD, i32_const(2), I32_SHL, ltee(19),
            lget(22), I32_ADD, ltee(20),
            lget(22), I32_ADD, lset(21),
        ])

    def compute_dpos() -> bytes:
        # dx0 = 0 - fx, dx1 = 1 - fx, dx2 = 2 - fx; dy0 = 0 - fy, dy1 = 1 - fy, dy2 = 2 - fy
        return b"".join([
            lget(32), F32_NEG, lset(40),
            f32_const(1.0), lget(32), F32_SUB, lset(41),
            f32_const(2.0), lget(32), F32_SUB, lset(42),
            lget(33), F32_NEG, lset(43),
            f32_const(1.0), lget(33), F32_SUB, lset(44),
            f32_const(2.0), lget(33), F32_SUB, lset(45),
        ])

    def splat_mass_3x3() -> bytes:
        parts = []
        for ry, row_loc, wy_loc in [(0, 19, 37), (1, 20, 38), (2, 21, 39)]:
            for rx, wx_loc in [(0, 34), (1, 35), (2, 36)]:
                off_add = rx * 4
                parts.append(b"".join([
                    lget(row_loc),
                    lget(row_loc), f32_load(ADDR_GM + off_add),
                    lget(wx_loc), lget(wy_loc), F32_MUL, F32_ADD,
                    f32_store(ADDR_GM + off_add),
                ]))
        return b"".join(parts)

    def gather_density_3x3() -> bytes:
        parts = [f32_const(0.0)]
        for ry, row_loc, wy_loc in [(0, 19, 37), (1, 20, 38), (2, 21, 39)]:
            for rx, wx_loc in [(0, 34), (1, 35), (2, 36)]:
                off_add = rx * 4
                parts.append(b"".join([
                    lget(row_loc), f32_load(ADDR_GD + off_add),
                    lget(wx_loc), lget(wy_loc), F32_MUL, F32_MUL, F32_ADD,
                ]))
        parts.append(lset(54))  # dens
        return b"".join(parts)

    def p2g_momentum_3x3() -> bytes:
        parts = []
        for ry, row_loc, wy_loc, dy_loc in [(0, 19, 37, 43), (1, 20, 38, 44), (2, 21, 39, 45)]:
            for rx, wx_loc, dx_loc in [(0, 34, 40), (1, 35, 41), (2, 36, 42)]:
                off_add = rx * 4
                parts.append(b"".join([
                    lget(wx_loc), lget(wy_loc), F32_MUL, lset(56),  # w
                    # grid_vx += w * (vx + a00 * dx + a01 * dy)
                    lget(row_loc),
                    lget(row_loc), f32_load(ADDR_GVX + off_add),
                    lget(56),
                    lget(30),
                    lget(50), lget(dx_loc), F32_MUL, F32_ADD,
                    lget(51), lget(dy_loc), F32_MUL, F32_ADD,
                    F32_MUL, F32_ADD,
                    f32_store(ADDR_GVX + off_add),
                    # grid_vy += w * (vy + a10 * dx + a11 * dy)
                    lget(row_loc),
                    lget(row_loc), f32_load(ADDR_GVY + off_add),
                    lget(56),
                    lget(31),
                    lget(52), lget(dx_loc), F32_MUL, F32_ADD,
                    lget(53), lget(dy_loc), F32_MUL, F32_ADD,
                    F32_MUL, F32_ADD,
                    f32_store(ADDR_GVY + off_add),
                ]))
        return b"".join(parts)

    def g2p_3x3() -> bytes:
        # Обнуляем накопление новой скорости (30, 31) и матрицы B (46..49)
        parts = [
            f32_const(0.0), lset(30), f32_const(0.0), lset(31),
            f32_const(0.0), lset(46), f32_const(0.0), lset(47),
            f32_const(0.0), lset(48), f32_const(0.0), lset(49),
        ]
        for ry, row_loc, wy_loc, dy_loc in [(0, 19, 37, 43), (1, 20, 38, 44), (2, 21, 39, 45)]:
            for rx, wx_loc, dx_loc in [(0, 34, 40), (1, 35, 41), (2, 36, 42)]:
                off_add = rx * 4
                parts.append(b"".join([
                    lget(wx_loc), lget(wy_loc), F32_MUL, lset(56),              # w
                    lget(row_loc), f32_load(ADDR_GVX + off_add), lget(56), F32_MUL, ltee(57),  # w*gvx
                    lget(30), F32_ADD, lset(30),
                    lget(row_loc), f32_load(ADDR_GVY + off_add), lget(56), F32_MUL, ltee(58),  # w*gvy
                    lget(31), F32_ADD, lset(31),
                    # B += (w*gv) outer dpos
                    lget(46), lget(57), lget(dx_loc), F32_MUL, F32_ADD, lset(46),
                    lget(47), lget(57), lget(dy_loc), F32_MUL, F32_ADD, lset(47),
                    lget(48), lget(58), lget(dx_loc), F32_MUL, F32_ADD, lset(48),
                    lget(49), lget(58), lget(dy_loc), F32_MUL, F32_ADD, lset(49),
                ]))
        return b"".join(parts)

    fn4 = encode_func([(16, I32), (38, F32), (1, V128)], [
        gget(G_NX), ltee(12), i32_const(2), I32_SHL, lset(22),   # row_b = nx * 4
        gget(G_NY), lset(13),
        lget(12), lget(13), I32_MUL, i32_const(2), I32_SHL, lset(14),  # cells_bytes
        gget(G_N), i32_const(2), I32_SHL, lset(15),              # n_bytes
        lget(12), i32_const(3), I32_SUB, lset(26),               # nx - 3
        lget(13), i32_const(3), I32_SUB, lset(27),               # ny - 3

        f32_const(1.0), gget(G_REST_DENS), F32_DIV, lset(59),    # inv_rest
        f32_const(-4.0), lget(2), F32_MUL, lset(60),             # -4 * dt (множитель MLS-MPM!)
        f32_const(2.5), lset(61),                                # min_pos (ровно между узлами 2 и 3)
        lget(12), F32_CONV_I32_S, f32_const(3.5), F32_SUB, lset(62),  # max_x (ровно между nx-4 и nx-3)
        lget(13), F32_CONV_I32_S, f32_const(3.5), F32_SUB, lset(63),  # max_y (ровно между ny-4 и ny-3)
        lget(10), lget(10), F32_MUL, lset(64),                   # trad^2

        # 1) SIMD-обнуление сетки (16 байт/такт)
        v128_const_zero(), lset(66),
        i32_const(0), lset(25),
        loop(),
            lget(25), lget(66), v128_store(ADDR_GM),
            lget(25), lget(66), v128_store(ADDR_GVX),
            lget(25), lget(66), v128_store(ADDR_GVY),
            lget(25), i32_const(16), I32_ADD, ltee(25),
            lget(14), I32_LT_S, br_if(0),
        END,

        # 2) P2G Pass 1: гладкий 3x3 колокол массы в ADDR_GM (непрерывность C1 -> 0% сетки!)
        i32_const(0), lset(16),
        loop(),
            lget(16), f32_load(ADDR_PX), lset(28),
            lget(16), f32_load(ADDR_PY), lset(29),
            compute_bspline_weights(),
            splat_mass_3x3(),

            lget(16), i32_const(4), I32_ADD, ltee(16),
            lget(15), I32_LT_S, br_if(0),
        END,

        # 2b) Зеркальная плотность у стенок ADDR_GD: убирает дефицит массы на границах и в углах
        # (1/6 + 5/6 = 1.000 ровно до самого края -> ноль чёрных щелей вдоль стенок и дна!)
        i32_const(0), lset(25),
        loop(),
            lget(25), lget(25), v128_load(ADDR_GM), v128_store(ADDR_GD),
            lget(25), i32_const(16), I32_ADD, ltee(25),
            lget(14), I32_LT_S, br_if(0),
        END,
        # Зеркалирование X-стенок (узлы 2<->3 и nx-4<->nx-3) по всем строкам
        i32_const(0), lset(24),
        i32_const(0), lset(25),
        loop(),
            lget(25), f32_load(ADDR_GD + 8), lget(25), f32_load(ADDR_GD + 12), F32_ADD, lset(65),
            lget(25), lget(65), f32_store(ADDR_GD + 8),
            lget(25), lget(65), f32_store(ADDR_GD + 12),

            lget(25), lget(22), I32_ADD, i32_const(16), I32_SUB, ltee(19),
            f32_load(ADDR_GD), lget(19), f32_load(ADDR_GD + 4), F32_ADD, lset(65),
            lget(19), lget(65), f32_store(ADDR_GD),
            lget(19), lget(65), f32_store(ADDR_GD + 4),

            lget(25), lget(22), I32_ADD, lset(25),
            lget(24), i32_const(1), I32_ADD, ltee(24),
            lget(13), I32_LT_S, br_if(0),
        END,
        # Зеркалирование Y-стенок (строки 2<->3 и ny-4<->ny-3) по всем столбцам
        lget(22), i32_const(2), I32_MUL, lset(19),
        lget(22), i32_const(3), I32_MUL, lset(20),
        lget(14), lget(22), i32_const(4), I32_MUL, I32_SUB, lset(21),
        lget(14), lget(22), i32_const(3), I32_MUL, I32_SUB, lset(17),
        i32_const(0), lset(25),
        loop(),
            lget(19), lget(25), I32_ADD, ltee(18), f32_load(ADDR_GD),
            lget(20), lget(25), I32_ADD, ltee(23), f32_load(ADDR_GD), F32_ADD, lset(65),
            lget(18), lget(65), f32_store(ADDR_GD),
            lget(23), lget(65), f32_store(ADDR_GD),

            lget(21), lget(25), I32_ADD, ltee(18), f32_load(ADDR_GD),
            lget(17), lget(25), I32_ADD, ltee(23), f32_load(ADDR_GD), F32_ADD, lset(65),
            lget(18), lget(65), f32_store(ADDR_GD),
            lget(23), lget(65), f32_store(ADDR_GD),

            lget(25), i32_const(4), I32_ADD, ltee(25),
            lget(22), I32_LT_S, br_if(0),
        END,

        # 3) P2G Pass 2: несжимаемое давление EOS + объёмное гашение ряби + вязкость Навье-Стокса + APIC
        i32_const(0), lset(16),
        loop(),
            lget(16), f32_load(ADDR_PX),  lset(28),
            lget(16), f32_load(ADDR_PY),  lset(29),
            lget(16), f32_load(ADDR_PVX), lset(30),
            lget(16), f32_load(ADDR_PVY), lset(31),
            lget(16), f32_load(ADDR_C00), lset(46),
            lget(16), f32_load(ADDR_C01), lset(47),
            lget(16), f32_load(ADDR_C10), lset(48),
            lget(16), f32_load(ADDR_C11), lset(49),

            compute_bspline_weights(),
            compute_dpos(),
            gather_density_3x3(),  # dens (54) из зеркального ADDR_GD

            # Уравнение состояния с ровной скоростью звука (СТРОГО press >= 0 -> 0% tensile instability):
            # dr = max(0, dens / rest_dens - 1.0); press = min(80, stiff * dr * (1.0 + 0.5 * dr))
            lget(54), lget(59), F32_MUL, f32_const(1.0), F32_SUB, f32_const(0.0), F32_MAX, ltee(65),
            lget(3), F32_MUL,
            f32_const(1.0), lget(65), f32_const(0.5), F32_MUL, F32_ADD, F32_MUL,
            f32_const(80.0), F32_MIN,
            # p_term = +4 * dt * vol * press
            lget(60), F32_NEG, F32_MUL,
            gget(G_REST_DENS), lget(54), gget(G_REST_DENS), f32_const(0.40), F32_MUL, F32_MAX, F32_DIV, F32_MUL,
            lset(55),

            # Объёмное гашение дивергенции bulk = -0.22 * (c00 + c11):
            # гасит акустические стоячие волны и полосы, но на 0% трогает вихри (у вихря c00 + c11 = 0!)
            lget(46), lget(49), F32_ADD, f32_const(-0.22), F32_MUL, lset(56),

            # Тензор напряжений MLS-MPM + сдвиговая вязкость Навье-Стокса + APIC:
            lget(60), lget(4), F32_MUL, lset(65),  # -4 * dt * visc
            lget(46), lget(55), F32_ADD, lget(56), F32_ADD, lget(65), lget(46), lget(46), F32_ADD, F32_MUL, F32_ADD, lset(50),  # a00
            lget(49), lget(55), F32_ADD, lget(56), F32_ADD, lget(65), lget(49), lget(49), F32_ADD, F32_MUL, F32_ADD, lset(53),  # a11
            lget(65), lget(47), lget(48), F32_ADD, F32_MUL, lset(65),  # shear_visc
            lget(47), lget(65), F32_ADD, lset(51),  # a01
            lget(48), lget(65), F32_ADD, lset(52),  # a10

            p2g_momentum_3x3(),

            lget(16), i32_const(4), I32_ADD, ltee(16),
            lget(15), I32_LT_S, br_if(0),
        END,

        # 4) Обновление сетки (нормализация, гравитация, палец-лопатка, гладкие стенки)
        i32_const(0), lset(24),  # j
        loop(),
            i32_const(0), lset(23),  # i
            loop(),
                lget(24), lget(12), I32_MUL, lget(23), I32_ADD, i32_const(2), I32_SHL, ltee(25),
                f32_load(ADDR_GM), ltee(54), f32_const(0.0001), F32_GT,
                if_(),
                    lget(25), f32_load(ADDR_GVX), lget(54), F32_DIV, lget(0), lget(2), F32_MUL, F32_ADD, lset(57),
                    lget(25), f32_load(ADDR_GVY), lget(54), F32_DIV, lget(1), lget(2), F32_MUL, F32_ADD, lset(58),

                    # Интеракция пальцем/мышью прямо на сетке (сверхгладкий отклик!)
                    lget(11),
                    if_(),
                        lget(23), F32_CONV_I32_S, lget(6), F32_SUB, ltee(40), lget(40), F32_MUL,
                        lget(24), F32_CONV_I32_S, lget(7), F32_SUB, ltee(43), lget(43), F32_MUL, F32_ADD,
                        ltee(65), lget(64), F32_LT,
                        if_(),
                            f32_const(1.0), lget(65), lget(64), F32_DIV, F32_SUB, lset(56),  # falloff
                            lget(57), lget(56), lget(8), lget(57), F32_SUB, f32_const(0.42), F32_MUL, lget(40), f32_const(0.22), F32_MUL, F32_ADD, F32_MUL, F32_ADD, lset(57),
                            lget(58), lget(56), lget(9), lget(58), F32_SUB, f32_const(0.42), F32_MUL, lget(43), f32_const(0.22), F32_MUL, F32_ADD, F32_MUL, F32_ADD, lset(58),
                        END,
                    END,

                    # Защита от сверхзвуковых скоростей (CFL-стабильность даже при сильной тряске!)
                    lget(57), f32_const(3.4), F32_MIN, f32_const(-3.4), F32_MAX, lset(57),
                    lget(58), f32_const(3.4), F32_MIN, f32_const(-3.4), F32_MAX, lset(58),

                    # Реалистичные стенки сосуда (непроницаемость + лёгкое трение о стекло 0.88):
                    lget(23), i32_const(2), I32_LE_S, lget(57), f32_const(0.0), F32_LT, I32_AND,
                    if_(), f32_const(0.0), lset(57), lget(58), f32_const(0.88), F32_MUL, lset(58), END,
                    lget(23), lget(26), I32_GE_S, lget(57), f32_const(0.0), F32_GT, I32_AND,
                    if_(), f32_const(0.0), lset(57), lget(58), f32_const(0.88), F32_MUL, lset(58), END,
                    lget(24), i32_const(2), I32_LE_S, lget(58), f32_const(0.0), F32_LT, I32_AND,
                    if_(), f32_const(0.0), lset(58), lget(57), f32_const(0.88), F32_MUL, lset(57), END,
                    lget(24), lget(27), I32_GE_S, lget(58), f32_const(0.0), F32_GT, I32_AND,
                    if_(), f32_const(0.0), lset(58), lget(57), f32_const(0.88), F32_MUL, lset(57), END,

                    lget(25), lget(57), f32_store(ADDR_GVX),
                    lget(25), lget(58), f32_store(ADDR_GVY),
                END,
                lget(23), i32_const(1), I32_ADD, ltee(23),
                lget(12), I32_LT_S, br_if(0),
            END,
            lget(24), i32_const(1), I32_ADD, ltee(24),
            lget(13), I32_LT_S, br_if(0),
        END,

        # 5) G2P 3x3: восстановление скорости, аффинной матрицы C = 2.95*B и шаг позиции
        # Предрасчёт коэффициента турбулентного подсеточного перемешивания (убирает нитевидные швы схлопывания волн!):
        # При высокой вязкости (мёд) и в покое (|v|≈0) = 0; в быстрой волне мягко размывает складки как настоящая турбулентность!
        lget(2), f32_const(0.36), F32_MUL,
        f32_const(1.0), lget(4), f32_const(2.5), F32_MUL, F32_SUB, f32_const(0.0), F32_MAX,
        F32_MUL, lset(59),  # jitter_k (переиспользуем свободный local 59)
        call(FN_RAND), lset(25),  # быстрый LCG-генератор в регистре 25

        i32_const(0), lset(16),
        loop(),
            lget(16), f32_load(ADDR_PX), lset(28),
            lget(16), f32_load(ADDR_PY), lset(29),

            compute_bspline_weights(),
            compute_dpos(),
            g2p_3x3(),

            # Демпфирование скорости + быстрый LCG-шум для турбулентного залечивания микротрещин (0 в покое!)
            lget(30), lget(5), F32_MUL, lset(30),
            lget(31), lget(5), F32_MUL, lset(31),

            lget(30), F32_ABS, lget(31), F32_ABS, F32_ADD, lget(59), F32_MUL, f32_const(0.065), F32_MIN, lset(56),  # amp
            lget(25), i32_const(1664525), I32_MUL, i32_const(1013904223), I32_ADD, ltee(25),
            i32_const(16), I32_SHR_U, i32_const(255), I32_AND, F32_CONV_I32_S, f32_const(1.0 / 127.5), F32_MUL, f32_const(1.0), F32_SUB, lget(56), F32_MUL, lset(65),  # jx
            lget(25), i32_const(24), I32_SHR_U, i32_const(255), I32_AND, F32_CONV_I32_S, f32_const(1.0 / 127.5), F32_MUL, f32_const(1.0), F32_SUB, lget(56), F32_MUL, lset(56),  # jy

            # Шаг позиции (x += vx * dt + jx, y += vy * dt + jy)
            lget(28), lget(30), lget(2), F32_MUL, F32_ADD, lget(65), F32_ADD, lget(61), F32_MAX, lget(62), F32_MIN, lset(28),
            lget(29), lget(31), lget(2), F32_MUL, F32_ADD, lget(56), F32_ADD, lget(61), F32_MAX, lget(63), F32_MIN, lset(29),

            # Запись частицы + C = 2.95 * B (74% APIC / 26% PIC -> живые вихри без центрифужных кавитационных дыр!)
            lget(16), lget(28), f32_store(ADDR_PX),
            lget(16), lget(29), f32_store(ADDR_PY),
            lget(16), lget(30), f32_store(ADDR_PVX),
            lget(16), lget(31), f32_store(ADDR_PVY),
            lget(16), lget(46), f32_const(2.95), F32_MUL, f32_const(2.2), F32_MIN, f32_const(-2.2), F32_MAX, f32_store(ADDR_C00),
            lget(16), lget(47), f32_const(2.95), F32_MUL, f32_const(2.2), F32_MIN, f32_const(-2.2), F32_MAX, f32_store(ADDR_C01),
            lget(16), lget(48), f32_const(2.95), F32_MUL, f32_const(2.2), F32_MIN, f32_const(-2.2), F32_MAX, f32_store(ADDR_C10),
            lget(16), lget(49), f32_const(2.95), F32_MUL, f32_const(2.2), F32_MIN, f32_const(-2.2), F32_MAX, f32_store(ADDR_C11),

            lget(16), i32_const(4), I32_ADD, ltee(16),
            lget(15), I32_LT_S, br_if(0),
        END,
    ])

    # =========================================================================
    # FN 5: render(dot_mode: i32) — 128-бит SIMD-рендер честных HD-частиц
    # dot_mode=0 -> 1x1 пикс, dot_mode=1 -> чёткая 2x2 микроточка (два 64-бит store!)
    # =========================================================================
    dot2_lanes = []
    dot1_lanes = []
    for k in range(4):
        dot2_lanes.append(b"".join([
            lget(17), i32x4_extract(k), ltee(5),
            lget(18), i32x4_extract(k), i64_load(ADDR_PAL), ltee(6),
            i64_store_a2(ADDR_RGBA),
            lget(5), lget(4), I32_ADD, lget(6), i64_store_a2(ADDR_RGBA),
        ]))
        dot1_lanes.append(b"".join([
            lget(17), i32x4_extract(k),
            lget(18), i32x4_extract(k), i32_load(ADDR_PAL),
            i32_store(ADDR_RGBA),
        ]))

    fn5 = encode_func([(5, I32), (1, I64), (14, V128)], [
        gget(G_RW), gget(G_RH), I32_MUL, i32_const(2), I32_SHL, lset(2),
        gget(G_N), i32_const(2), I32_SHL, lset(3),
        gget(G_RW), i32_const(2), I32_SHL, lset(4),
        gget(G_BG_U32), I32X4_SPLAT, lset(7),

        # 1) SIMD-очистка экрана фоном
        i32_const(0), lset(1),
        loop(),
            lget(1), lget(7), v128_store(ADDR_RGBA),
            lget(1), i32_const(16), I32_ADD, ltee(1),
            lget(2), I32_LT_S, br_if(0),
        END,

        # Масштаб из [2.68 .. nx-3.68] x [2.68 .. ny-3.68] вплотную к краям экрана [0 .. max_px] x [0 .. max_py]
        f32_const(2.68), F32X4_SPLAT, lset(8),
        gget(G_RW), lget(0), if_(I32), i32_const(2), ELSE, i32_const(1), END, I32_SUB, ltee(5),
        I32X4_SPLAT, lset(12),
        lget(5), F32_CONV_I32_S, gget(G_NX), F32_CONV_I32_S, f32_const(6.36), F32_SUB, F32_DIV, F32X4_SPLAT, lset(9),

        gget(G_RH), lget(0), if_(I32), i32_const(2), ELSE, i32_const(1), END, I32_SUB, ltee(5),
        I32X4_SPLAT, lset(13),
        lget(5), F32_CONV_I32_S, gget(G_NY), F32_CONV_I32_S, f32_const(6.36), F32_SUB, F32_DIV, F32X4_SPLAT, lset(10),

        v128_const_zero(), lset(11),
        gget(G_RW), I32X4_SPLAT, lset(14),
        f32_const(42.0), F32X4_SPLAT, lset(15),
        f32_const(255.0), F32X4_SPLAT, lset(16),

        # 2) SIMD-рендер по 4 частицы за такт!
        i32_const(0), lset(1),
        loop(),
            lget(1), v128_load(ADDR_PX), lget(8), F32X4_SUB, lget(9), F32X4_MUL,
            I32X4_TRUNC_SAT_F32X4_S, lget(11), I32X4_MAX_S, lget(12), I32X4_MIN_S,
            lget(1), v128_load(ADDR_PY), lget(8), F32X4_SUB, lget(10), F32X4_MUL,
            I32X4_TRUNC_SAT_F32X4_S, lget(11), I32X4_MAX_S, lget(13), I32X4_MIN_S,
            lget(14), I32X4_MUL, I32X4_ADD, i32_const(2), I32X4_SHL, lset(17),

            lget(1), v128_load(ADDR_PVX), ltee(19), lget(19), F32X4_MUL,
            lget(1), v128_load(ADDR_PVY), ltee(20), lget(20), F32X4_MUL, F32X4_ADD,
            lget(15), F32X4_MUL, lget(16), F32X4_MIN,
            I32X4_TRUNC_SAT_F32X4_S, i32_const(3), I32X4_SHL, lset(18),

            lget(0),
            if_(),
                b"".join(dot2_lanes),
            ELSE,
                b"".join(dot1_lanes),
            END,

            lget(1), i32_const(16), I32_ADD, ltee(1),
            lget(3), I32_LT_S, br_if(0),
        END,
    ])

    funcs_info = [
        ("rand()", fn0, "Xorshift32 PRNG без импортов"),
        ("set_palette(style)", fn1, "256-цветная 64-бит L1-палитра скорости (sqrt-компенсация)"),
        ("init(nx,ny,rw,rh,n,m,s)", fn2, "Спавн до 262 144 частиц и расчёт равновесной плотности"),
        ("impulse(cx,cy,r,str)", fn3, "SIMD-волновой удар при тряске (4 частицы/такт)"),
        ("step(...)", fn4, "2D MLS-MPM: 3×3 B-сплайн + зеркальные стенки + EOS + вихри APIC"),
        ("render(dot_mode)", fn5, "128-бит SIMD-рендер честных HD-частиц (1×1 / 2×2 без sqrt)"),
    ]
    sec_code = section(0x0A, vec([f[1] for f in funcs_info]))

    header = b"\x00asm\x01\x00\x00\x00"
    parts = [
        ("Header", header, "Магическое число \\0asm и версия 1"),
        ("Type", sec_type, "Сигнатуры 6 функций"),
        ("Function", sec_func, "Привязка 6 функций к сигнатурам"),
        ("Memory", sec_mem, "Линейная память: 192 страницы (12.0 МБ, SoA + APIC C-матрицы)"),
        ("Global", sec_global, "8 регистров состояния"),
        ("Export", sec_export, "Экспорт memory, set_palette, init, impulse, step, render"),
        ("Code", sec_code, "Чистый машинный код MLS-MPM (WASM 1.0 + SIMD 128-bit)"),
    ]

    wasm = bytearray()
    sections_meta = []
    for name, data, desc in parts:
        start = len(wasm)
        wasm.extend(data)
        sections_meta.append({
            "name": name,
            "start": start,
            "end": len(wasm),
            "size": len(data),
            "desc": desc,
        })

    code_start = sections_meta[-1]["start"]
    code_payload_len = len(vec([f[1] for f in funcs_info]))
    fn_offset = code_start + 1 + len(uleb(code_payload_len)) + len(uleb(len(funcs_info)))
    funcs_meta = []
    for name, body, desc in funcs_info:
        funcs_meta.append({
            "name": name,
            "start": fn_offset,
            "end": fn_offset + len(body),
            "size": len(body),
            "desc": desc,
        })
        fn_offset += len(body)

    return bytes(wasm), {"sections": sections_meta, "functions": funcs_meta}


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    wasm_bytes, meta = build_module()
    wasm_path = os.path.join(out_dir, "mpm.wasm")
    meta_path = os.path.join(out_dir, "wasm_meta.json")

    with open(wasm_path, "wb") as f:
        f.write(wasm_bytes)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Собран чистый бинарник: {wasm_path}")
    print(f"Размер: {len(wasm_bytes)} байт ({len(wasm_bytes)/1024:.2f} КБ)")
    for fn in meta["functions"]:
        print(f"  {fn['name']:26s} [{fn['start']:4d}..{fn['end']:4d}] ({fn['size']:4d} Б) — {fn['desc']}")
