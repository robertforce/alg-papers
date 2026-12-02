#!/usr/bin/env python3
"""Generate 06_positional_encoding.svg — sin/cos PE curves + heatmap. Pure stdlib."""
import math

W, H = 1120, 620
d_model = 64
parts = []


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system,\'PingFang SC\',\'Hiragino Sans GB\',\'Microsoft YaHei\',sans-serif">')
parts.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
parts.append('<text x="560" y="38" text-anchor="middle" font-size="22" font-weight="700" fill="#202124">位置编码 Positional Encoding：不同频率的正弦 / 余弦波</text>')

# ---------------- Panel A: curves ----------------
X0, Y0, PW, PH = 100, 110, 420, 300  # plot area, value in [-1,1] maps to Y0+..Y0+PH
YMID = Y0 + PH / 2
AMP = PH / 2 - 10

parts.append(f'<rect x="{X0}" y="{Y0}" width="{PW}" height="{PH}" fill="#F8F9FA" stroke="#DADCE0"/>')
parts.append(f'<line x1="{X0}" y1="{YMID}" x2="{X0+PW}" y2="{YMID}" stroke="#D0D3D8" stroke-width="1"/>')
parts.append('<text x="310" y="88" text-anchor="middle" font-size="14" font-weight="700" fill="#202124">位置编码曲线：低维频率高、高维频率低（d_model=64）</text>')
# y ticks
for v, lab in [(1, '+1'), (0, '0'), (-1, '-1')]:
    y = YMID - AMP * v
    parts.append(f'<line x1="{X0-4}" y1="{y:.0f}" x2="{X0}" y2="{y:.0f}" stroke="#9AA0A6"/>')
    parts.append(f'<text x="{X0-8}" y="{y+4:.0f}" text-anchor="end" font-size="11" fill="#80868B">{lab}</text>')
# x ticks
for pos in (0, 16, 32, 48, 64):
    x = X0 + pos / 64 * PW
    parts.append(f'<line x1="{x:.0f}" y1="{Y0+PH}" x2="{x:.0f}" y2="{Y0+PH+4}" stroke="#9AA0A6"/>')
    parts.append(f'<text x="{x:.0f}" y="{Y0+PH+20}" text-anchor="middle" font-size="11" fill="#80868B">{pos}</text>')
parts.append(f'<text x="{X0+PW/2:.0f}" y="{Y0+PH+38}" text-anchor="middle" font-size="12" fill="#5F6368">位置 pos →</text>')


def pe(pos, dim):
    i = (dim // 2) * 2
    denom = 10000 ** (i / d_model)
    return math.sin(pos / denom) if dim % 2 == 0 else math.cos(pos / denom)


curves = {0: '#E05A4E', 1: '#E8A200', 8: '#3B78E7', 9: '#3BA55D', 20: '#9A5BE0', 21: '#5F6368'}
for dim, color in curves.items():
    pts = []
    for px in range(0, PW + 1, 2):
        pos = px / PW * 64
        v = pe(pos, dim)
        pts.append(f"{X0+px:.1f},{YMID - AMP*v:.1f}")
    parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="1.7" opacity="0.9"/>')

# legend (two rows, kept inside panel A width)
wave_of = {0: 'sin', 1: 'cos', 8: 'sin', 9: 'cos', 20: 'sin', 21: 'cos'}
for row, dims in enumerate([[0, 1, 8], [9, 20, 21]]):
    lx = 100
    for dim in dims:
        parts.append(f'<line x1="{lx}" y1="{476+row*24}" x2="{lx+26}" y2="{476+row*24}" stroke="{curves[dim]}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+32}" y="{480+row*24}" font-size="11.5" fill="#444746">dim {dim} ({wave_of[dim]})</text>')
        lx += 140
parts.append('<text x="100" y="530" font-size="11.5" fill="#5F6368">低维（dim 0/1）波长极短 → 编码精细位置；</text>')
parts.append('<text x="100" y="548" font-size="11.5" fill="#5F6368">高维（dim 20/21）波长极长 → 编码粗粒度位置</text>')

# ---------------- Panel B: heatmap ----------------
GX, GY, CELL = 680, 110, 6  # 64x64 cells of 6px → 384x384


def lerp(a, b, t):
    return tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


BLUE, WHITE, RED = (33, 102, 172), (247, 247, 247), (178, 24, 36)
parts.append('<text x="872" y="88" text-anchor="middle" font-size="14" font-weight="700" fill="#202124">位置编码矩阵热力图（64 个位置 × 64 个维度）</text>')
for p in range(64):
    for dim in range(64):
        v = pe(p, dim)
        t = (v + 1) / 2
        c = lerp(BLUE, WHITE, t * 2) if t < 0.5 else lerp(WHITE, RED, (t - 0.5) * 2)
        parts.append(f'<rect x="{GX+dim*CELL}" y="{GY+p*CELL}" width="{CELL}" height="{CELL}" fill="rgb{c}"/>')
parts.append(f'<rect x="{GX}" y="{GY}" width="{64*CELL}" height="{64*CELL}" fill="none" stroke="#DADCE0"/>')
# axis ticks
for dim in (0, 16, 32, 48, 63):
    x = GX + (dim + 0.5) * CELL
    parts.append(f'<text x="{x:.0f}" y="{GY+64*CELL+18}" text-anchor="middle" font-size="11" fill="#80868B">{dim}</text>')
parts.append(f'<text x="{GX+192}" y="{GY+64*CELL+40}" text-anchor="middle" font-size="12" fill="#5F6368">维度 dim →（频率从高到低）</text>')
for p in (0, 16, 32, 48, 63):
    y = GY + (p + 0.5) * CELL
    parts.append(f'<text x="{GX-8}" y="{y+4:.0f}" text-anchor="end" font-size="11" fill="#80868B">{p}</text>')
parts.append(f'<text transform="rotate(-90 {GX-42} {GY+192})" x="{GX-42}" y="{GY+192}" text-anchor="middle" font-size="12" fill="#5F6368">位置 pos →</text>')
parts.append('<text x="872" y="558" text-anchor="middle" font-size="12" fill="#5F6368">同一行内左→右频率递减；相邻两行图案平滑位移（易学相对位置）</text>')

# formula footer
parts.append('<text x="560" y="596" text-anchor="middle" font-size="12.5" fill="#444746">PE(pos, 2i) = sin(pos / 10000^(2i/d_model))　　PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))</text>')
parts.append('</svg>')

out = '\n'.join(parts)
path = '/Users/zhihu/Documents/ebook/算法文档/生成式推荐/transformer-assets/06_positional_encoding.svg'
with open(path, 'w') as f:
    f.write(out)
print(f'written {path}, {len(out)/1024:.0f} KB')
