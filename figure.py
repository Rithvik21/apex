"""Draw a dependency-free SVG of a real MPC decision for the README."""
import math
from pathlib import Path
from apex import BEAMS, simulate, commands, predict

run = simulate(13, "adaptive", True)
f = run['frames'][52]
x, y, yaw, v = f["state"]
speeds, steering = commands("adaptive", v)
xs, ys, _ = predict(f["state"], speeds, steering)
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 460" width="1100" height="460">',
       '<title>APEX course 013, step 52. LiDAR rays and the selected trajectory around two drums.</title>',
       '<rect width="1100" height="460" rx="16" fill="#0b141e"/>',
       '<defs><clipPath id="track"><rect y="76" width="1100" height="312"/></clipPath></defs>',
       '<g font-family="monospace" font-size="16" fill="#a2baca">',
       '<path fill="#69f3c5" d="M28 51 50 21h10L38 51zm16 0L62 26l16 25H66l-5-10-7 10z"/>',
       '<text x="90" y="49" font-family="sans-serif" font-weight="bold" font-style="italic" font-size="32" fill="white">APEX</text>',
       '<text x="210" y="47">AUTONOMOUS RC SIMULATOR</text>',
       '<text x="1070" y="47" text-anchor="end" fill="#69f3c5">COURSE 013  /  STEP 052</text>',
       '<g clip-path="url(#track)"><rect y="76" width="1100" height="312" fill="#101e2b"/>']


def xy(u, v):
    return f'{370+(u-x)*65:.1f},{232-v*65:.1f}'


def path(points, color, width=1, alpha=1):
    s = " ".join(xy(*p) for p in points)
    svg.append(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{width}" opacity="{alpha}" stroke-linejoin="round"/>')


def circle(u, v, radius, fill, stroke='none'):
    cx, cy = xy(u, v).split(',')
    svg.append(f'<circle cx="{cx}" cy="{cy}" r="{radius:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')


for i in range(9, 27):
    path([(i, -2.4), (i, 2.4)], '#203242')
for i in range(-4, 5):
    path([(8, i/2), (27, i/2)], '#203242')
for u, v, r in run['drums']:
    if abs(u-x) < 12:
        circle(u, v, r*65, '#512f25', '#ffa269')
        circle(u, v, r*38, '#39241f', '#cd7650')
        circle(u, v, r*11, '#ffa269')
for angle, depth, hit in zip(yaw+BEAMS, f['ranges'], f['hit']):
    end = (x+depth*math.cos(angle), y+depth*math.sin(angle))
    path([(x, y), end], '#66c9ff', 1.3, 0.46)
    if hit:
        circle(*end, 2.4, '#96dfff')
for u, v in zip(xs, ys):
    path([(x, y), *zip(u, v)], '#87abff', 1, .24)
best = f['best']
track = [a['state'][:2] for a in run['frames'][32:53]]
path(track, '#6bf4c5', 3)
path([(x, y), *zip(xs[best], ys[best])], '#6bf4c5', 4)
circle(xs[best,-1], ys[best,-1], 4, '#69f3c5')
svg.append(f'<g transform="translate({xy(x,y)}) rotate({-math.degrees(yaw):.2f})"><rect x="-16" y="-11" width="32" height="22" rx="5" fill="#69f3c5"/><rect x="-8" y="-8" width="14" height="16" fill="#0d3442"/><circle r="3" fill="white"/></g></g>')
for px, name, color in [(30,'31 LiDAR beams','#96dfff'),(300,'63 candidates','#95acff'),(565,'Selected path','#69f3c5'),(840,'Obstacle','#ffa269')]:
    svg.append(f'<circle cx="{px}" cy="425" r="5" fill="{color}"/><text x="{px+16}" y="431">{name}</text>')
svg.append('</g></svg>')
Path('preview.svg').write_text('\n'.join(svg), encoding='utf-8')
