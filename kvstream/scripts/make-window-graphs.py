#!/usr/bin/env python3
"""Writing speed against context window size, one graph per card, from docs/figures/windows.json:
windows-<card>-light.svg and -dark.svg. No packages needed. Usage: kvstream/scripts/make-window-graphs.py"""
import json, os
from html import escape
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures')
THEMES = {
    'light': dict(surface='#fcfcfb', text='#0b0b0b', text2='#52514e', grid='#e4e3df', shade='#f1f0ec', s1='#2a78d6', s2='#eb6834', s3='#1baf7a'),
    'dark': dict(surface='#1a1a19', text='#f0efec', text2='#c3c2b7', grid='#383835', shade='#242422', s1='#3987e5', s2='#d95926', s3='#199e70')}
W, H, L, R, T, B = 880, 520, 52, 28, 122, 58
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Noto Sans', 'Liberation Sans', sans-serif"

def draw(d, t):
    x = lambda v: L + v / (d['xmax'] * 1.02) * (W - L - R)
    y = lambda v: H - B - v / d['ymax'] * (H - T - B)
    o = []
    text = lambda px, py, s, size=13, fill='text2', anchor='start', weight=400: o.append(
        f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{t[fill]}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')
    o.append(f'<rect width="{W}" height="{H}" rx="10" fill="{t["surface"]}"/>')
    text(24, 36, d['title'], 19, 'text', weight=600)
    text(24, 58, d['sub'], 13)
    # beyond the card's memory
    o.append(f'<rect x="{x(d["fits"]):.1f}" y="{T}" width="{W - R - x(d["fits"]):.1f}" height="{H - T - B}" fill="{t["shade"]}"/>')
    for v in range(0, d['ymax'] + 1, d['ystep']):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        text(L - 10, y(v) + 4.5, str(v), 12.5, anchor='end')
    for v in d['xticks']:
        text(x(v), H - B + 21, f'{v}K', 12.5, anchor='middle')
    text(L + (W - L - R) / 2, H - 13, 'Context window size, tokens', 12.5, anchor='middle')
    fx = x(d['fits'])
    o.append(f'<line x1="{fx:.1f}" x2="{fx:.1f}" y1="{T - 6}" y2="{H - B}" stroke="{t["text2"]}" stroke-width="1.25"/>')
    text(fx + 12, T + 18, 'Out of card memory without streaming', 13, 'text', weight=600)
    text(fx + 12, T + 36, d['note'], 12.5)
    lx = 24
    for s in d['series']:  # legend
        o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="84" y2="84" stroke="{t[s["slot"]]}" stroke-width="2.5" stroke-linecap="round"/><circle cx="{lx + 11}" cy="84" r="4.5" fill="{t[s["slot"]]}"/>')
        text(lx + 30, 88.5, s['name'], 13, 'text'); lx += 30 + 7.4 * len(s['name']) + 26
    if any(s.get('spill') for s in d['series']):
        c = t['s2']; o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="84" y2="84" stroke="{c}" stroke-width="2.5" stroke-dasharray="5 4"/>')
        text(lx + 30, 88.5, 'standard, partly moved to normal RAM', 13, 'text')
    for s in reversed(d['series']):
        c = t[s['slot']]; p = [(x(a), y(b), a) for a, b in s['points']]
        def line(q, dash=''):
            if len(q) > 1: o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in q)}" fill="none" stroke="{c}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        if s.get('spill'):
            line([q for q in p if q[2] <= d['fits']]); line([q for q in p if q[2] >= d['fits']], ' stroke-dasharray="5 5"')
        else: line(p)
        for a, b, _ in p: o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{c}" stroke="{t["surface"]}" stroke-width="2"/>')
    val = {s['name']: dict(map(tuple, s['points'])) for s in d['series']}
    for n, k, dx, dy, anchor in d['labels']:
        text(x(k) + dx, y(val[n][k]) + dy, f'{val[n][k]:.1f}', 13, 'text', anchor, 600)
    desc = '; '.join(s['name'] + ': ' + ', '.join(f'{a}K {b:.1f}' for a, b in s['points']) for s in d['series'])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" font-family="{FONT}">'
            f'<title>{escape(d["title"])}</title><desc>{escape(desc)}</desc>' + '\n'.join(o) + '</svg>\n')

for card, d in json.load(open(os.path.join(FIG, 'windows.json'))).items():
    for theme, t in THEMES.items():
        open(os.path.join(FIG, f'windows-{card}-{theme}.svg'), 'w').write(draw(d, t))
        print(f'windows-{card}-{theme}.svg')
