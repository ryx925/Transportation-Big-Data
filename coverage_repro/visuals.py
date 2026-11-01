"""Portable PNG/HTML reporting, no plotting software required."""
from html import escape
import json
from pathlib import Path
from PIL import Image, ImageDraw

COLORS = ['#c3ddff', '#ffd6bb', '#c6ebca', '#e5c8f2', '#fff0a6', '#bee9ea', '#f5c4d4', '#d5d5d5', '#b8d4d0', '#c9c3ed']
INK = ['#205eab', '#b55315', '#24743a', '#7f3899', '#8d7600', '#087d87', '#aa3264', '#555555', '#365b53', '#6352a0']


def draw_map(grid, labels, paths, output):
    scale = max(12, 600 // max(grid.shape))
    h, w = grid.shape
    image = Image.new('RGB', (w*scale, h*scale+35), 'white')
    draw = ImageDraw.Draw(image)
    for r in range(h):
        for c in range(w):
            label = int(labels[r, c])
            color = COLORS[label % len(COLORS)] if label >= 0 else {1: '#333333', 2: '#b53737', 3: '#888888'}.get(int(grid[r,c]), '#ffffff')
            draw.rectangle((c*scale, r*scale, (c+1)*scale, (r+1)*scale), fill=color, outline='#eeeeee')
    for i, path in enumerate(paths):
        points = [(int(c*scale+scale/2), int(r*scale+scale/2)) for r,c in path]
        color = INK[i % len(INK)]
        if len(points) > 1:
            draw.line(points, fill=color, width=max(2,scale//10))
        if points:
            x,y = points[0]
            draw.rectangle((x-4,y-4,x+4,y+4),fill='black')
            x,y = points[-1]
            draw.ellipse((x-4,y-4,x+4,y+4),outline='black',width=2)
    draw.text((5,h*scale+10),'Black square: start | Circle: end | Red: no-fly | Gray: removed',fill='black')
    image.save(output)


def draw_curves(rows, output):
    image = Image.new('RGB',(1000,550),'white')
    draw = ImageDraw.Draw(image)
    draw.text((35,10),'Training coverage (epsilon-greedy; not evaluation)',fill='black')
    for i in range(6):
        y = 480-i*85
        draw.line((60,y,960,y),fill='#dddddd')
        draw.text((15,y-5),f'{i/5:.1f}',fill='black')
    groups = sorted({(r['variant'],r['agent']) for r in rows})
    maximum = max((r['episode'] for r in rows),default=1)
    for k, group in enumerate(groups):
        selected=[r for r in rows if (r['variant'],r['agent'])==group]
        values=[r['coverage'] for r in selected]
        smoothed=[sum(values[max(0,j-19):j+1])/len(values[max(0,j-19):j+1]) for j in range(len(values))]
        points=[(60+int(900*r['episode']/max(1,maximum)),480-int(425*v)) for r,v in zip(selected,smoothed)]
        color=INK[k%len(INK)]
        if len(points)>1:
            draw.line(points,fill=color,width=2)
        draw.text((70+(k%4)*220,505+(k//4)*15),f'{group[0]} UAV {group[1]}',fill=color)
    image.save(output)


def write_report(directory, summary, rows):
    directory=Path(directory)
    draw_curves(rows,directory/'training.png')
    content=['<!doctype html><meta charset="utf-8"><title>2D coverage reproduction</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;line-height:1.5}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}img{max-width:100%}code{background:#eee}</style>',
             '<h1>二维覆盖规划：复现运行报告</h1>',
             '<p>合成地图，未使用 PDOK。训练曲线与独立贪心评估分别记录。学习轨迹不混入任何补覆盖策略。</p>',
             '<p>论文方法的工程重建；具体实现选择见项目 README.md。当前结果不能视为论文原始数值复现。</p>',
             '<h2>分区</h2><pre>'+escape(json.dumps(summary['partition'],ensure_ascii=False,indent=2))+'</pre>',
             '<img src="partition.png"><h2>从固定锚点出发的独立评估</h2>',
             '<table><tr><th>方法</th><th>覆盖率（总格数加权）</th><th>重复率（总步数加权）</th><th>总步数</th><th>最长单机步数</th><th>完成无人机数</th></tr>']
    for name,result in summary['evaluation'].items():
        content.append(f'<tr><td>{escape(name)}</td><td>{result["coverage"]:.3%}</td><td>{result["redundancy"]:.3%}</td><td>{result["total_steps"]}</td><td>{result["makespan_steps"]}</td><td>{result["completed_agents"]}/{len(result["agents"])}</td></tr>')
    content.append('</table><h2>训练曲线（20轮移动均值）</h2><img src="training.png">')
    for name in summary['evaluation']:
        content.append(f'<h2>{escape(name)} 评估轨迹</h2><img src="paths_{escape(name)}.png">')
    content.append('<h2>配置与运行信息</h2><pre>'+escape(json.dumps(summary['config'],ensure_ascii=False,indent=2))+'</pre>')
    (directory/'report.html').write_text('\n'.join(content),encoding='utf-8')
