"""Preview the supplied urban geography and visibility arrays without training.

All quantitative layers come from the supplied GeoPackage and NPY arrays.
The archive's Python modules are inspected as data and are not imported.
"""
from pathlib import Path
from collections import deque
import hashlib
import json
import sqlite3

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from shapely import wkb
from shapely.geometry.polygon import orient

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'input/OSM_Urban_Buildings_Paper_Training_48x48_20m'
OUT=ROOT/'results/preview_20261101'
OUT.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyhbd.ttc')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':10,'axes.labelsize':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'legend.frameon':False,'savefig.facecolor':'white'})
meta=json.loads((DATA/'geography/metadata.json').read_text(encoding='utf-8'))
load=lambda n:np.load(DATA/'data'/f'{n}.npy',allow_pickle=False)
building=load('building_mask');free=load('navigable_mask');no_fly=load('no_fly_mask')
building_fraction=load('building_fraction');road=load('road_fraction')>0
island=~building&~free
visibility=load('visibility_lookup')
assert building.shape==free.shape==road.shape==(48,48)
assert np.array_equal(building,building_fraction>=.5)
assert np.array_equal(no_fly,~free)
assert not (building&free).any() and not (road&~free).any()
assert [int(building.sum()),int(free.sum()),int(island.sum()),int(road.sum())]==[972,1131,201,683]
starts=np.array(meta['starts_rc'])
assert free[starts[:,0],starts[:,1]].all()
seen=set([tuple(starts[0])]);queue=deque(seen)
while queue:
    r,c=queue.popleft()
    for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
        if 0<=rr<48 and 0<=cc<48 and free[rr,cc] and (rr,cc) not in seen:
            seen.add((rr,cc));queue.append((rr,cc))
assert len(seen)==int(free.sum())
checks=json.loads((DATA/'checksums_sha256.json').read_text(encoding='utf-8'))
assert all(hashlib.sha256((DATA/n).read_bytes()).hexdigest()==h for n,h in checks.items())

db=sqlite3.connect(f'file:{(DATA/"geography/urban_environment.gpkg").as_posix()}?mode=ro',uri=True)
def geometry(blob):
    assert blob[:2]==b'GP'
    envelope=(blob[3]>>1)&7
    assert envelope in (0,1,2,3,4)
    offset=8+(0,32,48,48,64)[envelope]
    return wkb.loads(blob[offset:])
def layer(name):
    assert name in ('building_footprints','road_centerlines','estimated_road_surface')
    return [geometry(row[0]) for row in db.execute(f'SELECT geom FROM "{name}"')]
buildings=layer('building_footprints');roads=layer('road_centerlines')
surfaces=layer('estimated_road_surface');db.close()
assert len(buildings)==1029 and len(roads)==299
xmin,ymin,xmax,ymax=meta['bounds_m']
assert np.isclose(xmax-xmin,960) and np.isclose(ymax-ymin,960)

COL={'building':'#5b6875','road':'#4386a0','open':'#f2f7f8','island':'#ccd1d8',
     'start':'#33836b','visible':'#a2d5c2','hidden':'#e8b895','ink':'#193e51','muted':'#536d7a'}
def polys(g):
    if g.geom_type=='Polygon':yield orient(g,sign=1.)
    elif g.geom_type in ('MultiPolygon','GeometryCollection'):
        for piece in g.geoms:yield from polys(piece)
def add_polygons(ax,geometries,color,zorder=1):
    vertices=[];codes=[]
    for g in geometries:
        for poly in polys(g):
            for ring in (poly.exterior,*poly.interiors):
                a=np.asarray(ring.coords)[:,:2]-[xmin,ymin]
                vertices.extend(a)
                codes.extend([MplPath.MOVETO]+[MplPath.LINETO]*(len(a)-2)+[MplPath.CLOSEPOLY])
    ax.add_patch(PathPatch(MplPath(np.array(vertices),np.array(codes)),
        facecolor=color,edgecolor='none',zorder=zorder))
def lines(g):
    if g.geom_type=='LineString':yield np.array(g.coords)[:,:2]-[xmin,ymin]
    elif g.geom_type in ('MultiLineString','GeometryCollection'):
        for piece in g.geoms:yield from lines(piece)
xy=lambda rc:np.column_stack(((rc[:,1]+.5)*20,960-(rc[:,0]+.5)*20))
start_xy=xy(starts)
grid=np.zeros((48,48),int)
grid[island]=1;grid[building]=2;grid[road]=3
grid_cmap=ListedColormap([COL['open'],COL['island'],COL['building'],COL['road']])
def world_axes(ax):
    ax.set(xlim=(0,960),ylim=(0,960),aspect='equal',xticks=[0,240,480,720,960],
           yticks=[0,240,480,720,960],xlabel='东西方向 / 米')
    for i,(x,y) in enumerate(start_xy):
        ax.scatter(x,y,marker='*',s=135,c=COL['start'],edgecolors='white',linewidths=.7,zorder=9)
        ax.annotate(chr(65+i),(x,y),xytext=(8,4),textcoords='offset points',fontsize=10,
                    color=COL['ink'],weight='bold',zorder=10)

# Main overview: continuous geometry and the discrete training support.
fig,axs=plt.subplots(1,2,figsize=(12.6,7.7))
fig.subplots_adjust(left=.065,right=.975,bottom=.25,top=.84,wspace=.18)
add_polygons(axs[0],surfaces,'#d8eaf1',1)
add_polygons(axs[0],buildings,COL['building'],2)
segments=[piece for g in roads for piece in lines(g)]
axs[0].add_collection(LineCollection(segments,colors=COL['road'],linewidths=.7,zorder=3))
axs[0].set_title('原始城市几何\n1,029个建筑要素 · 299段道路',pad=10)
axs[1].imshow(grid,origin='upper',extent=(0,960,0,960),interpolation='nearest',
              cmap=grid_cmap,vmin=0,vmax=3)
axs[1].set_title('训练使用的48×48栅格\n972个建筑障碍格 · 1,131个连通可飞格',pad=10)
for ax in axs:world_axes(ax)
axs[0].set_ylabel('南北方向 / 米')
axs[0].legend(handles=[Patch(facecolor=COL['building'],label='真实建筑轮廓'),
    Line2D([0],[0],color=COL['road'],lw=1.8,label='道路中心线'),
    Line2D([0],[0],marker='*',color='none',markerfacecolor=COL['start'],markersize=11,label='预设出生点 A / B')],
    loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=9.5)
axs[1].legend(handles=[Patch(facecolor=COL['building'],label='建筑障碍：972格'),
    Patch(facecolor=COL['island'],label='剔除的孤立空地：201格'),
    Patch(facecolor=COL['road'],label='可生成病害的道路：683格'),
    Patch(facecolor=COL['open'],edgecolor='#c2d2db',label='其他可飞空地：448格')],
    loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=9.5)
fig.suptitle('城市道路与建筑障碍场景',fontsize=19,color=COL['ink'],weight='bold',y=.975)
fig.text(.5,.918,'鹿特丹中心区 Coolsingel / Westblaak  |  960×960米  |  20米/格  |  北向上',
         ha='center',fontsize=11,color=COL['muted'])
fig.text(.065,.067,'建筑覆盖格面积达到50%时，整格作为障碍；仅保留最大四邻域连通可飞区。浅灰孤立格不作为建筑遮挡物。',
         fontsize=9.3,color=COL['muted'])
fig.text(.065,.033,'© OpenStreetMap contributors · ODbL  |  地理与环境数据预览；尚未执行本机城市DQN训练。',
         fontsize=9,color=COL['muted'])
fig.savefig(OUT/'urban_roads_buildings.png',dpi=220)
fig.savefig(OUT/'urban_roads_buildings.svg')
plt.close(fig)

# Explicit visibility example from the supplied lookup (not a model trajectory).
r,c=30,42
visible=visibility[r,c]
rr,cc=np.indices((11,11));rr=rr+r-5;cc=cc+c-5
within=(rr>=0)&(rr<48)&(cc>=0)&(cc<48)
assert within.all()
local_free=free[rr,cc];local_building=building[rr,cc]
hidden=local_free&~visible
assert not (visible&~local_free).any()
assert int(visible.sum())==45 and int(hidden.sum())==47
local=np.zeros((11,11),int)
local[hidden]=1;local[local_building]=2;local[visible]=3
local_cmap=ListedColormap([COL['island'],COL['hidden'],COL['building'],COL['visible']])
fig,axs=plt.subplots(1,2,figsize=(12.6,7.7))
fig.subplots_adjust(left=.065,right=.975,bottom=.24,top=.84,wspace=.18)
axs[0].imshow(grid,origin='upper',extent=(0,960,0,960),interpolation='nearest',cmap=grid_cmap,vmin=0,vmax=3)
world_axes(axs[0]);axs[0].set_ylabel('南北方向 / 米')
cx,cy=xy(np.array([[r,c]]))[0]
box=(c*20-100,960-(r+6)*20,220,220)
axs[0].add_patch(Rectangle(box[:2],box[2],box[3],fill=False,edgecolor='#bb773e',lw=2,zorder=8))
axs[0].scatter(cx,cy,marker='^',s=95,c='#bb773e',edgecolors='white',lw=.6,zorder=10)
axs[0].set_title('示意位置在城市中的位置\n橙框：名义11×11视野，220×220米',pad=10)
axs[1].imshow(local,origin='upper',extent=(-110,110,-110,110),interpolation='nearest',
              cmap=local_cmap,vmin=0,vmax=3)
axs[1].scatter(0,0,marker='^',s=110,c=COL['ink'],edgecolors='white',lw=.7,zorder=8)
axs[1].set(xlim=(-110,110),ylim=(-110,110),aspect='equal',xticks=[-100,-60,-20,20,60,100],
           yticks=[-100,-60,-20,20,60,100],xlabel='相对东西距离 / 米',ylabel='相对南北距离 / 米')
axs[1].set_xticks(np.arange(-110,111,20),minor=True)
axs[1].set_yticks(np.arange(-110,111,20),minor=True)
axs[1].grid(which='minor',color='white',alpha=.45,lw=.5)
axs[1].tick_params(which='minor',length=0)
axs[1].set_title('建筑遮挡后的局部可见性\n45个可见格 · 47个被遮挡的可飞格',pad=10)
fig.suptitle('建筑同时影响飞行可行域与检测视线',fontsize=19,color=COL['ink'],weight='bold',y=.975)
fig.text(.5,.918,'数据包预计算的可见性示例：无人机位于 (行30，列42)  |  此图不包含模型推理结果',
         ha='center',fontsize=11,color=COL['muted'])
fig.legend(handles=[Patch(facecolor=COL['visible'],label='可见的可飞格：45'),
    Patch(facecolor=COL['hidden'],label='被建筑遮挡的可飞格：47'),
    Patch(facecolor=COL['building'],label='建筑障碍格：29'),
    Line2D([0],[0],marker='^',color='none',markerfacecolor=COL['ink'],markersize=9,label='无人机示意位置')],
    loc='lower center',bbox_to_anchor=(.51,.117),ncol=2,fontsize=10)
fig.text(.065,.065,'橙色可飞格仍可到达，但从当前位置暂时看不到；射线触碰建筑栅格即被遮挡，含角点触碰。',
         fontsize=9.3,color=COL['muted'])
fig.text(.065,.032,'二维不透明建筑抽象，未使用建筑高度或飞行高度标定。© OpenStreetMap contributors · ODbL',
         fontsize=9,color=COL['muted'])
fig.savefig(OUT/'urban_visibility.png',dpi=220)
fig.savefig(OUT/'urban_visibility.svg')
plt.close(fig)

summary={'region':meta['region'],'grid_shape':[48,48],'cell_m':20,'extent_m':[960,960],
    'building_features':len(buildings),'road_features':len(roads),
    'building_obstacle_cells':int(building.sum()),'navigable_cells':int(free.sum()),
    'eligible_road_target_cells':int(road.sum()),'excluded_free_island_cells':int(island.sum()),
    'other_navigable_nonroad_cells':int((free&~road).sum()),'starts_rc':starts.tolist(),
    'visibility_example':{'drone_rc':[r,c],'visible_free_cells':int(visible.sum()),
                          'occluded_free_cells':int(hidden.sum()),'building_cells_in_window':int(local_building.sum())},
    'checks':{'all_62_archive_checksums_match':True,'masks_and_threshold_consistent':True,
              'all_navigable_cells_4_connected':True,'starts_and_targets_in_navigable_area':True},
    'training_performed':False}
(OUT/'preview_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
