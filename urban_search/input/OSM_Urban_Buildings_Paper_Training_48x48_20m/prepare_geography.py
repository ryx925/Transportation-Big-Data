from pathlib import Path
import json, shutil, re
import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import Polygon,LineString,box
from shapely.ops import transform,unary_union,polygonize
from pyproj import Transformer
from scipy.ndimage import label
import yaml

ROOT=Path(__file__).resolve().parent
OUT=ROOT
raw=json.loads((ROOT/'geography/source_osm_overpass.json').read_text(encoding='utf8'))
proj=Transformer.from_crs(4326,28992,always_xy=True)
cx,cy=proj.transform(4.477,51.919)
x0,y0=cx-480,cy-480
area=box(x0,y0,x0+960,y0+960)
def geom(coords,kind): return transform(proj.transform,kind([(p['lon'],p['lat']) for p in coords]))
buildings=[]; roads=[]; relation_members=set(); rejected=[]
for e in raw['elements']:
    if e['type']!='relation' or 'building' not in e.get('tags',{}): continue
    try:
        outer=[];inner=[]
        for m in e.get('members',[]):
            if m.get('type')!='way' or not m.get('geometry'): continue
            (inner if m.get('role')=='inner' else outer).append(geom(m['geometry'],LineString))
        shape=unary_union(list(polygonize(unary_union(outer))))
        if inner: shape=shape.difference(unary_union(list(polygonize(unary_union(inner)))))
        shape=shapely.make_valid(shape).intersection(area)
        if not shape.is_empty and shape.area>0:
            buildings.append({'osm_id':'relation/'+str(e['id']),'tags_json':json.dumps(e.get('tags',{})), 'geometry':shape})
            relation_members.update(m['ref'] for m in e.get('members',[]) if m.get('type')=='way')
    except Exception as ex: rejected.append([e['id'],str(ex)])
allowed={'motorway','motorway_link','trunk','trunk_link','primary','primary_link','secondary','secondary_link','tertiary','tertiary_link','residential','unclassified','living_street','service'}
for e in raw['elements']:
    if e['type']!='way' or not e.get('geometry'): continue
    t=e.get('tags',{}); coords=e['geometry']
    if t.get('building') not in (None,'no') and e['id'] not in relation_members and len(coords)>=4 and coords[0]==coords[-1]:
        shape=shapely.make_valid(geom(coords,Polygon)).intersection(area)
        if not shape.is_empty and shape.area>0: buildings.append({'osm_id':'way/'+str(e['id']),'tags_json':json.dumps(t),'geometry':shape})
    if t.get('highway') in allowed and t.get('tunnel') not in ('yes','building_passage') and t.get('area')!='yes':
        shape=geom(coords,LineString).intersection(area)
        if shape.is_empty or shape.length==0: continue
        width=None;method=''
        for key,mult in [('width',1),('lanes',3.5)]:
            value=t.get(key,'')
            if re.fullmatch(r'[0-9]+(?:\.[0-9]+)?(?: m)?',value):
                width=float(value.replace(' m',''))*mult;method=key;break
        if width is None:
            width=4 if t['highway'] in ('service','living_street') else (3.5 if t.get('oneway')=='yes' else 7)
            method='class_default_assumed'
        width=max(2,min(width,40))
        roads.append({'osm_id':e['id'],'highway':t['highway'],'width_m':width,'width_source':method,'tags_json':json.dumps(t),'geometry':shape})
b=gpd.GeoDataFrame(buildings,crs=28992);r=gpd.GeoDataFrame(roads,crs=28992)
bu=unary_union(b.geometry); surfaces=unary_union([g.buffer(w/2) for g,w in zip(r.geometry,r.width_m)]).intersection(area).difference(bu)
cells=[box(x0+c*20,y0+(47-row)*20,x0+(c+1)*20,y0+(48-row)*20) for row in range(48) for c in range(48)]
bf=np.array([g.intersection(bu).area/400 for g in cells],dtype=np.float32).reshape(48,48)
rf=np.array([g.intersection(surfaces).area/400 for g in cells],dtype=np.float32).reshape(48,48)
# At this resolution a >=50% footprint occupation blocks the whole cell.
obstacle=bf>=.50
labels,n=label(~obstacle)
counts=np.bincount(labels.ravel());counts[0]=0
free=labels==counts.argmax()
eligible=rf*free
print('Grid inspection',len(b),len(r),int(obstacle.sum()),int(counts.max()),int((rf>0).sum()),int((eligible>0).sum()),flush=True)
assert eligible.astype(bool).sum()>200
for name,a in [('road_fraction_raw',rf),('road_fraction',eligible),('building_fraction',bf),('building_mask',obstacle),('navigable_mask',free),('no_fly_mask',~free)]: np.save(OUT/f'data/{name}.npy',a)
# Exact intersections with the raster obstacle squares; corner-touching rays are blocked.
block_union=unary_union([g for g,blocked in zip(cells,obstacle.ravel()) if blocked])
visibility=np.zeros((48,48,11,11),bool)
for row,col in np.argwhere(free):
    coords=[];indices=[]
    a=(x0+(col+.5)*20,y0+(47-row+.5)*20)
    for i in range(11):
        for j in range(11):
            rr,cc=row+i-5,col+j-5
            if not (0<=rr<48 and 0<=cc<48) or not free[rr,cc]: continue
            if (rr,cc)==(row,col): visibility[row,col,i,j]=True;continue
            coords.append([a,(x0+(cc+.5)*20,y0+(47-rr+.5)*20)]);indices.append((i,j))
    if coords:
        clear=~shapely.intersects(shapely.linestrings(coords),block_union)
        for (i,j),v in zip(indices,clear): visibility[row,col,i,j]=v
np.save(OUT/'data/visibility_lookup.npy',visibility)
valid=np.argwhere(free)
starts=[valid[np.argmin(((valid-np.array(p))**2).sum(1))].tolist() for p in [(2,3),(45,45)]]
for mode in ['land','all_objects']:
    path=OUT/f'configs/author_env_config_{mode}.yaml'
    cfg=yaml.safe_load(path.read_text())
    cfg['world']['start_landing_zones']=[dict(h=1,w=1,x=int(r),y=int(c)) for r,c in starts]
    path.write_text(yaml.safe_dump(cfg,sort_keys=False))
gpk=OUT/'geography/urban_environment.gpkg'
r.to_file(gpk,layer='road_centerlines',driver='GPKG')
b.to_file(gpk,layer='building_footprints',driver='GPKG')
gpd.GeoDataFrame({'geometry':[surfaces]},crs=28992).to_file(gpk,layer='estimated_road_surface',driver='GPKG')
gpd.GeoDataFrame({'geometry':[area]},crs=28992).to_file(gpk,layer='study_area',driver='GPKG')
gpd.GeoDataFrame({'row':np.repeat(np.arange(48),48),'col':np.tile(np.arange(48),48),'road_fraction':rf.ravel(),'building_fraction':bf.ravel(),'navigable':free.ravel().astype(int),'geometry':cells},crs=28992).to_file(gpk,layer='grid_48x48',driver='GPKG')
for name,df in [('roads',r),('buildings',b)]:df.to_crs(4326).to_file(OUT/f'geography/{name}.geojson',driver='GeoJSON')


stats=dict(region='Rotterdam Centrum: Coolsingel / Westblaak',center_lonlat=[4.477,51.919],crs='EPSG:28992',bounds_m=list(area.bounds),grid_shape=[48,48],cell_m=20,roads=len(r),road_length_km=float(r.length.sum()/1000),building_features=len(b),building_area_fraction=float(bu.area/area.area),building_cells=int(obstacle.sum()),navigable_cells=int(free.sum()),excluded_free_island_cells=int((~obstacle & ~free).sum()),raw_road_cells=int((rf>0).sum()),eligible_target_cells=int((eligible>0).sum()),starts_rc=starts,osm_timestamp=raw.get('osm3s'),relation_errors=rejected,width_sources=r.width_source.value_counts().to_dict(),obstruction_model='2D opaque raster buildings with footprint fraction >=0.50; conservative low-flight abstraction, no height/3D calibration',attribution='© OpenStreetMap contributors; ODbL 1.0; https://www.openstreetmap.org/copyright')
(OUT/'geography/metadata.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(stats,indent=2,ensure_ascii=True),flush=True)

