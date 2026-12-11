"""Rebuild the 10 m highway raster and scenario splits from the projected road surface."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'OSM_Highway_Paper_Training_48x48_20m'
sys.path.insert(0, str(SOURCE))
from preprocess import main


def build_fraction():
    geography = SOURCE / 'geography'
    bounds = json.loads((geography / 'metadata.json').read_text())['bbox_metric']
    with sqlite3.connect(geography / 'roads_environment.gpkg') as database:
        blobs = database.execute('SELECT geom FROM motorways_surface_estimated')
        polygons = []
        for (blob,) in blobs:
            envelope = (blob[3] >> 1) & 7
            offset = 8 + (0, 32, 48, 48, 64)[envelope]
            polygons.append(shapely.from_wkb(blob[offset:]))
    rows, columns = np.indices((96, 96))
    west = bounds[0] + 10 * columns
    north = bounds[3] - 10 * rows
    cells = shapely.box(west, north - 10, west + 10, north)
    return shapely.area(shapely.intersection(cells, shapely.union_all(polygons))) / 100


if __name__ == '__main__':
    (ROOT / 'data').mkdir(exist_ok=True)
    np.save(ROOT / 'data/road_fraction.npy', build_fraction())
    main(ROOT, cell_m=10)
